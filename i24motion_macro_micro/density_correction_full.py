"""Density correction for the full-corridor macro data, from vehicle conservation alone.

The live I-24 MOTION densities are undercounted where tracks fragment (slow traffic, merges, weaves), while
speeds are right. Without an independent count, the only constraint is conservation: between ramps,

    d(rho)/dt + d(q)/dx = 0,   q = rho v,

must hold for the TRUE density. With rho_true = rho_obs * g(v) * c_k (g: speed-dependent, c_k: per station k,
the same for all lanes of the station) the balance of the staggered volume between station centres k and k+1
over a window of W steps,

    dx/2 * [dX_k + dX_{k+1}] - dt * [sum Y_k - sum Y_{k+1}] = 0,
    X_k = c_k sum_lanes rho g(v)   (veh/m),   Y_k = c_k sum_lanes rho v g(v)   (veh/s),

is bilinear in (g, c) and is solved by alternating least squares over several days:

* g(v): piecewise linear in v (knots in km/h), g = 1 at and above ``free_kmh`` -- free flow is assumed fully
  counted, which fixes the overall scale (conservation can't).
* c_k: per ramp-free stretch (ramp junctions from network_meta.json), the stretch's c is the smallest right
  singular vector of its rows (scale-free; anchoring one station at 1 biases the fit, since shrinking the other
  c shrinks the residual). Stretches are linked only through the ramps, whose flows are themselves derived
  from the mainline (--ramp-demand mainline), so their relative scale is not identified: by default
  (``junction="continuous"``) detection is taken not to jump at a junction -- c matches across each gore --
  and the road's best-counted station is exact (minimum c = 1; see scale_stretches).
* Stations in a camera outage (long-run mean flow < ``outage_frac`` x their stretch's median on that day)
  are left out of that day's rows.

Not identified: per-lane undercount (lane changes move vehicles between lanes; only cross-sections conserve),
the overall scale, the relative scale of stretches.

Jam-density cap (from the trajectories, not from conservation): where g x c is largest (standstill in merges,
up to ~2.1) the correction pushes a few cells' densities above what stopped traffic can hold (0.2% of road 2's
samples, max 176 veh/km/lane). The physical maximum is measured from micro.parquet: in snapshots every
``jam_snapshot_s``, the centre-to-centre spacing between consecutive tracked vehicles of a lane that are both
slower than ``jam_stop_kmh``. Missing vehicles (the undercount) only ADD spacings that are too long (2x, 3x the
true one), so the MODE of the spacing distribution is the true standstill spacing; jam density = 1 / mode
(road 2, 2026-12-02 / 12-07: 8.25 / 8.75 m -> 121 / 114 veh/km/lane). The applied correction never lifts a
density above it (densities already above it in the measurement are left as they are).

The table (JSON) holds per road: knots, g, c per station, stretches, the jam density with its spacing
statistics, and fit diagnostics (residual RMS with no correction / g only / both, overall and
leave-one-day-out). It is applied by ``apply_to_macro`` (mainline cells only: density x g(v) x c_k, capped at
the jam density, velocity unchanged), which the ``macro_corrected`` stage of simulation_dataset_full.py uses to
write a derived dataset.

Usage (container, repo root)::

    python3.12 density_correction_full.py estimate --days 2026-12-02 2026-12-03 2026-12-04 2026-12-07 2026-12-08 \\
        --roads 2 --offset 3300 --hours 2.5 --out config_full/2026/density_correction.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "config_full")
DEFAULT_KNOTS_KMH = (0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 200.0)
DEFAULT_FREE_KMH = 60.0
DEFAULT_WINDOW_S = 60.0
DEFAULT_OUTAGE_FRAC = 0.5
DEFAULT_JAM_STOP_KMH = 5.0          # both vehicles of a pair slower than this: "stopped"
DEFAULT_JAM_SNAPSHOT_S = 10.0       # one snapshot of the trajectories every this many seconds
JAM_BIN_M = 0.25                    # spacing histogram bin; the mode is taken after a 5-bin (1.25 m) box smoothing
JAM_MIN_GAP_M = 0.3                 # pairs closer than this bumper to bumper are duplicate / overlapping tracks
_CELL = re.compile(r"^road_(.+)_cell_(-?\d+)_step_(\d+)$")


def day_config_path(day: str) -> str:
    """config_full/<day>.json, else config_full/<year>/<day>.json (as the lanes calibrator)."""
    for p in (os.path.join(CONFIG_DIR, f"{day}.json"), os.path.join(CONFIG_DIR, day[:4], f"{day}.json")):
        if os.path.exists(p):
            return p
    raise SystemExit(f"day {day}: no config in {CONFIG_DIR} or {CONFIG_DIR}/{day[:4]}")


def _hats(v_kmh: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear (hat) basis: [..., J], rows sum to 1."""
    J = len(knots)
    v = np.clip(v_kmh, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, v, side="right") - 1, 0, J - 2)
    w = (v - knots[i]) / (knots[i + 1] - knots[i])
    B = np.zeros(v.shape + (J,))
    np.put_along_axis(B, i[..., None], (1 - w)[..., None], -1)
    B2 = np.zeros_like(B)
    np.put_along_axis(B2, (i + 1)[..., None], w[..., None], -1)
    return B + B2


def g_of(v_kmh, knots: Sequence[float], g: Sequence[float]) -> np.ndarray:
    return np.interp(np.clip(np.asarray(v_kmh, float), knots[0], knots[-1]), knots, g)


def road_stretches(meta: dict, road: str) -> List[List[int]]:
    """Ramp-free stretches of mainline stations: cut at every ramp junction (mainline_step j = between
    stations j-1 and j) except the road's ends."""
    n = int(meta["roads"][road]["n_steps"])
    cuts = sorted({int(r["mainline_step"]) for r in meta["roads"].values()
                   if r.get("kind") in ("on_ramp", "off_ramp") and str(r.get("mainline_road")) == str(road)
                   and 0 < int(r["mainline_step"]) < n})
    edges = [0] + cuts + [n]
    return [list(range(a, b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _load_road(dataset_dir: str, road: str, t0: float, t1: float):
    """Per-lane density (veh/m) and speed (km/h) [T, cells] on the road's mainline cells, with each cell's
    station, from macro.parquet between t0 and t1."""
    import pandas as pd

    df = pd.read_parquet(os.path.join(dataset_dir, "macro.parquet"),
                         filters=[("road_id", "==", road), ("time", ">=", t0 - 1e-6), ("time", "<", t1 - 1e-6)])
    rho = df.pivot_table(index="time", columns="cell_id", values="density")
    vel = df.pivot_table(index="time", columns="cell_id", values="velocity").reindex(columns=rho.columns)
    steps = np.array([int(_CELL.match(c).group(3)) for c in rho.columns])
    return np.nan_to_num(rho.to_numpy()), np.nan_to_num(vel.to_numpy()) * 3.6, steps


def _day_rows(rho, v_kmh, steps, n_st, knots, dx, dt, W, stretches, outage_frac):
    """Window sums per station and knot: dX [n_win, n_st, J], sY [n_win, n_st, J]; and the stations kept."""
    H = _hats(v_kmh, knots)
    Xc, Yc = rho[..., None] * H, (rho * v_kmh / 3.6)[..., None] * H
    X = np.zeros((rho.shape[0], n_st, len(knots)))
    Y = np.zeros_like(X)
    for k in range(n_st):
        m = steps == k
        X[:, k] = Xc[:, m].sum(1)
        Y[:, k] = Yc[:, m].sum(1)
    t0 = np.arange(0, X.shape[0] - W, W)
    dX = X[t0 + W] - X[t0]
    sY = np.stack([Y[t:t + W].sum(0) for t in t0])
    q = Y.sum(2).mean(0)                      # uncorrected long-run flow per station
    ok = np.ones(n_st, bool)
    for r in stretches:
        med = np.median(q[r])
        for k in r:
            if med > 0 and q[k] < outage_frac * med:
                ok[k] = False
    return dX, sY, ok


def stopped_spacings(dataset_dir: str, road: str, t0: float, t1: float, stop_kmh: float = DEFAULT_JAM_STOP_KMH,
                     snapshot_s: float = DEFAULT_JAM_SNAPSHOT_S) -> np.ndarray:
    """Centre-to-centre spacings (m) between consecutive tracked vehicles of one lane that are both slower
    than ``stop_kmh``, in snapshots every ``snapshot_s`` between t0 and t1, from micro.parquet (read one row
    group at a time, keeping only the first second of every snapshot period). A vehicle's position is its first
    record of the snapshot second, its speed the slope over that second (vehicles seen < 0.4 s are dropped).
    Pairs closer than JAM_MIN_GAP_M bumper to bumper (s taken as the vehicle centre) are duplicate tracks."""
    import pandas as pd
    import pyarrow.parquet as pq

    f = pq.ParquetFile(os.path.join(dataset_dir, "micro.parquet"))
    i_time = f.schema_arrow.get_field_index("time")
    parts = []
    for g in range(f.num_row_groups):
        st = f.metadata.row_group(g).column(i_time).statistics
        if st is not None and st.has_min_max and (st.max < t0 or st.min >= t1):
            continue
        t = f.read_row_group(g, columns=["id", "time", "s", "length", "road_id", "lane_id"]).to_pandas()
        t = t[(t["road_id"].astype(str) == str(road)) & (t["time"] >= t0) & (t["time"] < t1)]
        ph = (t["time"] - t0) % snapshot_s
        t = t[ph < 1.0]
        parts.append(t.assign(snap=np.floor((t["time"] - t0) / snapshot_s).astype(int)))
    if not parts:
        return np.zeros(0)
    d = pd.concat(parts).sort_values("time")
    a = d.groupby(["snap", "id"]).agg(t_a=("time", "first"), t_b=("time", "last"), s_a=("s", "first"),
                                      s_b=("s", "last"), lane=("lane_id", "first"), L=("length", "first"))
    a = a[(a["t_b"] - a["t_a"]) > 0.4]
    a = a.assign(v=(a["s_b"] - a["s_a"]) / (a["t_b"] - a["t_a"]) * 3.6).reset_index()
    a = a.sort_values(["snap", "lane", "s_a"])
    out = []
    for _, g in a.groupby(["snap", "lane"]):
        if len(g) < 2:
            continue
        s, v, L = g["s_a"].to_numpy(), g["v"].to_numpy(), g["L"].to_numpy()
        sp = np.diff(s)
        gap = sp - 0.5 * (L[1:] + L[:-1])
        ok = (np.abs(v[1:]) < stop_kmh) & (np.abs(v[:-1]) < stop_kmh) & (gap > JAM_MIN_GAP_M)
        out.append(sp[ok])
    return np.concatenate(out) if out else np.zeros(0)


def modal_spacing(sp: np.ndarray) -> float:
    """Mode (m) of a spacing sample: JAM_BIN_M histogram on 3-40 m, 5-bin box smoothing, centre of the peak."""
    edges = np.arange(3.0, 40.0 + JAM_BIN_M, JAM_BIN_M)
    h = np.convolve(np.histogram(sp, bins=edges)[0], np.ones(5) / 5.0, mode="same")
    return float(edges[np.argmax(h)] + 0.5 * JAM_BIN_M)


def jam_density(configs: Dict[str, dict], road: str, offset_s: float, hours: float,
                stop_kmh: float = DEFAULT_JAM_STOP_KMH, snapshot_s: float = DEFAULT_JAM_SNAPSHOT_S) -> dict:
    """The road's jam density (veh/m per lane) = 1 / modal standstill spacing over all days pooled, with the
    per-day statistics (see stopped_spacings and the module docstring)."""
    pooled, per_day = [], {}
    for d, cfg in configs.items():
        ds = os.path.join(HERE, cfg["storage_locations"]["simulation_dataset"])
        t0 = float(cfg["time_origin"]) + offset_s
        sp = stopped_spacings(ds, road, t0, t0 + hours * 3600.0, stop_kmh, snapshot_s)
        if len(sp) == 0:
            per_day[d] = {"pairs": 0}
            continue
        pooled.append(sp)
        m = modal_spacing(sp)
        per_day[d] = {"pairs": int(len(sp)), "mode_m": m, "p25_m": float(np.percentile(sp, 25)),
                      "p50_m": float(np.median(sp)), "rho_jam_veh_per_km": 1000.0 / m}
        print(f"road {road} {d}: {len(sp)} stopped pairs, modal spacing {m:.2f} m "
              f"(p25 {per_day[d]['p25_m']:.1f}, p50 {per_day[d]['p50_m']:.1f}) -> {1000.0 / m:.0f} veh/km/lane",
              flush=True)
    if not pooled:
        raise SystemExit(f"road {road}: no stopped vehicle pairs in micro.parquet; cannot measure the jam density")
    sp = np.concatenate(pooled)
    m = modal_spacing(sp)
    return {"rho_jam_veh_per_m": 1.0 / m, "mode_spacing_m": m, "pairs": int(len(sp)),
            "p25_spacing_m": float(np.percentile(sp, 25)), "p50_spacing_m": float(np.median(sp)),
            "stop_kmh": stop_kmh, "snapshot_s": snapshot_s, "per_day": per_day}


class _Rows:
    def __init__(self, parts, stretches, dx, dt):
        A, B, K = [], [], []
        for dX, sY, ok in parts:
            for r in stretches:
                for k in r[:-1]:
                    if not (ok[k] and ok[k + 1]):
                        continue
                    A.append(dx / 2 * dX[:, k] - dt * sY[:, k])
                    B.append(dx / 2 * dX[:, k + 1] + dt * sY[:, k + 1])
                    K.append(np.full(len(dX), k))
        self.A, self.B, self.K = np.concatenate(A), np.concatenate(B), np.concatenate(K)

    def rms(self, c, g) -> float:
        r = c[self.K] * (self.A @ g) + c[self.K + 1] * (self.B @ g)
        return float(np.sqrt(np.mean(r ** 2)))


def _fit(rows: _Rows, stretches, n_st, free, iters=30, with_c=True, with_g=True):
    J = len(free)
    c, g = np.ones(n_st), np.ones(J)
    A, B, K = rows.A, rows.B, rows.K
    for _ in range(iters):
        if with_c:
            a, b = A @ g, B @ g
            M = np.zeros((len(K), n_st))
            M[np.arange(len(K)), K] = a
            M[np.arange(len(K)), K + 1] = b
            for r in stretches:
                idx = np.array(r)
                m = np.isin(K, idx[:-1])
                if not m.any():
                    continue
                vec = np.linalg.svd(M[m][:, idx], full_matrices=False)[2][-1]
                vec = vec * np.sign(vec.sum())
                c[idx] = vec / vec.min()
        if with_g:
            G = c[K][:, None] * A + c[K + 1][:, None] * B
            g[~free] = np.linalg.lstsq(G[:, ~free], -G[:, free].sum(1), rcond=None)[0]
            g[free] = 1.0
        if not (with_c and with_g):
            break
    return c, g


def scale_stretches(c: np.ndarray, stretches: List[List[int]], junction: str = "continuous") -> np.ndarray:
    """Fix the stretches' relative scale, which conservation leaves open.

    "continuous" (default): detection does not jump at a ramp junction -- each stretch is scaled so its first
    station matches the previous stretch's last one, then the whole road so its minimum is 1. Otherwise a jump
    in c at a gore would change the mainline balance across it, i.e. the mainline-derived ramp flows and exit
    shares. "min1": each stretch on its own, minimum 1 (the fit's normalisation)."""
    c = c.copy()
    if junction == "min1":
        return c
    if junction != "continuous":
        raise ValueError(f"junction scaling {junction!r}: expected continuous or min1")
    for prev, r in zip(stretches[:-1], stretches[1:]):
        c[r] *= c[prev[-1]] / c[r[0]]
    return c / c.min()


# def estimate(days: Sequence[str], roads: Sequence[str] = ("2",), offset_s: float = 3300.0, hours: float = 2.5,
#              knots_kmh: Sequence[float] = DEFAULT_KNOTS_KMH, free_kmh: float = DEFAULT_FREE_KMH,
#              window_s: float = DEFAULT_WINDOW_S, outage_frac: float = DEFAULT_OUTAGE_FRAC) -> dict:
# def estimate(days: Sequence[str], roads: Sequence[str] = ("2",), offset_s: float = 3300.0, hours: float = 2.5,
#              knots_kmh: Sequence[float] = DEFAULT_KNOTS_KMH, free_kmh: float = DEFAULT_FREE_KMH,
#              window_s: float = DEFAULT_WINDOW_S, outage_frac: float = DEFAULT_OUTAGE_FRAC,
#              junction: str = "continuous") -> dict:
def estimate(days: Sequence[str], roads: Sequence[str] = ("2",), offset_s: float = 3300.0, hours: float = 2.5,
             knots_kmh: Sequence[float] = DEFAULT_KNOTS_KMH, free_kmh: float = DEFAULT_FREE_KMH,
             window_s: float = DEFAULT_WINDOW_S, outage_frac: float = DEFAULT_OUTAGE_FRAC,
             junction: str = "continuous", jam_cap: bool = True, jam_stop_kmh: float = DEFAULT_JAM_STOP_KMH,
             jam_snapshot_s: float = DEFAULT_JAM_SNAPSHOT_S) -> dict:
    """Fit g(v) and c_k per road over the days (see the module docstring), and with ``jam_cap`` measure each
    road's jam density from the same days' trajectories; returns the table."""
    knots = np.asarray(knots_kmh, float)
    free = knots >= free_kmh
    if not free.any() or free.all():
        raise ValueError("free_kmh must lie inside the knot range")
    configs = {d: json.load(open(day_config_path(d))) for d in days}
    table = {"description": "rho_true = rho_obs * g(v) * c[station] on mainline cells (density_correction_full.py)",
             "days": list(days), "offset_s": offset_s, "hours": hours, "window_s": window_s,
             "free_kmh": free_kmh, "outage_frac": outage_frac, "junction_scaling": junction, "jam_cap": jam_cap,
             "roads": {}}
    for road in roads:
        parts, meta0 = {}, None
        for d, cfg in configs.items():
            ds = os.path.join(HERE, cfg["storage_locations"]["simulation_dataset"])
            with open(os.path.join(ds, "network_meta.json")) as h:
                meta = json.load(h)
            meta0 = meta0 or meta
            n_st = int(meta["roads"][road]["n_steps"])
            dx = float(meta["roads"][road]["cell_length_m"])
            dt = float(cfg["road_data"][road]["time_step"])
            W = max(1, int(round(window_s / dt)))
            stretches = road_stretches(meta, road)
            t0 = float(cfg["time_origin"]) + offset_s
            rho, v, steps = _load_road(ds, road, t0, t0 + hours * 3600.0)
            parts[d] = _day_rows(rho, v, steps, n_st, knots, dx, dt, W, stretches, outage_frac)
            print(f"road {road} {d}: {rho.shape[0]} steps, {rho.shape[1]} cells; outage stations "
                  f"{[int(k) for k in np.flatnonzero(~parts[d][2])]}", flush=True)
        stretches = road_stretches(meta0, road)
        n_st = int(meta0["roads"][road]["n_steps"])
        rows = _Rows(parts.values(), stretches, dx, dt)
        c, g = _fit(rows, stretches, n_st, free)
        _, g_only = _fit(rows, stretches, n_st, free, with_c=False)
        one_c, one_g = np.ones(n_st), np.ones(len(knots))
        loo = {}
        for d in days:
            tr = _Rows([p for e, p in parts.items() if e != d], stretches, dx, dt)
            te = _Rows([parts[d]], stretches, dx, dt)
            cd, gd = _fit(tr, stretches, n_st, free)
            _, gdo = _fit(tr, stretches, n_st, free, with_c=False)
            loo[d] = {"none": te.rms(one_c, one_g), "g_only": te.rms(one_c, gdo), "joint": te.rms(cd, gd),
                      "g": [round(float(x), 4) for x in gd]}
        # (the residuals above are invariant to each stretch's scale; only the applied c depends on it)
        c_out = scale_stretches(c, stretches, junction)
        table["roads"][road] = {
            "knots_kmh": [float(x) for x in knots], "g": [round(float(x), 4) for x in g],
            # "c": [round(float(x), 4) for x in c], "stretches": [[r[0], r[-1]] for r in stretches],
            "c": [round(float(x), 4) for x in c_out], "stretches": [[r[0], r[-1]] for r in stretches],
            "cell_length_m": dx, "time_step_s": dt,
            "residual_rms_veh": {"none": rows.rms(one_c, one_g), "g_only": rows.rms(one_c, g_only),
                                 "joint": rows.rms(c, g)},
            "leave_one_day_out": loo}
        if jam_cap:
            table["roads"][road]["jam"] = jam_density(configs, road, offset_s, hours, jam_stop_kmh, jam_snapshot_s)
    return table


def apply_to_macro(df, table: dict):
    """Corrected copy of a macro.parquet frame: mainline cells of the table's roads get density x g(v) x c_k
    (velocity in m/s, unchanged), never lifted above the road's jam density when the table has one (a
    measured density already above it is kept); every other cell is left as it is."""
    out = df.copy()
    for road, t in table["roads"].items():
        m = (out["road_id"].astype(str) == str(road)).to_numpy()
        if not m.any():
            continue
        cid = out.loc[m, "cell_id"].astype(str)
        step = cid.str.extract(r"_step_(\d+)$")[0].astype(int).to_numpy()
        c = np.asarray(t["c"], float)
        if step.max() >= len(c):
            raise ValueError(f"road {road}: station {step.max()} beyond the table's {len(c)} stations")
        fac = g_of(out.loc[m, "velocity"].to_numpy() * 3.6, t["knots_kmh"], t["g"]) * c[step]
        # out.loc[m, "density"] = out.loc[m, "density"].to_numpy() * fac
        rho = out.loc[m, "density"].to_numpy()
        new = rho * fac
        if table.get("jam_cap", True) and t.get("jam"):
            new = np.minimum(new, np.maximum(rho, float(t["jam"]["rho_jam_veh_per_m"])))
        out.loc[m, "density"] = new
    return out


def _summary(table: dict) -> str:
    lines = []
    for road, t in table["roads"].items():
        k = np.asarray(t["knots_kmh"])
        g = np.asarray(t["g"])
        lines.append(f"road {road}: g(v) at {k.tolist()} km/h = {g.tolist()} (detection {np.round(1 / g, 3).tolist()})")
        for a, b in t["stretches"]:
            lines.append(f"  c steps {a:2d}-{b:2d}: " + " ".join(f"{x:.2f}" for x in t["c"][a:b + 1]))
        r = t["residual_rms_veh"]
        lines.append(f"  residual RMS (veh): none {r['none']:.3f}, g only {r['g_only']:.3f}, joint {r['joint']:.3f}")
        for d, x in t["leave_one_day_out"].items():
            lines.append(f"  held out {d}: none {x['none']:.3f}, g only {x['g_only']:.3f}, joint {x['joint']:.3f}")
        j = t.get("jam")
        if j:
            lines.append(f"  jam density {1000 * j['rho_jam_veh_per_m']:.1f} veh/km/lane (modal standstill spacing "
                         f"{j['mode_spacing_m']:.2f} m over {j['pairs']} pairs < {j['stop_kmh']:g} km/h; per day "
                         + ", ".join(f"{d} {x['mode_m']:.2f} m" for d, x in j["per_day"].items() if x.get("pairs"))
                         + ")" + ("" if table.get("jam_cap", True) else " -- cap OFF"))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("estimate", help="fit the correction table from conservation over the given days")
    e.add_argument("--days", nargs="+", required=True)
    e.add_argument("--roads", nargs="+", default=["2"])
    e.add_argument("--offset", type=float, default=3300.0, help="window start, s after each day's time_origin")
    e.add_argument("--hours", type=float, default=2.5)
    e.add_argument("--knots", type=float, nargs="+", default=list(DEFAULT_KNOTS_KMH), help="km/h")
    e.add_argument("--free-kmh", type=float, default=DEFAULT_FREE_KMH)
    e.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    e.add_argument("--outage-frac", type=float, default=DEFAULT_OUTAGE_FRAC)
    e.add_argument("--junction", choices=("continuous", "min1"), default="continuous",
                   help="relative scale of the ramp-free stretches (see scale_stretches)")
    e.add_argument("--no-jam-cap", action="store_true",
                   help="do not measure the jam density from micro.parquet / do not cap the corrected densities")
    e.add_argument("--jam-stop-kmh", type=float, default=DEFAULT_JAM_STOP_KMH,
                   help="speed below which both vehicles of a pair count as stopped (jam-density measurement)")
    e.add_argument("--jam-snapshot-s", type=float, default=DEFAULT_JAM_SNAPSHOT_S,
                   help="trajectory snapshot interval for the jam-density measurement")
    e.add_argument("--out", required=True)
    s = sub.add_parser("show", help="print a table's summary")
    s.add_argument("table")
    args = p.parse_args(argv)
    if args.command == "show":
        print(_summary(json.load(open(args.table))))
        return
    # table = estimate(args.days, args.roads, args.offset, args.hours, args.knots, args.free_kmh, args.window_s,
    #                  args.outage_frac)
    # table = estimate(args.days, args.roads, args.offset, args.hours, args.knots, args.free_kmh, args.window_s,
    #                  args.outage_frac, args.junction)
    table = estimate(args.days, args.roads, args.offset, args.hours, args.knots, args.free_kmh, args.window_s,
                     args.outage_frac, args.junction, not args.no_jam_cap, args.jam_stop_kmh, args.jam_snapshot_s)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as h:
        json.dump(table, h, indent=2)
    print(_summary(table))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
