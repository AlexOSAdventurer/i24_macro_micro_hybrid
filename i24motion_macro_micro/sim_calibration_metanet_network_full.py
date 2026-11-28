"""Calibrate network METANET (mainline + ramps) on the full I-24 corridor.

Network counterpart of sim_calibration_metanet_full.py (the paper replication,
left as it is). That one followed arXiv:2605.23042 in treating ramps as free
source/sink terms on the mainline, which the solver used to steer the fit
(on-ramp inflows jumping between 0 and 2000 veh/h every 10 s). Here every ramp
is a METANET cell of its own and its traffic comes from data, so the mainline's
waves have to come from the dynamics:

* Grid: the dataset's segment network and its observations
  (simulation_dataset_full.py stages network_metanet_segments and
  macro_metanet_segments, both built by metanet_segments_full.py): mainline
  segments of ~200 m (road length / round(length / 200 m)) and a 5 s step by
  default (the config's "metanet_segments" block); each ramp is one segment of
  its own length (122-174 m). lambda is the length-weighted lane count.
  Observations are overlap-weighted in space and time from macro_metanet.parquet
  (ASM), ramp cells from vehicle counts.
* Mainline boundaries, refreshed from data every step like the LWR runs: the
  first and last segment of each road are boundary segments -- q and v of the
  first feed the first interior segment, rho of the last is the downstream
  ghost.
* On-ramps: the ramp segment is simulated; its entry is fed by the ramp flow
  counted in the trajectories (distinct vehicles leaving the ramp, centred 60 s
  window) at their mean speed. The macro ramp densities are not used: the
  cameras mostly see only the stretch of ramp next to the mainline, which
  biases them low.
* Off-ramps: the diverging mainline segment sends the measured exit share
  (exit_probability, from the dataset's exit_probability stage) of its flow to
  the ramp segment, which discharges freely (zero-gradient ghost).
* Junctions, standard network METANET (and simulation.METANETModel's network
  form): at a merge the upstream speed is the flow-weighted mean of the feeders
  and on-ramp traffic adds the merge speed drop
  -delta T r v / (L lambda (rho/lambda + kappa)); at a diverge anticipation uses
  the virtual downstream density sum(rho_l^2)/sum(rho_l).
* Unknowns: METANET parameters per mainline segment and per ramp, and one merge
  delta per road. No ramp flows are estimated.
* Objective: the paper's eq. (5) on the mainline interior segments (ramps are not
  scored: their macro data is biased), weights 20/1/1, maxima pooled over days.
  Stability constraints and tau >= step as in sim_calibration_metanet_full.py,
  per segment with its own length.
* ``--joint`` solves all ``--days`` per road with shared parameters and writes a
  metanet_params_full.json candidate (with per-ramp parameters and merge delta).

After solving, simulation.py's METANETModel re-simulates the same network and
inputs forward and the gap to the NLP trajectory is reported.

Usage::

    python3.12 sim_calibration_metanet_network_full.py --days 2022-11-30 --roads 2 --hours 0.25
    python3.12 sim_calibration_metanet_network_full.py --joint --days 2022-11-29 2022-11-30
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sim_calibration_metanet_full import BOUNDS, CONFIG_DIR, MAINLINE_ROADS, RHO_FLOOR, WEIGHTS, mape, wave_speed_sq
import metanet_segments_full as msf  # noqa: E402  (grid defaults)

HERE = os.path.dirname(os.path.abspath(__file__))
RAMP_BOUNDS = dict(BOUNDS, v_free_kmh=(30.0, 120.0))
# Widened from (0, 1): on a 5-minute WB window delta went straight to 1.
MERGE_DELTA_BOUNDS = (0.0, 3.0)
COUNT_WINDOW_S = 60.0
# Same regularisers as simulation.METANETModel, in this script's units.
FLOW_EPS = 1e-3          # veh/h
DENSITY_EPS = 1e-6       # veh/km/lane


# --------------------------------------------------------------------------- #
# Network grid and observations
# --------------------------------------------------------------------------- #
class NetworkGrid:
    """One carriageway on the network grid for one day, read from the dataset's
    network_metanet_segments.json (+ _meta) and macro_metanet_segments.parquet
    (simulation_dataset_full.py stages network_metanet_segments and
    macro_metanet_segments, built by metanet_segments_full.py), so the calibration
    and every simulation of the result share one grid.

    Mainline segments 0..n-1 (0 and n-1 are boundaries); simulated cells are the
    interior mainline segments ("m<x>") and the ramps (their road ids). For each
    cell: L (km), lam, preds, succs; observations in paper units. Ramps attached
    to a boundary segment or its neighbour are left to the boundary condition.
    """

    def __init__(self, config: dict, road_id: str, offset_s: float, hours: float):
        ds = os.path.join(HERE, config["storage_locations"]["simulation_dataset"])
        paths = [os.path.join(ds, f) for f in ("network_metanet_segments.json", "network_metanet_segments_meta.json",
                                               "macro_metanet_segments.parquet")]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"missing {missing}: build them with simulation_dataset_full.py build --stages "
                             f"network_metanet_segments macro_metanet_segments")
        with open(paths[0]) as h:
            net = json.load(h)
        with open(paths[1]) as h:
            meta = json.load(h)
        # settings = config.get("metanet_segments") or {"segment_length": 200.0, "time_step": 5.0}
        settings = config.get("metanet_segments") or {"segment_length": msf.DEFAULT_SEGMENT_LENGTH,
                                                      "time_step": msf.DEFAULT_TIME_STEP}
        msf.check_dataset_grid(ds, float(settings["segment_length"]), float(settings["time_step"]))
        self.road_id = road_id
        self.d_s = float(settings["time_step"])
        self.d_h = self.d_s / 3600.0
        if abs(offset_s / self.d_s - round(offset_s / self.d_s)) > 1e-9:
            raise SystemExit(f"--offset {offset_s} is not a multiple of the grid step {self.d_s}")
        self.t0 = float(config["time_origin"]) + float(offset_s)
        self.K = int(round(hours * 3600.0 / self.d_s))

        cells = sorted(net["roads"][road_id]["cells"].values(), key=lambda c: c["start_s"])
        self.n = len(cells)
        self.seg_lo = np.array([c["start_s"] for c in cells])
        self.seg_hi = np.array([c["end_s"] for c in cells])
        self.L_m = float(meta["mainline"][road_id]["segment_length"])
        self.length_m = float(self.seg_hi[-1] - self.seg_lo[0])
        lanes = meta["lanes_per_cell"]
        self.lam_main = np.array([float(lanes[f"{road_id}/{c['cell_id']}"]) for c in cells])

        self.onramps, self.offramps, self.exit_share = {}, {}, {}
        self.ramp_L_m, self.ramp_lam, self.dropped = {}, {}, []
        for rid, info in sorted(meta["ramps"].items()):
            if info["mainline"] != road_id:
                continue
            x = int(info["segment"])
            if not 1 < x < self.n - 2:
                self.dropped.append(rid)
                continue
            self.ramp_L_m[rid] = float(info["length"])
            self.ramp_lam[rid] = float(lanes[f"{rid}/road_{rid}_segment_0"])
            if info["kind"] == "on":
                self.onramps[rid] = x
            else:
                if info["exit_share"] is None:
                    raise SystemExit(f"{rid}: no exit share in the segment network; rerun exit_probability, then "
                                     f"network_metanet_segments")
                self.offramps[rid] = x
                self.exit_share[rid] = float(info["exit_share"])
        for kind, d in (("on", self.onramps), ("off", self.offramps)):
            xs = list(d.values())
            if len(xs) != len(set(xs)):
                raise SystemExit(f"road {road_id}: two {kind}-ramps on one segment; use a shorter segment length")

        self.interior = list(range(1, self.n - 1))
        self.cells = [f"m{x}" for x in self.interior] + sorted(self.onramps) + sorted(self.offramps)
        self.L = {f"m{x}": self.L_m / 1000.0 for x in self.interior}
        self.L.update({rid: self.ramp_L_m[rid] / 1000.0 for rid in self.ramp_L_m})
        self.lam = {f"m{x}": float(self.lam_main[x]) for x in self.interior}
        self.lam.update(self.ramp_lam)
        self.preds = {c: [] for c in self.cells}
        self.succs = {c: [] for c in self.cells}
        for x in self.interior[1:]:
            self.preds[f"m{x}"].append(f"m{x - 1}")
            self.succs[f"m{x - 1}"].append(f"m{x}")
        for rid, x in self.onramps.items():
            self.preds[f"m{x}"].append(rid)
            self.succs[rid].append(f"m{x}")
        for rid, x in self.offramps.items():
            self.succs[f"m{x}"].append(rid)
            self.preds[rid].append(f"m{x}")
        self.kind = {c: ("main" if c.startswith("m") else "on" if c in self.onramps else "off") for c in self.cells}

        # Observations for the window (paper units).
        roads = [road_id] + sorted(self.ramp_L_m)
        df = pd.read_parquet(paths[2], filters=[("road_id", "in", roads), ("time", ">=", self.t0 - 1e-6),
                                                ("time", "<", self.t0 + (self.K + 1) * self.d_s - 1e-6)])
        times = self.t0 + self.d_s * np.arange(self.K + 1)
        rho = df.pivot_table(index="time", columns="cell_id", values="density").reindex(index=times)
        vel = df.pivot_table(index="time", columns="cell_id", values="velocity").reindex(index=times)
        # The state after the last step (time t0 + K*step) is only scored, never an
        # input. A horizon ending exactly at the end of the data (e.g. 06:00 + 4 h)
        # has no block there: score that one step against the last block instead.
        data_end = float(config["time_origin"]) + float(config["time_length"])
        if rho.iloc[-1].isna().any() and not rho.iloc[:-1].isna().to_numpy().any() and times[-1] >= data_end - 1e-6:
            rho.iloc[-1], vel.iloc[-1] = rho.iloc[-2], vel.iloc[-2]
            print(f"road {road_id}: the horizon ends at the end of the data; the final state is scored against "
                  f"the last block ({self.d_s:g} s earlier)", flush=True)
        if rho.isna().to_numpy().any():
            raise SystemExit(f"macro_metanet_segments.parquet does not cover the window for road {road_id}")
        ids = [c["cell_id"] for c in cells]
        self.rho = rho[ids].to_numpy() * 1000.0
        self.v = vel[ids].to_numpy() * 3.6
        self.q = self.rho * self.v
        self.ramp_q, self.ramp_v = {}, {}
        for rid in self.ramp_L_m:
            cid = f"road_{rid}_segment_0"
            v = vel[cid].to_numpy() * 3.6
            q = rho[cid].to_numpy() * 1000.0 * v
            # Ramp speeds stay within the stability limit of the ramp's own length.
            self.ramp_q[rid] = q
            self.ramp_v[rid] = np.minimum(v, 0.95 * self.L[rid] / self.d_h)

    def describe(self) -> str:
        return (f"road {self.road_id}: {self.n} mainline segments of {self.L_m:.1f} m ({len(self.interior)} interior), "
                f"on-ramps {self.onramps}, off-ramps {self.offramps} (exit shares {self.exit_share})"
                + (f", ramps covered by the boundary: {self.dropped}" if self.dropped else "")
                + "; ramp counts (veh/h, mean): "
                + ", ".join(f"{r} {np.mean(self.ramp_q[r]):.0f}" for r in self.ramp_q))


def grid_window(g: "NetworkGrid", start: int, steps: int) -> "NetworkGrid":
    """A shallow copy of `g` covering steps start..start+steps: its own t0, K and
    observation slices (mainline and ramp counts); network and topology shared. A
    window starts from the observed state at its first step, like a day does."""
    import copy

    w = copy.copy(g)
    w.t0 = g.t0 + start * g.d_s
    w.K = int(steps)
    sl = slice(start, start + steps + 1)
    w.rho, w.q, w.v = g.rho[sl], g.q[sl], g.v[sl]
    w.ramp_q = {r: q[sl] for r, q in g.ramp_q.items()}
    w.ramp_v = {r: v[sl] for r, v in g.ramp_v.items()}
    return w


class NetworkGridInScript:
    """Before the dataset stages: the grid built here from network_metanet.json and
    the data directly. Unused; kept to check that NetworkGrid (from the dataset's
    segment network and observations) reproduces it.
    """

    def __init__(self, config: dict, road_id: str, offset_s: float, hours: float, segment_length_m: float,
                 time_step_s: float):
        ds = os.path.join(HERE, config["storage_locations"]["simulation_dataset"])
        with open(os.path.join(ds, "network_metanet.json")) as h:
            net = json.load(h)
        with open(os.path.join(ds, "network_metanet_meta.json")) as h:
            lanes_meta = json.load(h)["lanes_per_cell"]
        self.road_id = road_id
        self.d_s = float(time_step_s)
        self.d_h = self.d_s / 3600.0
        self.t0 = float(config["time_origin"]) + float(offset_s)
        self.K = int(round(hours * 3600.0 / self.d_s))

        road = net["roads"][road_id]
        stations = sorted(road["cells"].values(), key=lambda c: c["start_s"])
        station_ids = [c["cell_id"] for c in stations]
        s0 = np.array([c["start_s"] for c in stations])
        s1 = np.array([c["end_s"] for c in stations])
        lanes = np.array([float(lanes_meta[f"{road_id}/{c['cell_id']}"]) for c in stations])
        self.length_m = float(s1[-1] - s0[0])
        self.n = max(3, int(round(self.length_m / segment_length_m)))
        self.L_m = self.length_m / self.n
        seg_lo = s0[0] + self.L_m * np.arange(self.n)
        seg_hi = seg_lo + self.L_m
        W = np.clip(np.minimum(seg_hi[:, None], s1[None, :]) - np.maximum(seg_lo[:, None], s0[None, :]), 0.0, None)
        W /= self.L_m
        self.lam_main = W @ lanes
        self.seg_lo, self.seg_hi = seg_lo, seg_hi
        mids = 0.5 * (s0 + s1)
        index = {cid: k for k, cid in enumerate(station_ids)}

        def seg_of(k):
            return int(min(max(math.floor((mids[k] - s0[0]) / self.L_m), 0), self.n - 1))

        # Ramps attached to this road.
        self.onramps: Dict[str, int] = {}
        self.offramps: Dict[str, int] = {}
        self.exit_share: Dict[str, float] = {}
        self.ramp_L_m: Dict[str, float] = {}
        self.ramp_lam: Dict[str, float] = {}
        self.dropped: List[str] = []
        for rid, r in net["roads"].items():
            if rid in MAINLINE_ROADS:
                continue
            cells = list(r["cells"].values())
            attach = None
            for c in cells:
                for orid, ocid in c["outflow_connections"]:
                    if orid == road_id:
                        attach = ("on", seg_of(index[ocid]))
            for c in stations:
                for orid, _ in c["outflow_connections"]:
                    if orid == rid:
                        attach = ("off", seg_of(index[c["cell_id"]]))
            if attach is None:
                continue
            kind, x = attach
            if not 1 < x < self.n - 2:
                self.dropped.append(rid)  # on a boundary segment or its neighbour: the BC covers it
                continue
            self.ramp_L_m[rid] = float(sum(c["end_s"] - c["start_s"] for c in cells))
            self.ramp_lam[rid] = float(np.mean([lanes_meta[f"{rid}/{c['cell_id']}"] for c in cells]))
            if kind == "on":
                self.onramps[rid] = x
            else:
                beta = next((c.get("exit_probability") for c in cells if c.get("exit_probability") is not None), None)
                if beta is None:
                    raise SystemExit(f"{rid}: no exit_probability in network_metanet.json; run the dataset's "
                                     f"exit_probability stage")
                self.offramps[rid] = x
                self.exit_share[rid] = float(beta)
        for kind, d in (("on", self.onramps), ("off", self.offramps)):
            xs = list(d.values())
            if len(xs) != len(set(xs)):
                raise SystemExit(f"road {road_id}: two {kind}-ramps on one segment; use a shorter --segment-length")

        # Cells and topology.
        self.interior = list(range(1, self.n - 1))
        self.cells: List[str] = [f"m{x}" for x in self.interior] + sorted(self.onramps) + sorted(self.offramps)
        self.L = {f"m{x}": self.L_m / 1000.0 for x in self.interior}
        self.L.update({rid: self.ramp_L_m[rid] / 1000.0 for rid in self.ramp_L_m})
        self.lam = {f"m{x}": float(self.lam_main[x]) for x in self.interior}
        self.lam.update(self.ramp_lam)
        self.preds: Dict[str, List[str]] = {c: [] for c in self.cells}
        self.succs: Dict[str, List[str]] = {c: [] for c in self.cells}
        for x in self.interior[1:]:
            self.preds[f"m{x}"].append(f"m{x - 1}")
            self.succs[f"m{x - 1}"].append(f"m{x}")
        for rid, x in self.onramps.items():
            self.preds[f"m{x}"].append(rid)
            self.succs[rid].append(f"m{x}")
        for rid, x in self.offramps.items():
            self.succs[f"m{x}"].append(rid)
            self.preds[rid].append(f"m{x}")
        self.kind = {c: ("main" if c.startswith("m") else "on" if c in self.onramps else "off") for c in self.cells}

        # Mainline observations, overlap-weighted in space (W) and time (Tw).
        t_end = self.t0 + (self.K + 1) * self.d_s
        df = pd.read_parquet(os.path.join(ds, "macro_metanet.parquet"),
                             filters=[("road_id", "==", road_id), ("time", ">=", self.t0 - 2.0),
                                      ("time", "<", t_end)])
        df["flow"] = df["density"] * df["velocity"]
        rho_box = df.pivot_table(index="time", columns="cell_id", values="density").reindex(columns=station_ids)
        q_box = df.pivot_table(index="time", columns="cell_id", values="flow").reindex(columns=station_ids)
        rho_box, q_box = rho_box.ffill().bfill(), q_box.ffill().bfill()
        tb = rho_box.index.to_numpy(dtype=float)
        box_len = float(df["time_length"].iloc[0])
        blo = self.t0 + self.d_s * np.arange(self.K + 1)
        Tw = np.clip(np.minimum(blo[:, None] + self.d_s, tb[None, :] + box_len) - np.maximum(blo[:, None], tb[None, :]),
                     0.0, None)
        Tw /= Tw.sum(axis=1, keepdims=True)
        self.rho = (Tw @ rho_box.to_numpy() @ W.T) * 1000.0      # veh/km total, [t, x]
        self.q = (Tw @ q_box.to_numpy() @ W.T) * 3600.0          # veh/h
        self.v = np.where(self.rho > 1e-9, self.q / np.maximum(self.rho, 1e-9), 0.0)

        # Ramp counts from the trajectories: flow (veh/h) and speed (km/h) per step.
        self.ramp_q: Dict[str, np.ndarray] = {}
        self.ramp_v: Dict[str, np.ndarray] = {}
        ramps = sorted(self.onramps) + sorted(self.offramps)
        if ramps:
            import duckdb

            con = duckdb.connect()
            ids = ", ".join(f"'{r}'" for r in ramps)
            half = COUNT_WINDOW_S / 2.0
            veh = con.execute(f"""
                SELECT road_id, id, min(time) AS t_first, max(time) AS t_last,
                       (max(s) - min(s)) / nullif(max(time) - min(time), 0) AS v
                FROM read_parquet('{os.path.join(ds, 'micro.parquet')}')
                WHERE road_id IN ({ids}) AND time >= {self.t0 - half - 60.0} AND time < {t_end + half + 60.0}
                GROUP BY road_id, id""").fetchdf()
            centres = blo + 0.5 * self.d_s
            for rid in ramps:
                vv = veh[veh["road_id"] == rid]
                event = (vv["t_last"] if rid in self.onramps else vv["t_first"]).to_numpy()
                speed = vv["v"].to_numpy(dtype=float) * 3.6
                good = np.isfinite(speed) & (speed > 1.0) & (speed < 150.0)
                fallback = float(np.median(speed[good])) if good.any() else 50.0
                q, v = np.zeros(self.K + 1), np.zeros(self.K + 1)
                for j, c in enumerate(centres):
                    win = (event >= c - half) & (event < c + half)
                    q[j] = win.sum() * 3600.0 / COUNT_WINDOW_S
                    sw = speed[win & good]
                    v[j] = float(np.mean(sw)) if sw.size else fallback
                # Ramp speeds stay within the stability limit of the ramp's own length.
                v = np.minimum(v, 0.95 * self.L[rid] / self.d_h)
                self.ramp_q[rid], self.ramp_v[rid] = q, v

    def describe(self) -> str:
        return (f"road {self.road_id}: {self.n} mainline segments of {self.L_m:.1f} m ({len(self.interior)} interior), "
                f"on-ramps {self.onramps}, off-ramps {self.offramps} (exit shares {self.exit_share})"
                + (f", ramps covered by the boundary: {self.dropped}" if self.dropped else "")
                + "; ramp counts (veh/h, mean): "
                + ", ".join(f"{r} {np.mean(self.ramp_q[r]):.0f}" for r in self.ramp_q))


# --------------------------------------------------------------------------- #
# Nonlinear program
# --------------------------------------------------------------------------- #
def build_nlp(grids: List[NetworkGrid], cfl_max: Optional[float], tau_floor: float):
    import pyomo.environ as pe

    g0 = grids[0]
    for g in grids[1:]:
        if g.cells != g0.cells or g.K != g0.K or abs(g.L_m - g0.L_m) > 1e-9:
            raise SystemExit("joint solve: the days' networks differ")
    D = list(range(len(grids)))
    C = g0.cells
    K = g0.K
    dh, ds = g0.d_h, g0.d_s
    L, lam, preds, succs, kind = g0.L, g0.lam, g0.preds, g0.succs, g0.kind
    first_main, last_main = f"m{g0.interior[0]}", f"m{g0.interior[-1]}"

    m = pe.ConcreteModel(name=f"network_metanet_road{g0.road_id}")
    m.D = pe.Set(initialize=D, ordered=True)
    m.T = pe.RangeSet(0, K)
    m.Tm = pe.RangeSet(0, K - 1)
    m.C = pe.Set(initialize=C, ordered=True)

    def obs_init(d, c):
        g = grids[d]
        if kind[c] == "main":
            x = int(c[1:])
            return max(float(g.rho[0, x]), RHO_FLOOR), max(float(g.v[0, x]), 0.0)
        q, v = float(g.ramp_q[c][0]), max(float(g.ramp_v[c][0]), 1.0)
        return max(q / v, RHO_FLOOR), v

    def init_rho(m, d, t, c):
        g = grids[d]
        if kind[c] == "main":
            return max(float(g.rho[t, int(c[1:])]), RHO_FLOOR)
        return max(float(g.ramp_q[c][t]) / max(float(g.ramp_v[c][t]), 1.0), RHO_FLOOR)

    def init_v(m, d, t, c):
        g = grids[d]
        return max(float(g.v[t, int(c[1:])]), 0.0) if kind[c] == "main" else float(g.ramp_v[c][t])

    m.rho = pe.Var(m.D, m.T, m.C, bounds=(RHO_FLOOR, None), initialize=init_rho)
    m.v = pe.Var(m.D, m.T, m.C, bounds=(0.0, None), initialize=init_v)
    for d in D:
        for c in C:
            r0, v0 = obs_init(d, c)
            m.rho[d, 0, c].fix(r0)
            m.v[d, 0, c].fix(v0)

    # Parameters: per cell (mainline segment or ramp), merge delta per road.
    def bounds_of(c, name):
        lo, hi = (BOUNDS if kind[c] == "main" else RAMP_BOUNDS)[name]
        return (max(lo, tau_floor), max(hi, tau_floor)) if name == "tau_s" else (lo, hi)

    for name in BOUNDS:
        setattr(m, name, pe.Var(m.C, bounds=lambda m, c, name=name: bounds_of(c, name),
                                initialize=lambda m, c, name=name: 0.5 * sum(bounds_of(c, name))))
    m.merge_delta = pe.Var(bounds=MERGE_DELTA_BOUNDS, initialize=0.5 * sum(MERGE_DELTA_BOUNDS))

    def q(d, t, c):
        return m.rho[d, t, c] * m.v[d, t, c]

    def share(p, c):
        """Fraction of p's outflow that goes to c (diverges split by exit share)."""
        offs = [s for s in succs[p] if kind[s] == "off"]
        if c in offs:
            return grids[0].exit_share[c]
        return 1.0 - sum(grids[0].exit_share[s] for s in offs)

    def dx(a, b):
        return 0.5 * (L[a] + L[b])

    def density_rule(m, d, t, c):
        g = grids[d]
        inflow = sum(share(p, c) * q(d, t, p) for p in preds[c])
        if c == first_main:
            inflow = inflow + float(g.q[t, 0])
        if kind[c] == "on":
            inflow = inflow + float(g.ramp_q[c][t])
        return m.rho[d, t + 1, c] == m.rho[d, t, c] + (dh / L[c]) * (inflow - q(d, t, c))

    def speed_rule(m, d, t, c):
        g = grids[d]
        rho, v = m.rho[d, t, c], m.v[d, t, c]
        tau, eta, kappa = m.tau_s[c], m.eta_km2_per_h[c], m.kappa_veh_per_km_lane[c]
        vf, rc, a = m.v_free_kmh[c], m.rho_crit_veh_per_km_lane[c], m.alpha[c]
        V = vf * pe.exp(-(1.0 / a) * (rho / (rc * lam[c])) ** a)
        rho_l = rho / lam[c]
        # upstream speed
        ps = preds[c]
        ramp_in = 0.0
        if len(ps) > 1:
            num = sum(q(d, t, p) * m.v[d, t, p] for p in ps) + FLOW_EPS * v
            den = sum(q(d, t, p) for p in ps) + FLOW_EPS
            v_up, dx_up = num / den, L[c]
            ramp_in = sum(q(d, t, p) for p in ps if kind[p] == "on")
        elif len(ps) == 1:
            v_up, dx_up = m.v[d, t, ps[0]], dx(ps[0], c)
        elif c == first_main:
            v_up, dx_up = float(g.v[t, 0]), L[c]
        elif kind[c] == "on":
            v_up, dx_up = float(g.ramp_v[c][t]), L[c]
        else:
            v_up, dx_up = v, L[c]
        # downstream per-lane density
        ss = succs[c]
        if len(ss) > 1:
            num = sum((m.rho[d, t, s] / lam[s]) ** 2 for s in ss)
            den = sum(m.rho[d, t, s] / lam[s] for s in ss) + DENSITY_EPS
            rho_dn, dx_dn = num / den, L[c]
        elif len(ss) == 1:
            rho_dn, dx_dn = m.rho[d, t, ss[0]] / lam[ss[0]], dx(c, ss[0])
        elif c == last_main:
            rho_dn, dx_dn = float(g.rho[t, g.n - 1]) / float(g.lam_main[g.n - 1]), L[c]
        else:
            rho_dn, dx_dn = rho_l, L[c]   # off-ramp end: zero gradient
        rhs = (v + (ds / tau) * (V - v) + (dh * v / dx_up) * (v_up - v)
               - (eta * ds / (tau * dx_dn)) * (rho_dn - rho_l) / (rho_l + kappa))
        if not isinstance(ramp_in, float):
            rhs = rhs - m.merge_delta * dh * ramp_in * v / (L[c] * lam[c] * (rho_l + kappa))
        return m.v[d, t + 1, c] == rhs

    m.density = pe.Constraint(m.D, m.Tm, m.C, rule=density_rule)
    m.speed = pe.Constraint(m.D, m.Tm, m.C, rule=speed_rule)

    if cfl_max is not None:
        def cfl_speed_rule(m, d, t, c):
            return m.v[d, t, c] <= float(cfl_max) * L[c] / dh

        def cfl_wave_rule(m, d, t, c):
            u_max = float(cfl_max) * L[c] / dh
            c2 = wave_speed_sq(m.rho[d, t, c] / lam[c], m.tau_s[c], m.eta_km2_per_h[c], m.kappa_veh_per_km_lane[c])
            return (u_max - m.v[d, t, c]) ** 2 >= c2

        m.cfl_speed = pe.Constraint(m.D, m.Tm, m.C, rule=cfl_speed_rule)
        m.cfl_wave = pe.Constraint(m.D, m.Tm, m.C, rule=cfl_wave_rule)

    X = g0.interior
    obs = slice(1, K + 1)
    vmax = max(float(np.max(g.v[obs, X])) for g in grids)
    rmax = max(float(np.max(g.rho[obs, X])) for g in grids)
    qmax = max(float(np.max(g.q[obs, X])) for g in grids)
    m.objective = pe.Objective(expr=sum(
        WEIGHTS["v"] * ((m.v[d, t, f"m{x}"] - float(grids[d].v[t, x])) / vmax) ** 2
        + WEIGHTS["rho"] * ((m.rho[d, t, f"m{x}"] - float(grids[d].rho[t, x])) / rmax) ** 2
        + WEIGHTS["q"] * ((q(d, t, f"m{x}") - float(grids[d].q[t, x])) / qmax) ** 2
        for d in D for t in range(1, K + 1) for x in X), sense=pe.minimize)
    return m


def pick_warm_start(paths: Optional[List[str]], road_id: str) -> Optional[str]:
    """The result among `paths` for `road_id` (None if none is for this road)."""
    for p in paths or []:
        with open(p) as h:
            if json.load(h).get("road_id") == road_id:
                return p
    return None


def warm_start(m, grids: List[NetworkGrid], result_path: str) -> dict:
    """Start the NLP from an earlier network result instead of from the data.

    Parameters (per mainline segment, per ramp, merge delta) are initialised to the
    result's values, clipped into this problem's bounds; every day's states are
    initialised to a forward simulation (forward_simulate) of the model with those
    parameters, which satisfies the dynamics constraints exactly. Initialised at the
    observations instead, the states violate the dynamics by ~234 (veh/km, km/h) on a
    two-day, one-hour WB window, and IPOPT, held back by the bounds and stability
    inequalities, took steps of 0.2-0.7% and ~100 s each to reduce that (diagnostic
    run 2026-11-25). Returns the initial violation of the dynamics for the log.
    """
    import pyomo.environ as pe

    with open(result_path) as h:
        r = json.load(h)
    g0 = grids[0]
    params = {f"m{x}": p for x, p in r["params_paper_units"].items()}
    params.update(r.get("ramp_params_paper_units") or {})
    missing = [c for c in g0.cells if c not in params]
    if missing:
        raise SystemExit(f"--warm-start-from {result_path}: no parameters for cells {missing} (different network?)")
    for c in g0.cells:
        for name in BOUNDS:
            var = getattr(m, name)[c]
            var.set_value(min(max(float(params[c][name]), var.lb), var.ub))
    m.merge_delta.set_value(min(max(float(r.get("merge_delta", 0.0)), m.merge_delta.lb), m.merge_delta.ub))
    shared = {"params": {c: {name: pe.value(getattr(m, name)[c]) for name in BOUNDS} for c in g0.cells},
              "merge_delta": pe.value(m.merge_delta)}
    for d, g in enumerate(grids):
        f_rho, f_v = forward_simulate(g, shared)
        for c in g.cells:
            for t in range(1, g.K + 1):
                m.rho[d, t, c].set_value(max(float(f_rho[c][t]), RHO_FLOOR))
                m.v[d, t, c].set_value(max(float(f_v[c][t]), 0.0))
    worst = 0.0
    for con in (m.density, m.speed):
        for idx in con:
            body = pe.value(con[idx].body)
            worst = max(worst, abs(body - pe.value(con[idx].upper)))
    return {"source": os.path.basename(result_path), "initial_dynamics_violation": worst}


def solve_nlp(m, max_iter: int, constr_viol_tol: float, tee: bool, linear_solver: Optional[str] = None) -> dict:
    import idaes  # noqa: F401  (puts the IDAES-provided IPOPT on PATH)
    import pyomo.environ as pe

    solver = pe.SolverFactory("ipopt")
    solver.options["max_iter"] = int(max_iter)
    solver.options["constr_viol_tol"] = float(constr_viol_tol)
    if linear_solver:
        # IPOPT's time here is almost all in the KKT factorisation: per-segment
        # parameters couple every step of their segment. The IDAES build's default,
        # ma27, was ~1.2 s per iteration on a 5-minute window.
        solver.options["linear_solver"] = linear_solver
    t = time.time()
    res = solver.solve(m, tee=tee)
    # Pyomo reports IPOPT's "Solved To Acceptable Level" (looser tolerances) as
    # termination "optimal" too; IPOPT's own message tells them apart.
    message = str(getattr(res.solver, "message", "") or "")
    termination = str(res.solver.termination_condition)
    if "acceptable" in message.lower():
        termination = "acceptable"
    return {"status": str(res.solver.status), "termination": termination, "ipopt_message": message,
            "seconds": round(time.time() - t, 1)}


def extract(m, grids: List[NetworkGrid]) -> Tuple[dict, List[dict]]:
    import pyomo.environ as pe

    g0 = grids[0]
    params = {c: {name: float(pe.value(getattr(m, name)[c])) for name in BOUNDS} for c in g0.cells}
    merge_delta = float(pe.value(m.merge_delta))
    per_day = []
    for d in range(len(grids)):
        rho = {c: np.array([pe.value(m.rho[d, t, c]) for t in range(g0.K + 1)]) for c in g0.cells}
        v = {c: np.array([pe.value(m.v[d, t, c]) for t in range(g0.K + 1)]) for c in g0.cells}
        per_day.append({"rho": rho, "v": v})
    return {"params": params, "merge_delta": merge_delta, "objective": float(pe.value(m.objective))}, per_day


# --------------------------------------------------------------------------- #
# Forward re-simulation in simulation.py
# --------------------------------------------------------------------------- #
def forward_simulate(g: NetworkGrid, shared: dict) -> Tuple[dict, dict]:
    from simulation import (Cell, METANETModel, METANETParams, Network, NoLaneChange, Road, Simulation,
                            TriangularFD)

    rid = g.road_id
    fd = TriangularFD(v_f=30.0, w=5.0, rho_j=0.6)  # unused under METANET

    def road(road_id, length, width):
        return Road(road_id=road_id, left_polyline=[(0.0, 0.0), (length, 0.0)],
                    right_polyline=[(0.0, -width), (length, -width)],
                    lane_data={-1: {"lateral_position": 0.0, "width": width}})

    roads = {rid: road(rid, g.length_m, 3.66 * float(np.max(g.lam_main)))}
    key = {}
    for c in g.cells:
        if g.kind[c] == "main":
            x = int(c[1:])
            cell = Cell(road_id=rid, cell_id=f"road_{rid}_segment_{x}", lane=-1, start_s=float(x * g.L_m),
                        end_s=float((x + 1) * g.L_m), mass=0.0, mask_mass=0.0, fd=fd,
                        lane_change_model=NoLaneChange())
            roads[rid].cells[cell.cell_id] = cell
        else:
            roads[c] = road(c, g.ramp_L_m[c], 3.66 * g.ramp_lam[c])
            cell = Cell(road_id=c, cell_id=f"road_{c}_segment_0", lane=-1, start_s=0.0, end_s=g.ramp_L_m[c],
                        mass=0.0, mask_mass=0.0, fd=fd, lane_change_model=NoLaneChange())
            if g.kind[c] == "off":
                cell.exit_probability = g.exit_share[c]
            roads[c].cells[cell.cell_id] = cell
        key[c] = (cell.road_id, cell.cell_id)
    network = Network(network_id=f"network_metanet_road{rid}", roads=roads)
    for c in g.cells:
        for s in g.succs[c]:
            network.get_cell(*key[c]).outflow_connections.append(key[s])
            network.get_cell(*key[s]).inflow_connections.append(key[c])

    per_cell = {}
    for c in g.cells:
        p = shared["params"][c]
        per_cell[key[c]] = METANETParams.from_paper_units(
            tau_h=p["tau_s"] / 3600.0, eta_km2_per_h=p["eta_km2_per_h"],
            kappa_veh_per_km_lane=p["kappa_veh_per_km_lane"], v_free_kmh=p["v_free_kmh"],
            rho_crit_veh_per_km_lane=p["rho_crit_veh_per_km_lane"], alpha=p["alpha"], lanes=g.lam[c],
            merge_delta=shared["merge_delta"] if g.kind[c] == "main" else 0.0,
            # Supply constraint, when the parameters carry it (the forward fitter's).
            rho_max_veh_per_km_lane=p.get("rho_max_veh_per_km_lane"))
    first, last = f"m{g.interior[0]}", f"m{g.interior[-1]}"
    model = METANETModel(params=next(iter(per_cell.values())), per_cell_params=per_cell,
                         downstream_lanes_map={key[last]: float(g.lam_main[g.n - 1])})
    sim = Simulation(network=network, time_resolution=g.d_s, origin_time=g.t0, macro_model=model)
    sim.record_rollout = False

    for c in g.cells:
        cell = network.get_cell(*key[c])
        if g.kind[c] == "main":
            x = int(c[1:])
            r0, v0 = max(float(g.rho[0, x]), RHO_FLOOR), max(float(g.v[0, x]), 0.0)
        else:
            v0 = max(float(g.ramp_v[c][0]), 1.0)
            r0 = max(float(g.ramp_q[c][0]) / v0, RHO_FLOOR)
        cell.mass = r0 / 1000.0 * cell.length
        cell.velocity = v0 / 3.6

    def boundaries(current_time, resolution):
        j = min(max(int(round((current_time - g.t0) / g.d_s)), 0), g.K)
        sim.inflow_boundary_map[key[first]] = float(g.q[j, 0]) / 3600.0
        model.upstream_velocity_map[key[first]] = float(g.v[j, 0]) / 3.6
        model.downstream_density_map[key[last]] = float(g.rho[j, g.n - 1]) / 1000.0
        for r in g.onramps:
            sim.inflow_boundary_map[key[r]] = float(g.ramp_q[r][j]) / 3600.0
            model.upstream_velocity_map[key[r]] = float(g.ramp_v[r][j]) / 3.6

    sim.register_prestep_callback(boundaries, "network_metanet_boundaries")
    rho = {c: np.full(g.K + 1, np.nan) for c in g.cells}
    v = {c: np.full(g.K + 1, np.nan) for c in g.cells}
    for c in g.cells:
        cell = network.get_cell(*key[c])
        rho[c][0], v[c][0] = cell.density * 1000.0, cell.velocity * 3.6
    for t in range(1, g.K + 1):
        sim.step()
        for c in g.cells:
            cell = network.get_cell(*key[c])
            rho[c][t], v[c][t] = cell.density * 1000.0, float(cell.velocity) * 3.6
    return rho, v


# --------------------------------------------------------------------------- #
def calibrate(days: List[str], road_id: str, args) -> Tuple[List[dict], dict]:
    grids = []
    for day in days:
        with open(os.path.join(CONFIG_DIR, f"{day}.json")) as h:
            config = json.load(h)
        grids.append(NetworkGrid(config, road_id, args.offset, args.hours))
        # Before the dataset stages: the grid built in this script.
        # grids.append(NetworkGridInScript(config, road_id, args.offset, args.hours, args.segment_length,
        #                                  args.time_step))
        print(f"{day} {grids[-1].describe()}", flush=True)
    g0 = grids[0]
    stability = not args.no_stability
    # Short windows: every day's horizon cut into windows of --window-minutes, each
    # starting from the observed state and otherwise independent; all windows of all
    # days share the parameters. Without --window-minutes, one window per day.
    if args.window_minutes:
        W = int(round(args.window_minutes * 60.0 / g0.d_s))
        if W <= 0 or g0.K % W:
            raise SystemExit(f"--window-minutes {args.window_minutes} must divide the {args.hours} h horizon "
                             f"({g0.K} steps of {g0.d_s:g} s)")
    else:
        W = g0.K
    windows = [(d, s, grid_window(g, s, W)) for d, g in enumerate(grids) for s in range(0, g.K, W)]
    wgrids = [w for _, _, w in windows]
    print(f"{len(wgrids)} windows of {W} steps ({W * g0.d_s / 60:g} min) over {len(grids)} day(s)", flush=True)
    m = build_nlp(wgrids, args.cfl_max if stability else None, g0.d_s if stability else 0.0)
    # Before windows: one block per day.
    # m = build_nlp(grids, args.cfl_max if stability else None, g0.d_s if stability else 0.0)
    warm = None
    warm_path = pick_warm_start(args.warm_start_from, road_id)
    if warm_path:
        warm = warm_start(m, wgrids, warm_path)
        print(f"warm start from {warm['source']}: initial dynamics violation {warm['initial_dynamics_violation']:.3g}",
              flush=True)
    elif args.warm_start_from:
        print(f"no --warm-start-from result for road {road_id}: starting from the data", flush=True)
    solver = solve_nlp(m, args.max_iter, args.constr_viol_tol, args.tee, args.linear_solver)
    solver["warm_start"] = warm
    solver["window_steps"] = W
    shared, per_window = extract(m, wgrids)
    # Stitch each day back together: step 0 is the observation, window j supplies
    # its predicted steps s+1..s+W (its first state is the observation it restarted from).
    per_day = []
    for d, g in enumerate(grids):
        rho = {c: np.full(g.K + 1, np.nan) for c in g.cells}
        v = {c: np.full(g.K + 1, np.nan) for c in g.cells}
        for (dd, s, w), sol in zip(windows, per_window):
            if dd != d:
                continue
            for c in g.cells:
                rho[c][s + 1:s + W + 1] = sol["rho"][c][1:]
                v[c][s + 1:s + W + 1] = sol["v"][c][1:]
                if s == 0:
                    rho[c][0], v[c][0] = sol["rho"][c][0], sol["v"][c][0]
        per_day.append({"rho": rho, "v": v})
    # Before windows:
    # shared, per_day = extract(m, grids)
    pinned = {}
    for c, p in shared["params"].items():
        bset = BOUNDS if g0.kind[c] == "main" else RAMP_BOUNDS
        hits = [k for k, (lo, hi) in bset.items()
                if min(p[k] - max(lo, g0.d_s if (stability and k == "tau_s") else lo), hi - p[k]) <= 0.01 * (hi - lo)]
        if hits:
            pinned[c] = hits
    print(f"{'+'.join(days)} road {road_id}: IPOPT {solver['termination']} in {solver['seconds']} s, objective "
          f"{shared['objective']:.4g}, merge delta {shared['merge_delta']:.3f}, "
          f"{sum(map(len, pinned.values()))} of {6 * len(g0.cells)} parameters on a bound", flush=True)

    X = g0.interior
    results = []
    for day, g, sol in zip(days, grids, per_day):
        rho = np.stack([sol["rho"][f"m{x}"] for x in X], axis=1)
        v = np.stack([sol["v"][f"m{x}"] for x in X], axis=1)
        sl = slice(1, g.K + 1)
        metrics = {"rho": mape(rho[sl], g.rho[sl][:, X]), "q": mape((rho * v)[sl], g.q[sl][:, X]),
                   "v": mape(v[sl], g.v[sl][:, X])}
        metrics["mean"] = float(np.mean(list(metrics.values())))
        print(f"{day} road {road_id}: mainline MAPE rho {metrics['rho']:.2f}% q {metrics['q']:.2f}% "
              f"v {metrics['v']:.2f}% (mean {metrics['mean']:.2f}%)", flush=True)
        states = {"nlp_rho": rho, "nlp_v": v, "obs_rho": g.rho, "obs_v": g.v, "obs_q": g.q,
                  "lam_main": g.lam_main}
        for r in g.ramp_q:
            states[f"ramp_{r}_nlp_rho"], states[f"ramp_{r}_nlp_v"] = sol["rho"][r], sol["v"][r]
            states[f"ramp_{r}_count_q"], states[f"ramp_{r}_count_v"] = g.ramp_q[r], g.ramp_v[r]
        forward = None
        if not args.no_forward_check:
            # Windowed: each window re-simulated from its observed start, stitched as the
            # NLP's -- reproduces the NLP if the two implement the same equations.
            w_rho = {c: np.full(g.K + 1, np.nan) for c in g.cells}
            w_v = {c: np.full(g.K + 1, np.nan) for c in g.cells}
            for dd, s, w in windows:
                if grids[dd] is not g:
                    continue
                fr, fv_ = forward_simulate(w, shared)
                for c in g.cells:
                    w_rho[c][s + 1:s + W + 1], w_v[c][s + 1:s + W + 1] = fr[c][1:], fv_[c][1:]
                    if s == 0:
                        w_rho[c][0], w_v[c][0] = fr[c][0], fv_[c][0]
            gap_rho = max(float(np.nanmax(np.abs(w_rho[c] - sol["rho"][c]))) for c in g.cells)
            gap_v = max(float(np.nanmax(np.abs(w_v[c] - sol["v"][c]))) for c in g.cells)
            # Free-running: the whole horizon from its first observed state, no restarts --
            # what a simulation with these parameters does on its own.
            f_rho, f_v = forward_simulate(g, shared)
            frho = np.stack([f_rho[f"m{x}"] for x in X], axis=1)
            fv = np.stack([f_v[f"m{x}"] for x in X], axis=1)
            forward = {"windowed_max_abs_rho_veh_per_km": gap_rho, "windowed_max_abs_v_kmh": gap_v,
                       "free_running_mape_vs_observed": {"rho": mape(frho[sl], g.rho[sl][:, X]),
                                                         "q": mape((frho * fv)[sl], g.q[sl][:, X]),
                                                         "v": mape(fv[sl], g.v[sl][:, X])}}
            states.update(fwd_rho=frho, fwd_v=fv)
            print(f"{day} road {road_id}: windowed forward re-simulation vs NLP states (all cells): max |d rho| "
                  f"{gap_rho:.3g} veh/km, max |d v| {gap_v:.3g} km/h; free-running {g.K}-step MAPE "
                  + ", ".join(f"{k} {val:.2f}%" for k, val in forward["free_running_mape_vs_observed"].items()),
                  flush=True)
        results.append({
            "day": day, "road_id": road_id, "joint_days": days if len(days) > 1 else None,
            "model": "network METANET (ramps as cells, merge term, measured exit shares, counted on-ramp inflow)",
            "window": {"t0": g.t0, "offset_s": args.offset, "hours": args.hours, "steps": g.K},
            "grid": {"segment_length_m": g.L_m, "time_step_s": g.d_s, "segments": g.n, "interior": X,
                     "lambda": g.lam_main.tolist(),
                     "segments_s": [[float(a), float(b)] for a, b in zip(g.seg_lo, g.seg_hi)],
                     "onramps": g.onramps, "offramps": g.offramps, "exit_share": g.exit_share,
                     "ramp_length_m": g.ramp_L_m, "ramp_lambda": g.ramp_lam,
                     "ramps_covered_by_boundary": g.dropped},
            "bounds": {"mainline": BOUNDS, "ramps": RAMP_BOUNDS, "merge_delta": MERGE_DELTA_BOUNDS},
            "weights": WEIGHTS,
            "stability": {"constrained": stability, "cfl_max": args.cfl_max if stability else None},
            "solver": {**solver, "max_iter": args.max_iter, "constr_viol_tol": args.constr_viol_tol},
            "objective": shared["objective"],
            "mape_percent_mainline": metrics,
            "merge_delta": shared["merge_delta"],
            "params_paper_units": {str(x): shared["params"][f"m{x}"] for x in X},
            "ramp_params_paper_units": {r: shared["params"][r] for r in g.ramp_q},
            "params_at_bound": pinned,
            "ramp_count_mean_veh_per_h": {r: float(np.mean(g.ramp_q[r])) for r in g.ramp_q},
            "forward_check": forward,
            "_states": states,
        })
    return results, {"grid": g0, "shared": shared, "pinned": pinned, "solver": solver}


def candidate_entry(info: dict) -> dict:
    """One road of a metanet_params_full.json candidate (network form)."""
    g, shared = info["grid"], info["shared"]
    X = g.interior
    segments = []
    for x in range(g.n):
        src = min(max(x, X[0]), X[-1])
        segments.append({"s_start": float(g.seg_lo[x]), "s_end": float(g.seg_hi[x]), "calibrated": x in X,
                         "lambda": float(g.lam_main[x]), "params": dict(shared["params"][f"m{src}"])})
    ramps = {r: dict(shared["params"][r]) for r in g.ramp_L_m}
    ramp_default = {k: float(np.median([p[k] for p in ramps.values()])) for k in BOUNDS} if ramps else \
        {k: float(np.median([shared["params"][f"m{x}"][k] for x in X])) for k in BOUNDS}
    return {"segments": segments, "ramps": ramps, "ramp_default": ramp_default,
            "merge_delta": shared["merge_delta"], "exit_share": g.exit_share,
            "params_at_bound": info["pinned"], "solver": info["solver"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=["2022-11-29", "2022-11-30"])
    p.add_argument("--roads", nargs="+", default=list(MAINLINE_ROADS), choices=list(MAINLINE_ROADS))
    p.add_argument("--offset", type=float, default=7200.0, help="seconds after the config's time_origin (06:00 local)")
    p.add_argument("--hours", type=float, default=1.0)
    # The grid (segment length, step) now comes from the dataset's segment network and
    # its config's "metanet_segments" block, not from arguments.
    # p.add_argument("--segment-length", type=float, default=200.0, help="target mainline segment length (m)")
    # p.add_argument("--time-step", type=float, default=5.0, help="step (s)")
    p.add_argument("--cfl-max", type=float, default=1.0)
    p.add_argument("--no-stability", action="store_true")
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--constr-viol-tol", type=float, default=1e-13)
    p.add_argument("--tee", action="store_true")
    p.add_argument("--linear-solver", default="ma57",
                   help="IPOPT linear_solver. On a 5-minute WB window: ma57 309 s, ma27 (IDAES default) 500 s, "
                        "mumps > 900 s")
    p.add_argument("--no-forward-check", action="store_true")
    p.add_argument("--warm-start-from", nargs="+", default=None,
                   help="network result JSONs (one per road; each road uses the one with its road_id): start from "
                        "its parameters, with every window's states from a forward simulation using them, instead "
                        "of from the data")
    p.add_argument("--window-minutes", type=float, default=None,
                   help="cut each day's horizon into independent windows of this length, each starting from the "
                        "observed state, sharing the parameters (default: one window per day)")
    p.add_argument("--joint", action="store_true",
                   help="one solve per road over all --days with shared parameters; writes a parameter candidate")
    p.add_argument("--output-dir", default=os.path.join(HERE, "run_data", "calibration_metanet_network_full"))
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(CONFIG_DIR, f"{args.days[0]}.json")) as h:
        # grid_settings = json.load(h).get("metanet_segments") or {"segment_length": 200.0, "time_step": 5.0}
        grid_settings = json.load(h).get("metanet_segments") or {"segment_length": msf.DEFAULT_SEGMENT_LENGTH,
                                                                 "time_step": msf.DEFAULT_TIME_STEP}
    seg_len, step = float(grid_settings["segment_length"]), float(grid_settings["time_step"])
    tag = f"L{int(round(seg_len))}_dt{step:g}" + ("_unconstrained" if args.no_stability else "")
    tag += f"_win{args.window_minutes:g}min" if args.window_minutes else ""
    groups = [list(args.days)] if args.joint else [[d] for d in args.days]
    for days in groups:
        candidate_roads = {}
        for road_id in args.roads:
            results, info = calibrate(days, road_id, args)
            for result in results:
                prefix = f"joint_{'+'.join(days)}_" if args.joint else ""
                out = os.path.join(args.output_dir, f"{prefix}{result['day']}_road{road_id}_{tag}.json")
                states = result.pop("_states")
                with open(out, "w") as h:
                    json.dump(result, h, indent=2)
                np.savez_compressed(out[:-len(".json")] + "_states.npz", **states)
                print(f"wrote {out}", flush=True)
            candidate_roads[road_id] = candidate_entry(info)
        if args.joint:
            candidate = {
                "source": {"script": os.path.basename(__file__), "model": "network METANET", "days": days,
                           "window": {"offset_s": args.offset, "hours": args.hours},
                           "grid": {"segment_length_m": seg_len, "time_step_s": step},
                           "configuration": tag, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                "units": "tau_s s, eta_km2_per_h km^2/h, kappa_veh_per_km_lane and rho_crit_veh_per_km_lane "
                         "veh/km/lane, v_free_kmh km/h, alpha and merge_delta dimensionless",
                "roads": candidate_roads,
            }
            out = os.path.join(args.output_dir, f"metanet_params_candidate_{'+'.join(days)}_{tag}.json")
            with open(out, "w") as h:
                json.dump(candidate, h, indent=2)
            print(f"wrote candidate {out}", flush=True)


if __name__ == "__main__":
    main()
