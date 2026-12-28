"""Calibrate METANET on the full I-24 MOTION corridor, following arXiv:2605.23042.

Full-corridor counterpart of sim_calibration_metanet.py (the 1-mile Optuna
calibration, left as it is). This one mirrors the paper -- Chan, Raghavan & Wu,
"Open-Source METANET Calibration for Reproducible Freeway Traffic Macroscopic
Simulation" (ITSC 2026) -- in the configuration the paper recommends,
segment-varying parameters with time-varying ramp flows ("SV-TV"):

* Model, eqs. (1)-(4), per mainline segment x and step t, in the paper's units
  (km, h, veh/km, km/h). rho and q are totals across the segment's lambda_x
  lanes; rho* and kappa are per lane:

    rho[t+1,x] = rho + (d/L) (q[t,x-1] - q[t,x] / (1 - beta[t,x]) + r[t,x])
    q[t,x]     = rho v
    v[t+1,x]   = v + (d/tau)(V[rho] - v) + (d v / L)(v[t,x-1] - v)
                   - (eta d / (tau L)) (rho[t,x+1]/lambda_{x+1} - rho/lambda) / (rho/lambda + kappa)
    V[rho]     = v* exp(-(1/alpha) (rho / (rho* lambda))^alpha)

* Calibration: a nonlinear program solved once by IPOPT (through Pyomo), with
  eqs. (1)-(3) as equality constraints at every interior segment and step,
  the per-segment parameters (tau, eta, kappa, v*, rho*, alpha) and the ramp
  terms as decision variables. On-ramp inflow r[t,x] and off-ramp split
  beta[t,x] exist only on segments where a ramp attaches (the paper's one-hot
  encoding) and are estimated, not taken from ramp data. Objective, eq. (5):

    sum_t sum_x  w_v ((v - v_obs)/v_max)^2 + w_rho ((rho - rho_obs)/rho_max)^2
               + w_q ((q - q_obs)/q_max)^2,     w_v = 20, w_rho = w_q = 1,

  each term normalised by the observed maximum. IPOPT runs with the paper's
  defaults: max_iter 20000, constraint-violation tolerance 1e-13, parameters
  initialised at the midpoint of their bounds.

* Two departures from the paper, both on by default (``--paper-bounds
  --no-stability`` restores the paper's formulation):

  - Bounds: Table I widened (BOUNDS vs PAPER_BOUNDS). Under Table I most
    segments ended with 3-5 parameters on a bound, v* on its 110 km/h floor
    although this corridor's free flow is ~100 km/h.
  - Stability: the explicit scheme is only stable when its characteristic
    speeds v +- c fit the grid, c^2 = (rho/lambda) eta / (tau (rho/lambda + kappa))
    from the anticipation term. Every state an update is evaluated at must
    satisfy (v + c) d / L <= ``--cfl-max`` (1 by default; it includes
    v d / L <= 1), and tau >= d (relaxation, d/tau <= 1). Without them the
    westbound NLP solutions sat in an unstable regime (tau 15 s, kappa 5,
    v* ~150 km/h): IPOPT met the constraints, but re-simulating forward drifted
    from its trajectory by up to 112 veh/km.

* Grid: the paper's 400 m segments and 10 s step, built from the dataset's
  100 m / 2 s collapsed data rather than a separate dataset build. Segment x
  covers [x L, (x+1) L) with L = road length / round(road length / 400 m);
  lambda_x is the length-weighted mean lane count of the 100 m stations it
  overlaps, so a lane that starts or ends mid-segment gives a fractional
  lambda_x (the paper's "4.25 lanes"). Observed density and flow are the
  overlap-weighted station values averaged over each 10 s block, and
  v = q / rho (Edie-consistent).

* Data: macro_metanet.parquet (ASM-smoothed, lane-collapsed) from
  simulation_dataset_full/<day>/. The paper's I-24 runs are 8-9 AM local on
  2022-11-29 and 2022-11-30; the config windows start at 06:00 local, so the
  defaults are those days with a 7200 s offset and 1 h.

* Boundaries: the first and last segment of each road are the boundary
  condition, as in the paper when they come from data: q[t,0] and v[t,0] are
  the first segment's observed flow and speed, rho[t,N+1] (with its own
  lambda) the last segment's observed density. The interior segments are
  simulated and scored. The initial state is the observed one at t = 0.

Not specified by the paper and chosen here: states are bounded below
(rho >= 1e-3 veh/km so (rho/(rho* lambda))^alpha stays differentiable, v >= 0)
and initialised at the observations; the normalising maxima are taken over the
scored observations; each mainline road is calibrated as its own problem.

After solving, the calibrated parameters and ramp schedules are re-simulated
with simulation.py's METANETModel on the same grid and boundary data
(``--no-forward-check`` skips it). Both implement eqs. (1)-(4), so the forward
run reproduces the NLP's states up to the solver tolerance; the maximum gap is
reported.

Outputs, per day and road, ``<output-dir>/<day>_road<id>.json``: segments
(extent, lambda, ramps), calibrated parameters per segment (paper units and
SI), ramp schedules, the paper's MAPE metrics for rho, q and v, solver status
and the forward-check gap.

Multi-day joint solve (``--joint``): one NLP per road over all ``--days``, the
model parameters shared by every day, each day with its own states, initial
state, boundaries and ramp terms; eq. (5) summed over the days with the
normalising maxima pooled. Per-day results are written as before (prefixed
``joint_<days>_``), plus a parameter candidate
``metanet_params_candidate_<days>_<tag>.json`` in metanet_params_full.json's
format. Promoting it is a deliberate copy, after which the dataset's
network_metanet stage applies it (see metanet_params_full.py).

Usage::

    python3.12 sim_calibration_metanet_full.py
    python3.12 sim_calibration_metanet_full.py --days 2022-11-30 --roads 2
    python3.12 sim_calibration_metanet_full.py --segment-invariant --time-invariant-ramps   # paper ablations
    python3.12 sim_calibration_metanet_full.py --joint --days 2022-11-29 2022-11-30        # shared parameters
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

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "config_full")
MAINLINE_ROADS = ("1", "2")

# Paper Table I bounds, paper units (tau in seconds here; the paper writes it in
# hours as 15/3600-60/3600). Used with --paper-bounds.
PAPER_BOUNDS = {
    "tau_s": (5.0, 60.0),
    "eta_km2_per_h": (15.0, 60.0),
    "kappa_veh_per_km_lane": (5.0, 60.0),
    "v_free_kmh": (110.0, 150.0),
    "rho_crit_veh_per_km_lane": (15.0, 50.0),
    "alpha": (1.0, 4.0),
}
# Default bounds: Table I widened. Under Table I most segments ended with 3-5
# parameters on a bound (2026-11-24 run): v* at its 110 km/h floor although this
# corridor's free flow is ~100 km/h, rho* at 15 or 100, tau at 15 or 60, eta and
# kappa at either end. tau's floor is also raised to the step by the stability
# condition delta/tau <= 1 (see build_nlp), whatever is written here.

"""
BOUNDS = {
    "tau_s": (1.0, 150.0),
    "eta_km2_per_h": (1.0, 150.0),
    "kappa_veh_per_km_lane": (0.1, 100.0),
    "v_free_kmh": (20.0, 160.0),
    "rho_crit_veh_per_km_lane": (1.0, 100.0),
    "alpha": (0.1, 10.0),
}
"""

BOUNDS = {
    "tau_s": (5.0, 60.0),
    "eta_km2_per_h": (5.0, 90.0),
    "kappa_veh_per_km_lane": (1.0, 100.0),
    "v_free_kmh": (80.0, 130.0),
    "rho_crit_veh_per_km_lane": (15.0, 40.0),
    "alpha": (1.0, 3.0),
}
R_BOUNDS = (0.0, 2000.0)     # on-ramp inflow, veh/h
BETA_BOUNDS = (0.0, 0.9)     # off-ramp split ratio
WEIGHTS = {"v":20.0, "rho": 1.0, "q": 1.0}
RHO_FLOOR = 1e-3             # veh/km, keeps the power in V[rho] differentiable


# --------------------------------------------------------------------------- #
# Segments and observations
# --------------------------------------------------------------------------- #
class RoadSegments:
    """One mainline road on the paper's grid: segment geometry, lambda_x, ramp
    attachments, and the observations (paper units), all as numpy arrays.

    rho[t, x] veh/km (total), q[t, x] veh/h, v[t, x] km/h for t = 0..K (block t
    covers [t0 + t d, t0 + (t+1) d)) and x = 0..N-1 (0 and N-1 are boundaries).
    """

    def __init__(self, config: dict, road_id: str, offset_s: float, hours: float,
                 segment_length_m: float, time_step_s: float):
        ds = os.path.join(HERE, config["storage_locations"]["simulation_dataset"])
        with open(os.path.join(ds, "network_metanet.json")) as h:
            net = json.load(h)
        with open(os.path.join(ds, "network_metanet_meta.json")) as h:
            lanes_meta = json.load(h)["lanes_per_cell"]
        self.road_id = road_id
        road = net["roads"][road_id]
        stations = sorted(road["cells"].values(), key=lambda c: c["start_s"])
        self.station_ids = [c["cell_id"] for c in stations]
        s0 = np.array([c["start_s"] for c in stations])
        s1 = np.array([c["end_s"] for c in stations])
        lanes = np.array([float(lanes_meta[f"{road_id}/{c['cell_id']}"]) for c in stations])
        self.length_m = float(s1[-1] - s0[0])
        self.n = max(3, int(round(self.length_m / segment_length_m)))
        self.L_m = self.length_m / self.n
        self.L_km = self.L_m / 1000.0
        self.d_s = float(time_step_s)
        self.d_h = self.d_s / 3600.0
        seg_lo = s0[0] + self.L_m * np.arange(self.n)
        seg_hi = seg_lo + self.L_m
        # overlap weights: W[x, k] = |segment x  /\  station k| / L
        W = np.clip(np.minimum(seg_hi[:, None], s1[None, :]) - np.maximum(seg_lo[:, None], s0[None, :]), 0.0, None)
        self.W = W / self.L_m
        self.lam = self.W @ lanes
        self.seg_lo, self.seg_hi = seg_lo, seg_hi

        # Ramps: off-ramps fed from a mainline station, on-ramps feeding one; each
        # goes to the segment holding that station's midpoint.
        station_index = {cid: k for k, cid in enumerate(self.station_ids)}
        mids = 0.5 * (s0 + s1)
        self.onramps: Dict[int, List[str]] = {}
        self.offramps: Dict[int, List[str]] = {}
        for c in stations:
            for orid, _ in c["outflow_connections"]:
                if orid != road_id:
                    x = self.segment_of(mids[station_index[c["cell_id"]]])
                    self.offramps.setdefault(x, []).append(orid)
        for rid, r in net["roads"].items():
            if rid in MAINLINE_ROADS:
                continue
            for c in r["cells"].values():
                for orid, ocid in c["outflow_connections"]:
                    if orid == road_id:
                        x = self.segment_of(mids[station_index[ocid]])
                        self.onramps.setdefault(x, []).append(rid)

        # Observations on the grid.
        self.t0 = float(config["time_origin"]) + float(offset_s)
        self.K = int(round(hours * 3600.0 / self.d_s))
        t_end = self.t0 + (self.K + 1) * self.d_s
        df = pd.read_parquet(os.path.join(ds, "macro_metanet.parquet"),
                             filters=[("road_id", "==", road_id), ("time", ">=", self.t0), ("time", "<", t_end)])
        if df.empty:
            raise SystemExit(f"no macro_metanet data for road {road_id} in [{self.t0}, {t_end})")
        df["block"] = np.floor((df["time"].to_numpy() - self.t0) / self.d_s + 1e-9).astype(int)
        df["flow"] = df["density"] * df["velocity"]
        g = df.groupby(["block", "cell_id"])[["density", "flow"]].mean()
        rho_st = g["density"].unstack("cell_id").reindex(index=range(self.K + 1), columns=self.station_ids)
        q_st = g["flow"].unstack("cell_id").reindex(index=range(self.K + 1), columns=self.station_ids)
        missing = int(rho_st.isna().to_numpy().sum())
        if missing:
            # Gap-free in practice (ASM); fill along time, then space, rather than fail.
            print(f"road {road_id}: {missing} missing station-blocks filled from neighbours", flush=True)
            rho_st = rho_st.ffill().bfill().T.ffill().bfill().T
            q_st = q_st.ffill().bfill().T.ffill().bfill().T
        rho_seg = rho_st.to_numpy() @ self.W.T          # veh/m, total
        q_seg = q_st.to_numpy() @ self.W.T              # veh/s
        self.rho = rho_seg * 1000.0                     # veh/km
        self.q = q_seg * 3600.0                         # veh/h
        self.v = np.where(self.rho > 1e-9, self.q / np.maximum(self.rho, 1e-9), 0.0)  # km/h

    def segment_of(self, s: float) -> int:
        return int(min(max(math.floor(s / self.L_m), 0), self.n - 1))

    @property
    def interior(self) -> List[int]:
        return list(range(1, self.n - 1))

    def describe(self) -> str:
        on = {x: v for x, v in self.onramps.items() if 0 < x < self.n - 1}
        off = {x: v for x, v in self.offramps.items() if 0 < x < self.n - 1}
        dropped = [r for x, rs in list(self.onramps.items()) + list(self.offramps.items())
                   if not 0 < x < self.n - 1 for r in rs]
        return (f"road {self.road_id}: {self.n} segments of {self.L_m:.1f} m ({self.n - 2} interior), "
                f"lambda {np.round(self.lam, 2).tolist()}, on-ramps {on}, off-ramps {off}"
                + (f", ramps in boundary segments (absorbed by the BC): {dropped}" if dropped else ""))


# --------------------------------------------------------------------------- #
# Nonlinear program (paper eqs. 1-5)
# --------------------------------------------------------------------------- #
def effective_bounds(bounds: Dict[str, Tuple[float, float]], seg: "RoadSegments",
                     stability: bool) -> Dict[str, Tuple[float, float]]:
    """`bounds` with tau's floor raised to the step when the stability constraints
    are on (relaxation: delta/tau <= 1)."""
    out = dict(bounds)
    if stability:
        lo, hi = out["tau_s"]
        out["tau_s"] = (max(lo, seg.d_s), max(hi, seg.d_s))
    return out


def wave_speed_sq(rho_lane, tau_s, eta, kappa):
    """c^2 (km/h)^2 of METANET's characteristic speeds v +- c: the anticipation term
    -(eta/(tau (rho_l + kappa))) d rho_l/dx with continuity gives
    c^2 = rho_l * eta / (tau * (rho_l + kappa)), tau in hours."""
    return rho_lane * eta * 3600.0 / (tau_s * (rho_lane + kappa))


def build_nlp(segs: List[RoadSegments], segment_varying: bool, time_varying_ramps: bool,
              bounds: Optional[Dict[str, Tuple[float, float]]] = None, cfl_max: Optional[float] = None):
    """The paper's NLP over one or more days of the same road.

    The model parameters (per segment, or one set with ``segment_varying`` off)
    are shared by every day; each day d keeps its own states rho[d,t,x], v[d,t,x],
    initial state, boundary data and ramp terms r[d,...], beta[d,...]. One day is
    the paper's formulation; several is the multi-day joint solve, whose objective
    is eq. (5) summed over the days with the maxima pooled across them.

    With `cfl_max` set, every state an update is evaluated at must also satisfy
    the explicit scheme's stability condition (v + c) * delta / L <= cfl_max
    (which includes v * delta / L <= cfl_max), with c the characteristic speed of
    wave_speed_sq; tau's floor is in `bounds`."""
    import pyomo.environ as pe

    bounds = bounds or BOUNDS
    seg0 = segs[0]
    for s in segs[1:]:
        if s.n != seg0.n or s.K != seg0.K or not np.allclose(s.lam, seg0.lam) or abs(s.L_m - seg0.L_m) > 1e-9:
            raise SystemExit("joint solve: the days' grids differ (segments, lambda or window length)")
    D = list(range(len(segs)))
    X = seg0.interior
    first, last = X[0], X[-1]
    K = seg0.K
    on_x = sorted(x for x in seg0.onramps if x in X)
    off_x = sorted(x for x in seg0.offramps if x in X)
    m = pe.ConcreteModel(name=f"metanet_road{seg0.road_id}")
    m.D = pe.Set(initialize=D, ordered=True)
    m.T = pe.RangeSet(0, K)
    m.Tm = pe.RangeSet(0, K - 1)
    m.X = pe.Set(initialize=X, ordered=True)

    def init_rho(m, d, t, x):
        return max(float(segs[d].rho[t, x]), RHO_FLOOR)

    def init_v(m, d, t, x):
        return max(float(segs[d].v[t, x]), 0.0)

    m.rho = pe.Var(m.D, m.T, m.X, bounds=(RHO_FLOOR, None), initialize=init_rho)
    m.v = pe.Var(m.D, m.T, m.X, bounds=(0.0, None), initialize=init_v)
    for d in D:
        for x in X:
            m.rho[d, 0, x].fix(init_rho(m, d, 0, x))
            m.v[d, 0, x].fix(init_v(m, d, 0, x))

    m.P = pe.Set(initialize=X if segment_varying else ["all"], ordered=True)
    for name, (lo, hi) in bounds.items():
        setattr(m, name, pe.Var(m.P, bounds=(lo, hi), initialize=0.5 * (lo + hi)))

    def par(name, x):
        return getattr(m, name)[x if segment_varying else "all"]

    m.ON = pe.Set(initialize=on_x, ordered=True)
    m.OFF = pe.Set(initialize=off_x, ordered=True)
    mid_r, mid_b = 0.5 * sum(R_BOUNDS), 0.5 * sum(BETA_BOUNDS)
    if time_varying_ramps:
        m.r = pe.Var(m.D, m.Tm, m.ON, bounds=R_BOUNDS, initialize=mid_r)
        m.beta = pe.Var(m.D, m.Tm, m.OFF, bounds=BETA_BOUNDS, initialize=mid_b)
    else:
        m.r = pe.Var(m.D, m.ON, bounds=R_BOUNDS, initialize=mid_r)
        m.beta = pe.Var(m.D, m.OFF, bounds=BETA_BOUNDS, initialize=mid_b)

    def r_of(d, t, x):
        if x not in on_x:
            return 0.0
        return m.r[d, t, x] if time_varying_ramps else m.r[d, x]

    def beta_of(d, t, x):
        if x not in off_x:
            return 0.0
        return m.beta[d, t, x] if time_varying_ramps else m.beta[d, x]

    L, dh, ds = seg0.L_km, seg0.d_h, seg0.d_s
    lam = seg0.lam

    def q(d, t, x):
        return m.rho[d, t, x] * m.v[d, t, x]

    def density_rule(m, d, t, x):
        q_up = float(segs[d].q[t, 0]) if x == first else q(d, t, x - 1)
        out = q(d, t, x) / (1.0 - beta_of(d, t, x)) if x in off_x else q(d, t, x)
        return m.rho[d, t + 1, x] == m.rho[d, t, x] + (dh / L) * (q_up - out + r_of(d, t, x))

    def speed_rule(m, d, t, x):
        rho, v = m.rho[d, t, x], m.v[d, t, x]
        tau, eta, kappa = par("tau_s", x), par("eta_km2_per_h", x), par("kappa_veh_per_km_lane", x)
        vf, rc, a = par("v_free_kmh", x), par("rho_crit_veh_per_km_lane", x), par("alpha", x)
        V = vf * pe.exp(-(1.0 / a) * (rho / (rc * lam[x])) ** a)
        v_up = float(segs[d].v[t, 0]) if x == first else m.v[d, t, x - 1]
        if x == last:
            rho_dn_lane = float(segs[d].rho[t, seg0.n - 1]) / float(lam[seg0.n - 1])
        else:
            rho_dn_lane = m.rho[d, t, x + 1] / float(lam[x + 1])
        rho_lane = rho / float(lam[x])
        return m.v[d, t + 1, x] == (v + (ds / tau) * (V - v) + (dh * v / L) * (v_up - v)
                                    - (eta * ds / (tau * L)) * (rho_dn_lane - rho_lane) / (rho_lane + kappa))

    m.density = pe.Constraint(m.D, m.Tm, m.X, rule=density_rule)
    m.speed = pe.Constraint(m.D, m.Tm, m.X, rule=speed_rule)

    if cfl_max is not None:
        # Stability of the explicit scheme at every state an update uses (t < K):
        # (v + c) delta / L <= C, written without the square root as
        #   v <= u_max   and   (u_max - v)^2 >= c^2,    u_max = C L / delta.
        u_max = float(cfl_max) * L / dh

        def cfl_speed_rule(m, d, t, x):
            return m.v[d, t, x] <= u_max

        def cfl_wave_rule(m, d, t, x):
            rho_lane = m.rho[d, t, x] / float(lam[x])
            c2 = wave_speed_sq(rho_lane, par("tau_s", x), par("eta_km2_per_h", x), par("kappa_veh_per_km_lane", x))
            return (u_max - m.v[d, t, x]) ** 2 >= c2

        m.cfl_speed = pe.Constraint(m.D, m.Tm, m.X, rule=cfl_speed_rule)
        m.cfl_wave = pe.Constraint(m.D, m.Tm, m.X, rule=cfl_wave_rule)

    # eq. (5), over the scored (interior, t >= 1) observations of every day.
    obs = slice(1, K + 1)
    vmax = max(float(np.max(s.v[obs, X])) for s in segs)
    rmax = max(float(np.max(s.rho[obs, X])) for s in segs)
    qmax = max(float(np.max(s.q[obs, X])) for s in segs)
    m.objective = pe.Objective(expr=sum(
        WEIGHTS["v"] * ((m.v[d, t, x] - float(segs[d].v[t, x])) / vmax) ** 2
        + WEIGHTS["rho"] * ((m.rho[d, t, x] - float(segs[d].rho[t, x])) / rmax) ** 2
        + WEIGHTS["q"] * ((q(d, t, x) - float(segs[d].q[t, x])) / qmax) ** 2
        for d in D for t in range(1, K + 1) for x in X), sense=pe.minimize)
    return m


def solve_nlp(m, max_iter: int, constr_viol_tol: float, tee: bool):
    import idaes  # noqa: F401  (puts the IDAES-provided IPOPT on PATH)
    import pyomo.environ as pe

    solver = pe.SolverFactory("ipopt")
    solver.options["max_iter"] = int(max_iter)
    solver.options["constr_viol_tol"] = float(constr_viol_tol)
    t = time.time()
    res = solver.solve(m, tee=tee)
    return {"status": str(res.solver.status), "termination": str(res.solver.termination_condition),
            "seconds": round(time.time() - t, 1)}


def extract(m, segs: List[RoadSegments], segment_varying: bool, time_varying_ramps: bool) -> Tuple[dict, List[dict]]:
    """(shared, per_day): the shared parameters and objective, and per day its
    states, ramp schedules and largest Courant number. Each per-day dict also
    carries the shared "params", which is what forward_simulate reads."""
    import pyomo.environ as pe

    seg0 = segs[0]
    X, K = seg0.interior, seg0.K
    params = {}
    for x in X:
        key = x if segment_varying else "all"
        params[x] = {name: float(pe.value(getattr(m, name)[key])) for name in BOUNDS}
    per_day = []
    for d, seg in enumerate(segs):
        rho = np.full((K + 1, seg.n), np.nan)
        v = np.full((K + 1, seg.n), np.nan)
        for t in range(K + 1):
            for x in X:
                rho[t, x] = pe.value(m.rho[d, t, x])
                v[t, x] = pe.value(m.v[d, t, x])
        # Largest Courant number of the characteristic speed v + c over the states updates use.
        courant = 0.0
        for x in X:
            p = params[x]
            rl = rho[:K, x] / float(seg.lam[x])
            c = np.sqrt(np.maximum(wave_speed_sq(rl, p["tau_s"], p["eta_km2_per_h"], p["kappa_veh_per_km_lane"]), 0.0))
            courant = max(courant, float(np.max((v[:K, x] + c) * seg.d_h / seg.L_km)))
        r = {x: [float(pe.value(m.r[d, t, x] if time_varying_ramps else m.r[d, x])) for t in range(K)] for x in m.ON}
        beta = {x: [float(pe.value(m.beta[d, t, x] if time_varying_ramps else m.beta[d, x])) for t in range(K)]
                for x in m.OFF}
        per_day.append({"rho": rho, "v": v, "q": rho * v, "params": params, "r": r, "beta": beta,
                        "max_courant": courant})
    return {"params": params, "objective": float(pe.value(m.objective))}, per_day


def mape(sim: np.ndarray, obs: np.ndarray) -> float:
    ok = np.abs(obs) > 1e-6
    return float(100.0 * np.mean(np.abs(sim[ok] - obs[ok]) / np.abs(obs[ok])))


# --------------------------------------------------------------------------- #
# Forward re-simulation in simulation.py
# --------------------------------------------------------------------------- #
def forward_simulate(seg: RoadSegments, sol: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Run METANETModel on the interior segments with the calibrated parameters,
    ramp schedules and the same boundary data; returns rho (veh/km), v (km/h)."""
    from simulation import (Cell, METANETModel, METANETParams, Network, NoLaneChange, Road, Simulation,
                            TriangularFD)

    X, K, rid = seg.interior, seg.K, seg.road_id
    cid = {x: f"road_{rid}_segment_{x}" for x in X}
    width = 3.66 * float(np.max(seg.lam))
    road = Road(road_id=rid, left_polyline=[(0.0, 0.0), (seg.length_m, 0.0)],
                right_polyline=[(0.0, -width), (seg.length_m, -width)],
                lane_data={-1: {"lateral_position": 0.0, "width": width}})
    dummy_fd = TriangularFD(v_f=30.0, w=5.0, rho_j=0.12 * float(np.max(seg.lam)))  # unused under METANET
    for x in X:
        c = Cell(road_id=rid, cell_id=cid[x], lane=-1, start_s=float(x * seg.L_m), end_s=float((x + 1) * seg.L_m),
                 mass=float(seg.rho[0, x]) / 1000.0 * seg.L_m, mask_mass=0.0, velocity=float(seg.v[0, x]) / 3.6,
                 fd=dummy_fd, lane_change_model=NoLaneChange())
        road.cells[cid[x]] = c
    for x in X[:-1]:
        road.cells[cid[x]].outflow_connections.append((rid, cid[x + 1]))
        road.cells[cid[x + 1]].inflow_connections.append((rid, cid[x]))
    network = Network(network_id=f"metanet_segments_road{rid}", roads={rid: road})

    per_cell = {}
    for x in X:
        p = sol["params"][x]
        per_cell[(rid, cid[x])] = METANETParams.from_paper_units(
            tau_h=p["tau_s"] / 3600.0, eta_km2_per_h=p["eta_km2_per_h"],
            kappa_veh_per_km_lane=p["kappa_veh_per_km_lane"], v_free_kmh=p["v_free_kmh"],
            rho_crit_veh_per_km_lane=p["rho_crit_veh_per_km_lane"], alpha=p["alpha"], lanes=float(seg.lam[x]))
    first, last = (rid, cid[X[0]]), (rid, cid[X[-1]])
    model = METANETModel(
        params=next(iter(per_cell.values())), per_cell_params=per_cell,
        downstream_lanes_map={last: float(seg.lam[seg.n - 1])},
        onramp_flow_schedule={(rid, cid[x]): [r / 3600.0 for r in seq] for x, seq in sol["r"].items()},
        offramp_split_schedule={(rid, cid[x]): list(seq) for x, seq in sol["beta"].items()},
        schedule_origin=seg.t0, schedule_step=seg.d_s)
    sim = Simulation(network=network, time_resolution=seg.d_s, origin_time=seg.t0, macro_model=model)
    sim.record_rollout = False

    def boundaries(current_time, resolution):
        j = min(max(int(round((current_time - seg.t0) / seg.d_s)), 0), K)
        sim.inflow_boundary_map[first] = float(seg.q[j, 0]) / 3600.0
        model.upstream_velocity_map[first] = float(seg.v[j, 0]) / 3.6
        model.downstream_density_map[last] = float(seg.rho[j, seg.n - 1]) / 1000.0

    sim.register_prestep_callback(boundaries, "metanet_full_boundaries")
    rho = np.full((K + 1, seg.n), np.nan)
    v = np.full((K + 1, seg.n), np.nan)
    rho[0, X], v[0, X] = seg.rho[0, X], seg.v[0, X]
    cells = [network.get_cell(rid, cid[x]) for x in X]
    for t in range(1, K + 1):
        sim.step()
        rho[t, X] = [c.density * 1000.0 for c in cells]
        v[t, X] = [float(c.velocity) * 3.6 for c in cells]
    return rho, v


# --------------------------------------------------------------------------- #
def calibrate(days: List[str], road_id: str, args) -> Tuple[List[dict], dict]:
    """Solve one road over `days` (one day = the paper's per-day calibration; more =
    the joint solve with shared parameters). Returns (one result dict per day,
    the shared parameters + grid for candidate_entry)."""
    segs = []
    for day in days:
        with open(os.path.join(CONFIG_DIR, f"{day}.json")) as h:
            config = json.load(h)
        segs.append(RoadSegments(config, road_id, args.offset, args.hours, args.segment_length, args.time_step))
    seg0 = segs[0]
    print(f"{'+'.join(days)} {seg0.describe()}", flush=True)
    stability = not args.no_stability
    bounds = effective_bounds(PAPER_BOUNDS if args.paper_bounds else BOUNDS, seg0, stability)
    cfl = bounds["v_free_kmh"][1] / 3.6 * seg0.d_s / seg0.L_m
    if cfl > 1.0 and not stability:
        print(f"note: v*_max d / L = {cfl:.2f} > 1 at the upper v* bound and the stability constraints are "
              f"off; the explicit scheme can be outside its CFL limit (the paper's grid has the same property)",
              flush=True)
    sv, tv = not args.segment_invariant, not args.time_invariant_ramps
    m = build_nlp(segs, sv, tv, bounds=bounds, cfl_max=args.cfl_max if stability else None)
    # Before the stability constraints and widened bounds: Table I, no stability condition.
    # m = build_nlp(seg, sv, tv)
    solver = solve_nlp(m, args.max_iter, args.constr_viol_tol, args.tee)
    shared, per_day = extract(m, segs, sv, tv)
    X = seg0.interior
    sl = (slice(1, seg0.K + 1), X)
    pinned = {x: [k for k, (lo, hi) in bounds.items()
                  if min(p[k] - lo, hi - p[k]) <= 0.01 * (hi - lo)] for x, p in shared["params"].items()}
    print(f"{'+'.join(days)} road {road_id}: IPOPT {solver['termination']} in {solver['seconds']} s, objective "
          f"{shared['objective']:.4g}, {sum(map(len, pinned.values()))} of {6 * len(X)} parameters on a bound",
          flush=True)

    results = []
    for day, seg, sol in zip(days, segs, per_day):
        metrics = {"rho": mape(sol["rho"][sl], seg.rho[sl]), "q": mape(sol["q"][sl], seg.q[sl]),
                   "v": mape(sol["v"][sl], seg.v[sl])}
        metrics["mean"] = float(np.mean(list(metrics.values())))
        print(f"{day} road {road_id}: MAPE rho {metrics['rho']:.2f}% q {metrics['q']:.2f}% v {metrics['v']:.2f}% "
              f"(mean {metrics['mean']:.2f}%), max Courant (v+c) d/L {sol['max_courant']:.3f}", flush=True)
        forward = None
        states = {"nlp_rho": sol["rho"], "nlp_v": sol["v"], "obs_rho": seg.rho, "obs_v": seg.v, "obs_q": seg.q,
                  "lam": seg.lam}
        if not args.no_forward_check:
            f_rho, f_v = forward_simulate(seg, sol)
            states.update(fwd_rho=f_rho, fwd_v=f_v)
            forward = {
                "max_abs_rho_veh_per_km": float(np.nanmax(np.abs(f_rho[sl] - sol["rho"][sl]))),
                "max_abs_v_kmh": float(np.nanmax(np.abs(f_v[sl] - sol["v"][sl]))),
                "mape_vs_observed": {"rho": mape(f_rho[sl], seg.rho[sl]), "q": mape((f_rho * f_v)[sl], seg.q[sl]),
                                     "v": mape(f_v[sl], seg.v[sl])},
            }
            print(f"{day} road {road_id}: forward re-simulation vs NLP states: max |d rho| "
                  f"{forward['max_abs_rho_veh_per_km']:.3g} veh/km, max |d v| {forward['max_abs_v_kmh']:.3g} km/h",
                  flush=True)
        results.append({
            "day": day, "road_id": road_id, "paper": "arXiv:2605.23042",
            "joint_days": days if len(days) > 1 else None,
            "configuration": ("SV" if sv else "SI") + "-" + ("TV" if tv else "TI"),
            "window": {"t0": seg.t0, "offset_s": args.offset, "hours": args.hours, "steps": seg.K},
            "grid": {"segment_length_m": seg.L_m, "time_step_s": seg.d_s, "segments": seg.n,
                     "interior": X, "lambda": seg.lam.tolist(),
                     "segments_s": [[float(a), float(b)] for a, b in zip(seg.seg_lo, seg.seg_hi)],
                     "onramps": {str(x): v for x, v in seg.onramps.items()},
                     "offramps": {str(x): v for x, v in seg.offramps.items()}},
            "bounds": bounds, "bound_set": "paper Table I" if args.paper_bounds else "widened",
            "ramp_bounds": {"r_veh_per_h": R_BOUNDS, "beta": BETA_BOUNDS},
            "weights": WEIGHTS,
            "stability": {"constrained": stability, "cfl_max": args.cfl_max if stability else None,
                          "max_courant_v_plus_c": sol["max_courant"]},
            "solver": {**solver, "max_iter": args.max_iter, "constr_viol_tol": args.constr_viol_tol},
            "objective": shared["objective"],  # of the whole (possibly joint) problem
            "mape_percent": metrics,
            "params_paper_units": {str(x): p for x, p in shared["params"].items()},
            "params_at_bound": {str(x): v for x, v in pinned.items() if v},
            "onramp_flow_veh_per_h": {str(x): s for x, s in sol["r"].items()},
            "offramp_split": {str(x): s for x, s in sol["beta"].items()},
            "forward_check": forward,
            "_states": states,  # written to <output>_states.npz by main(), not to the JSON
        })
    return results, {"params": shared["params"], "seg": seg0, "bounds": bounds, "pinned": pinned,
                     "solver": solver}


def candidate_entry(shared: dict) -> dict:
    """One road of a metanet_params_full.json candidate: every segment of the
    road (boundary segments take their interior neighbour's values) and the ramp
    default (per-parameter median over the calibrated segments)."""
    seg, params = shared["seg"], shared["params"]
    X = seg.interior
    segments = []
    for x in range(seg.n):
        src = min(max(x, X[0]), X[-1])
        segments.append({"s_start": float(seg.seg_lo[x]), "s_end": float(seg.seg_hi[x]),
                         "calibrated": x in params, "lambda": float(seg.lam[x]), "params": dict(params[src])})
    ramp_default = {k: float(np.median([params[x][k] for x in X])) for k in BOUNDS}
    return {"segments": segments, "ramp_default": ramp_default,
            "params_at_bound": {str(x): v for x, v in shared["pinned"].items() if v},
            "solver": shared["solver"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=["2022-11-29", "2022-11-30"])
    p.add_argument("--roads", nargs="+", default=list(MAINLINE_ROADS), choices=list(MAINLINE_ROADS))
    p.add_argument("--offset", type=float, default=7200.0, help="seconds after the config's time_origin (06:00 local)")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--segment-length", type=float, default=400.0, help="target segment length L (m)")
    p.add_argument("--time-step", type=float, default=10.0, help="step d (s); must be a multiple of the data's 2 s")
    p.add_argument("--segment-invariant", action="store_true", help="one parameter set per road (paper's SI)")
    p.add_argument("--time-invariant-ramps", action="store_true", help="one r / beta per ramp segment (paper's TI)")
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--constr-viol-tol", type=float, default=1e-13)
    p.add_argument("--paper-bounds", action="store_true", help="the paper's Table I bounds instead of the widened ones")
    p.add_argument("--cfl-max", type=float, default=1.0,
                   help="stability: (v + c) * d / L <= this at every updated state (default 1)")
    p.add_argument("--no-stability", action="store_true",
                   help="drop the stability constraints and tau >= d (the paper's formulation)")
    p.add_argument("--tee", action="store_true", help="print IPOPT's log")
    p.add_argument("--no-forward-check", action="store_true")
    p.add_argument("--joint", action="store_true",
                   help="one solve per road over all --days with shared parameters (per-day states and ramps), "
                        "and write a metanet_params_full.json candidate")
    p.add_argument("--output-dir", default=os.path.join(HERE, "run_data", "calibration_metanet_full"))
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tag = ("SI" if args.segment_invariant else "SV") + "_" + ("TI" if args.time_invariant_ramps else "TV")
    tag += "_tableI" if args.paper_bounds else ""
    tag += "_unconstrained" if args.no_stability else ""
    groups = [list(args.days)] if args.joint else [[day] for day in args.days]
    for days in groups:
        candidate_roads = {}
        for road_id in args.roads:
            results, shared = calibrate(days, road_id, args)
            for result in results:
                prefix = f"joint_{'+'.join(days)}_" if args.joint else ""
                out = os.path.join(args.output_dir, f"{prefix}{result['day']}_road{road_id}_{tag}.json")
                states = result.pop("_states")
                with open(out, "w") as h:
                    json.dump(result, h, indent=2)
                # The NLP's state trajectories (paper units, NaN on boundary segments),
                # observations and forward re-simulation, for post-hoc analysis.
                np.savez_compressed(out[:-len(".json")] + "_states.npz", **states)
                print(f"wrote {out}", flush=True)
            candidate_roads[road_id] = candidate_entry(shared)
        if args.joint:
            # A candidate in metanet_params_full.json's format; promoting it is a
            # deliberate copy (see metanet_params_full.py), never done here.
            candidate = {
                "source": {"script": os.path.basename(__file__), "paper": "arXiv:2605.23042", "days": days,
                           "window": {"offset_s": args.offset, "hours": args.hours},
                           "grid": {"segment_length_m": args.segment_length, "time_step_s": args.time_step},
                           "configuration": tag, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                "units": "tau_s s, eta_km2_per_h km^2/h, kappa_veh_per_km_lane and rho_crit_veh_per_km_lane "
                         "veh/km/lane, v_free_kmh km/h, alpha dimensionless",
                "roads": candidate_roads,
            }
            out = os.path.join(args.output_dir, f"metanet_params_candidate_{'+'.join(days)}_{tag}.json")
            with open(out, "w") as h:
                json.dump(candidate, h, indent=2)
            print(f"wrote candidate {out}\n  promote with: cp {out} {os.path.join(HERE, 'metanet_params_full.json')}",
                  flush=True)
    # Before --joint: one solve per day and road.
    # for day in args.days:
    #     for road_id in args.roads:
    #         result = calibrate(day, road_id, args)
    #         ...


if __name__ == "__main__":
    main()
