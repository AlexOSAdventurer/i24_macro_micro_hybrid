"""Per-lane network METANET calibration on the full corridor (forward, windowed
single shooting), the per-lane counterpart of
sim_calibration_metanet_network_full_forward.py.

Model: one METANET cell per lane per 100 m station on network.json (the LWR map's
cells, ramps, lane drops/adds, exit lanes), exactly as metanet_lanes_full.
build_lane_simulation runs it in simulation.py (METANETModel(lateral=True)):

* each lane's first and last mainline cell pinned to its data before and after each
  step; on-ramps fed by trajectory counts at their first cell; off-ramps discharge;
* edge flows as Simulation._compute_active_edge_flows with METANET's receiving flow
  (supply constraint): demand split equally over successors (an exit lane sends all
  to its ramp), min(demand share, receiver supply), receivers' inflow scaled down
  together past their supply; optional origin queues (per lane upstream, per on-ramp);
* lane changing as METANETModel.lateral_delta_density (speed incentive on METANET
  speeds with the station's lane-change rate, mandatory drop / exit terms, gap
  acceptance 1 - rho/rho_max), lane changers keep their speed;
* eq. (3) with the network junction rules (merge: flow-weighted upstream speed, on-ramp
  merge term; diverge: virtual downstream density), as METANETModel.advance.

Parameters (fitted): per cell the 7 METANET parameters (tau, eta, kappa, v*, rho*,
alpha, rho_max), per mainline station one lane-change rate (1/s), one merge delta.
Loss: eq. (5) per lane on the interior mainline cells.

Backends: "torch" (this module, the reference) and "jax" (metanet_lanes_jax, the same
arithmetic jit-compiled). ``--check`` compares this simulator with simulation.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import metanet_lanes_full as mlf
import metanet_segments_full as msf
import sim_calibration_metanet_network_full as net

HERE = os.path.dirname(os.path.abspath(__file__))
DT = torch.float64
torch.set_default_dtype(DT)
PARAMS = ["tau_s", "eta_km2_per_h", "kappa_veh_per_km_lane", "v_free_kmh", "rho_crit_veh_per_km_lane", "alpha",
          "rho_max_veh_per_km_lane"]
BOUNDS = dict(net.BOUNDS, rho_max_veh_per_km_lane=(110.0, 150.0))
RAMP_BOUNDS = dict(net.RAMP_BOUNDS, rho_max_veh_per_km_lane=(110.0, 150.0))
RATE_BOUNDS = (0.0, 1.0)          # lane-change rate, 1/s (the LWR map uses ~0.23)
MD_BOUNDS = net.MERGE_DELTA_BOUNDS


def day_config_path(day: str) -> str:
    """The config of a --days entry: config_full/<day>.json (the 2022 days), else
    config_full/<year>/<day>.json (the live-database days, e.g. config_full/2026/2026-12-02.json)."""
    flat = os.path.join(net.CONFIG_DIR, f"{day}.json")
    if os.path.exists(flat):
        return flat
    by_year = os.path.join(net.CONFIG_DIR, day[:4], f"{day}.json")
    if os.path.exists(by_year):
        return by_year
    raise SystemExit(f"day {day}: neither {flat} nor {by_year} exists")


# --------------------------------------------------------------------------- #
# Topology (numpy; shared by both backends)
# --------------------------------------------------------------------------- #
class LaneTopology:
    """The road's lane cells (all kept cells, fixed order) as index arrays."""

    def __init__(self, config: dict, road: str, d_s: float):
        from simulation import MandatoryLaneChange, Network, SpeedIncentiveLaneChange, _overlapping_pairs

        netd, meta, keep = mlf.load_lane_network(config, [road])
        self.network = network = Network.from_dict(netd)
        self.road = road
        self.kinds = mlf.ramp_kinds(netd, [road])
        cells = sorted((c for r in network.roads.values() for c in r.cells.values()),
                       key=lambda c: (c.road_id != road, c.road_id, c.lane, c.start_s))
        self.cells = cells
        self.ids = [c.cell_id for c in cells]
        self.keys = [(c.road_id, c.cell_id) for c in cells]
        idx = {k: i for i, k in enumerate(self.keys)}
        self.idx = idx
        C = len(cells)
        self.C = C
        self.L = np.array([c.length / 1000.0 for c in cells])                      # km
        self.is_main = np.array([c.road_id == road for c in cells])
        self.sources = [idx[tuple(x)] for x in meta["sources"] if x[0] == road]
        self.sinks = [idx[tuple(x)] for x in meta["sinks"] if x[0] == road]
        bset = set(self.sources) | set(self.sinks)
        self.boundary = sorted(bset)
        self.loss_idx = np.array([i for i in range(C) if self.is_main[i] and i not in bset])
        # on-ramp entry cells (fed by counts), in a fixed order
        self.onramps = sorted(r for r, k in self.kinds.items() if k == "on")
        self.on_idx = np.array([idx[(r, min(network.roads[r].cells.values(), key=lambda c: c.start_s).cell_id)]
                                for r in self.onramps], dtype=int)
        # beta of off-ramps (for the exit-lane target) -- network resolves it into the MLC models
        # --- edges: equal split over successors (no lane splits towards a ramp with beta) ---
        src, dst, share = [], [], []
        preds = {i: [] for i in range(C)}
        succs = {i: [] for i in range(C)}
        for i, c in enumerate(cells):
            out = [idx[tuple(x)] for x in c.outflow_connections if tuple(x) in idx]
            for j in out:
                src.append(i)
                dst.append(j)
                share.append(1.0 / len(out))
                succs[i].append(j)
                preds[j].append(i)
            rr = {cells[j].road_id for j in out}
            # if len(out) > 1 and any(cells[j].road_id != c.road_id for j in out):
            #     raise SystemExit(f"{c.cell_id}: a lane that splits towards a ramp is not supported "
            #                      f"(Simulation._diverge_edge_demands' beta rule); westbound has none")
            # (now supported: self.diverges below, applied in simulate() -- eastbound has two)
        self.e_src, self.e_dst, self.e_share = np.array(src), np.array(dst), np.array(share)
        # --- off-ramp diverges with an exit probability (Simulation._diverge_edge_demands) ---
        # Per ramp: the off-ramp takes beta x the cross-section demand X at the gore (cells
        # of the feeders' road with start < s_g <= end, s_g the first feeder's end).
        # Feeders whose only successors are the ramp send it all their demand (the equal
        # split already does that); feeders that also continue supply the rest,
        # max(0, beta X - dedicated), in proportion to their demand and never more than
        # it, and send what is left to their other successors in equal parts.
        beta_of = {}
        for c in cells:
            if c.exit_probability is not None:
                beta_of.setdefault(c.road_id, float(c.exit_probability))
        self.diverges = []
        for rid, b in beta_of.items():
            feeders = [i for i in range(C) if cells[i].road_id != rid and any(cells[j].road_id == rid for j in succs[i])]
            if not feeders:
                continue
            s_g = cells[feeders[0]].end_s
            froad = cells[feeders[0]].road_id
            x_idx = [i for i in range(C) if cells[i].road_id == froad
                     and cells[i].start_s < s_g - 1e-6 and cells[i].end_s >= s_g - 1e-6]
            dedicated, splitting = [], []
            for u in feeders:
                to_ramp = [k for k in range(len(src)) if src[k] == u and cells[dst[k]].road_id == rid]
                others = [k for k in range(len(src)) if src[k] == u and cells[dst[k]].road_id != rid]
                if others:
                    splitting.append((u, to_ramp, others))
                else:
                    dedicated.append(u)
            if splitting:
                self.diverges.append({"ramp": rid, "beta": b, "x_idx": np.array(x_idx, int),
                                      "dedicated": np.array(dedicated, int), "splitting": splitting})
        no_succ = np.array([len(succs[i]) == 0 for i in range(C)])
        self.no_succ = no_succ
        # --- eq. (3) neighbours ---
        def cdist(a, b):
            ca, cb = cells[a], cells[b]
            if ca.road_id != cb.road_id:
                return 0.5 * (ca.length + cb.length) / 1000.0
            d = abs(((cb.start_s + cb.end_s) - (ca.start_s + ca.end_s)) * 0.5)
            return (d if d > 1e-9 else max(ca.length, 1e-9)) / 1000.0
        up_mode, dn_mode = np.zeros(C, int), np.zeros(C, int)
        up_single, dn_single = np.zeros(C, int), np.zeros(C, int)
        dx_up, dx_dn = self.L.copy(), self.L.copy()
        pm_e, pr_e, sm_e = [], [], []       # (pred, cell) multi-pred; on-ramp preds of a merge; (succ, cell) multi-succ
        for i in range(C):
            ps, ss = preds[i], succs[i]
            if len(ps) > 1:
                up_mode[i] = 2
                for p_ in ps:
                    pm_e.append((p_, i))
                    if cells[p_].road_id != cells[i].road_id:
                        pr_e.append((p_, i))
            elif len(ps) == 1:
                up_mode[i] = 1
                up_single[i] = ps[0]
                dx_up[i] = cdist(ps[0], i)
            if len(ss) > 1:
                dn_mode[i] = 2
                for s_ in ss:
                    sm_e.append((s_, i))
            elif len(ss) == 1:
                dn_mode[i] = 1
                dn_single[i] = ss[0]
                dx_dn[i] = cdist(i, ss[0])
        self.up_mode, self.dn_mode, self.up_single, self.dn_single = up_mode, dn_mode, up_single, dn_single
        self.dx_up, self.dx_dn = dx_up, dx_dn
        arr = lambda e: (np.array([a for a, _ in e], dtype=int), np.array([b for _, b in e], dtype=int))  # noqa: E731
        self.pm, self.pr, self.sm = arr(pm_e), arr(pr_e), arr(sm_e)
        self.has_ramp_pred = np.zeros(C, bool)
        self.has_ramp_pred[self.pr[1]] = True
        # --- lateral pairs (as METANETModel.lateral_delta_density) ---
        by_lane: Dict[Tuple[str, int], List[int]] = {}
        for i, c in enumerate(cells):
            by_lane.setdefault((c.road_id, c.lane), []).append(i)
        lanes_per_road: Dict[str, List[int]] = {}
        for rid, lane in by_lane:
            lanes_per_road.setdefault(rid, []).append(lane)
        # stations: mainline step index -> rate parameter index
        steps = sorted({int(c.cell_id.rsplit("_step_", 1)[1]) for c in cells if c.road_id == road})
        self.stations = steps
        st_idx = {s: k for k, s in enumerate(steps)}
        pa, pb, pov, prate_a, prate_b, pmand_a, pmand_b, lam_default = [], [], [], [], [], [], [], []

        class _Obj:
            pass
        wrap = []
        for i, c in enumerate(cells):
            o = _Obj()
            o.start_s, o.end_s, o.i = c.start_s, c.end_s, i
            wrap.append(o)
        mand = []                      # (e, o, d_km, kind 0 drop / 1 exit, beta, overlap_km, station cells)
        for rid, lanes in lanes_per_road.items():
            lanes = sorted(lanes)
            for la, lb in zip(lanes[:-1], lanes[1:]):
                A = sorted((wrap[i] for i in by_lane[(rid, la)]), key=lambda o: o.start_s)
                Bc = sorted((wrap[i] for i in by_lane[(rid, lb)]), key=lambda o: o.start_s)
                for oa, ob, lo, hi in _overlapping_pairs(A, Bc):
                    a, b = oa.i, ob.i
                    pa.append(a)
                    pb.append(b)
                    pov.append((hi - lo) / 1000.0)
                    for target, lst in ((a, prate_a), (b, prate_b)):
                        c = cells[target]
                        lst.append(st_idx[int(c.cell_id.rsplit("_step_", 1)[1])] if c.road_id == road else -1)
                    lam_default.append(0.5 * sum(cells[x].lane_change_model.lambda_lc
                                                 if isinstance(cells[x].lane_change_model, SpeedIncentiveLaneChange)
                                                 else 0.0 for x in (a, b)))
                    pmand_a.append(isinstance(cells[a].lane_change_model, MandatoryLaneChange))
                    pmand_b.append(isinstance(cells[b].lane_change_model, MandatoryLaneChange))
                    mid = 0.5 * (lo + hi)
                    for e, o in ((a, b), (b, a)):
                        lcm = cells[e].lane_change_model
                        if not isinstance(lcm, MandatoryLaneChange):
                            continue
                        if lcm.lane_end == "exit":
                            if lcm.exit_probability is None:
                                continue
                            kind, beta = 1, float(lcm.exit_probability)
                        else:
                            kind, beta = 0, 0.0
                        d = max(lcm.lane_end_s - mid, lcm.min_distance_m) / 1000.0
                        xs = [j for j, cc in enumerate(cells) if cc.road_id == cells[e].road_id
                              and cc.start_s <= mid < cc.end_s]
                        mand.append((e, o, d, kind, beta, (hi - lo) / 1000.0, xs))
        self.pa, self.pb, self.pov = np.array(pa, int), np.array(pb, int), np.array(pov)
        self.prate_a, self.prate_b = np.array(prate_a, int), np.array(prate_b, int)
        self.lam_default = np.array(lam_default)
        self.pmand_a, self.pmand_b = np.array(pmand_a, bool), np.array(pmand_b, bool)
        self.m_e = np.array([m[0] for m in mand], int)
        self.m_o = np.array([m[1] for m in mand], int)
        self.m_d = np.array([m[2] for m in mand])
        self.m_kind = np.array([m[3] for m in mand], int)
        self.m_beta = np.array([m[4] for m in mand])
        self.m_ov = np.array([m[5] for m in mand])
        X = np.zeros((len(mand), C))
        for k, m in enumerate(mand):
            X[k, m[6]] = 1.0
        self.m_xsec = X                          # [M, C] cross-section indicator for the exit target
        self.origin_queue = False
        self.d_s = d_s
        # --- cross-sections of the scored cells (interior mainline), upstream -> downstream ---
        station_of = np.array([int(c.cell_id.rsplit("_step_", 1)[1]) for c in cells])
        self.station_of = station_of
        xs = sorted(set(station_of[self.loss_idx]))
        self.xsec_stations = xs
        XM = np.zeros((len(xs), C))
        for k, s in enumerate(xs):
            XM[k, self.loss_idx[station_of[self.loss_idx] == s]] = 1.0
        self.xsec_M = XM                         # [X, C] lanes of each scored cross-section
        self.xsec_m = float(np.mean(self.L[self.loss_idx])) * 1000.0     # station spacing, m (100)
        # --- smoothness pairs: consecutive scored cells of the same lane (one station apart) ---
        sm_a, sm_b = [], []
        scored = set(self.loss_idx.tolist())
        for i in self.loss_idx:
            for j in succs[int(i)]:
                if (j in scored and cells[j].lane == cells[i].lane and cells[j].road_id == road
                        and station_of[j] == station_of[i] + 1):
                    sm_a.append(int(i))
                    sm_b.append(int(j))
        self.sm_a, self.sm_b = np.array(sm_a, int), np.array(sm_b, int)
        # three consecutive scored cells of a lane (for the grid-scale roughness penalty)
        nxt = dict(zip(sm_a, sm_b))
        tri = [(i, j, nxt[j]) for i, j in zip(sm_a, sm_b) if j in nxt]
        self.tri = np.array(tri, int).reshape(-1, 3)
        self.rough_cells = np.unique(self.tri[:, 1])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class LaneDay:
    """Observations of one day on the topology's cells (paper units), K steps from t0."""

    # def __init__(self, config: dict, topo: LaneTopology, offset_s: float, hours: float):
    def __init__(self, config: dict, topo: LaneTopology, offset_s: float, hours: float, ramp_demand: str = "ids"):
        """ramp_demand: how the on-ramp demand ramp_q / ramp_v is measured (see --ramp-demand):
        "ids" = msf.ramp_counts (distinct ids leaving the ramp; the original), "screenline" =
        msf.ramp_counts_screenline, "mainline" = msf.ramp_counts_mainline (flow from the mainline ASM
        balance across the junction, speed as "ids")."""
        import pandas as pd

        ds = os.path.join(HERE, config["storage_locations"]["simulation_dataset"])
        self.d_s = d_s = topo.d_s
        self.t0 = float(config["time_origin"]) + float(offset_s)
        self.K = K = int(round(hours * 3600.0 / d_s))
        if self.t0 + K * d_s > float(config["time_origin"]) + float(config["time_length"]) + 1e-6:
            raise SystemExit("the window runs past the end of the data")
        roads = sorted({c.road_id for c in topo.cells})
        df = pd.read_parquet(os.path.join(ds, "macro.parquet"),
                             filters=[("road_id", "in", roads), ("time", ">=", self.t0 - 1e-6),
                                      ("time", "<", self.t0 + (K + 1) * d_s - 1e-6)])
        rho = df.pivot_table(index="time", columns="cell_id", values="density").reindex(columns=topo.ids)
        vel = df.pivot_table(index="time", columns="cell_id", values="velocity").reindex(columns=topo.ids)
        self.rho = np.nan_to_num(rho.to_numpy()[: K + 1] * 1000.0)        # veh/km (per lane cell)
        self.v = np.nan_to_num(vel.to_numpy()[: K + 1] * 3.6, nan=100.0)  # km/h
        # counts = msf.ramp_counts(os.path.join(ds, "micro.parquet"), {r: {"kind": "on"} for r in topo.onramps},
        #                          self.t0, K + 1, d_s)
        self.ramp_demand = ramp_demand
        on = {r: {"kind": "on"} for r in topo.onramps}
        if ramp_demand == "ids":
            counts = msf.ramp_counts(os.path.join(ds, "micro.parquet"), on, self.t0, K + 1, d_s)
        elif ramp_demand == "screenline":
            counts = msf.ramp_counts_screenline(os.path.join(ds, "micro.parquet"), on, self.t0, K + 1, d_s)
        elif ramp_demand == "mainline":
            counts = msf.ramp_counts_mainline(ds, on, self.t0, K + 1, d_s)
        else:
            raise ValueError(f"ramp_demand {ramp_demand!r}: expected ids, screenline or mainline")
        R = len(topo.onramps)
        self.ramp_q = np.zeros((K + 1, R))
        self.ramp_v = np.zeros((K + 1, R))
        for j, r in enumerate(topo.onramps):
            flow, v = counts[r]
            L = topo.cells[topo.on_idx[j]].length
            self.ramp_q[:, j] = flow * 3600.0
            self.ramp_v[:, j] = np.minimum(v, 0.95 * L / d_s) * 3.6

    def window(self, s: int, W: int) -> dict:
        return {"rho": self.rho[s:s + W + 1], "v": self.v[s:s + W + 1],
                "ramp_q": self.ramp_q[s:s + W + 1], "ramp_v": self.ramp_v[s:s + W + 1]}


def batch(windows: List[dict]) -> dict:
    st = lambda k: torch.tensor(np.stack([w[k] for w in windows]), dtype=DT)  # noqa: E731
    return {k: st(k) for k in ("rho", "v", "ramp_q", "ramp_v")}


# --------------------------------------------------------------------------- #
# Simulator (paper units: veh/km per lane, km/h, km, h)
# --------------------------------------------------------------------------- #
def diverge_demands(topo: LaneTopology, q: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """Per-edge demand [B, E] at off-ramp diverges with an exit probability, as
    Simulation._diverge_edge_demands (see LaneTopology.diverges); other edges keep D."""
    D = D.clone()
    for g in topo.diverges:
        X = q[:, torch.tensor(g["x_idx"], dtype=torch.long)].sum(1)
        ded = (q[:, torch.tensor(g["dedicated"], dtype=torch.long)].sum(1) if len(g["dedicated"])
               else torch.zeros_like(X))
        remaining = torch.clamp(g["beta"] * X - ded, min=0.0)
        us = [u for u, _, _ in g["splitting"]]
        d_u = q[:, torch.tensor(us, dtype=torch.long)]                         # [B, n]
        split_total = d_u.sum(1, keepdim=True)
        # 1e-12 veh/s in Simulation._diverge_edge_demands = 3.6e-9 veh/h here
        safe = torch.where(split_total > 3.6e-9, split_total, torch.ones_like(split_total))
        alloc = torch.where(split_total > 3.6e-9, torch.minimum(d_u, remaining[:, None] * d_u / safe),
                            torch.zeros_like(d_u))
        for n, (u, to_ramp, others) in enumerate(g["splitting"]):
            for k in to_ramp:
                D[:, k] = alloc[:, n] / len(to_ramp)
            for k in others:
                D[:, k] = (d_u[:, n] - alloc[:, n]) / len(others)
    return D


def simulate(topo: LaneTopology, wb: dict, p: torch.Tensor, md: torch.Tensor, rate: torch.Tensor,
             bptt_steps: Optional[int] = None, return_queue: bool = False, return_shortfall: bool = False):
    """rho, v [B, T+1, C] (per-lane veh/km, km/h). ``p`` [C, 7] paper units, ``md``
    the merge delta, ``rate`` [stations] lane-change rates (1/s)."""
    t = topo
    d_s = t.d_s
    dh = d_s / 3600.0
    T = wb["rho"].shape[1] - 1
    B = wb["rho"].shape[0]
    L = torch.tensor(t.L)
    tau, eta, kap, vf, rc, alpha, rmax = (p[:, j] for j in range(7))
    cap = rc * vf * torch.exp(-1.0 / alpha)
    gap_c = torch.clamp(rmax - rc, min=1e-6)
    e_src, e_dst, e_sh = torch.tensor(t.e_src), torch.tensor(t.e_dst), torch.tensor(t.e_share)
    bnd = torch.tensor(t.boundary, dtype=torch.long)
    srcs = torch.tensor(t.sources, dtype=torch.long)
    succ_of_src = torch.tensor([t.e_dst[t.e_src == s][0] for s in t.sources], dtype=torch.long)
    on = torch.tensor(t.on_idx, dtype=torch.long)
    no_succ = torch.tensor(t.no_succ)
    single_up, multi_up = torch.tensor(t.up_mode == 1), torch.tensor(t.up_mode == 2)
    single_dn, multi_dn = torch.tensor(t.dn_mode == 1), torch.tensor(t.dn_mode == 2)
    up_single, dn_single = torch.tensor(t.up_single), torch.tensor(t.dn_single)
    dx_up, dx_dn = torch.tensor(t.dx_up), torch.tensor(t.dx_dn)
    pm_s, pm_d = torch.tensor(t.pm[0], dtype=torch.long), torch.tensor(t.pm[1], dtype=torch.long)
    pr_s, pr_d = torch.tensor(t.pr[0], dtype=torch.long), torch.tensor(t.pr[1], dtype=torch.long)
    sm_s, sm_d = torch.tensor(t.sm[0], dtype=torch.long), torch.tensor(t.sm[1], dtype=torch.long)
    has_rp = torch.tensor(t.has_ramp_pred)
    on_first = torch.zeros(t.C, dtype=torch.bool)
    on_first[on] = True
    # lateral
    pa, pb, pov = torch.tensor(t.pa, dtype=torch.long), torch.tensor(t.pb, dtype=torch.long), torch.tensor(t.pov)
    ra = torch.where(torch.tensor(t.prate_a) >= 0, rate[torch.clamp(torch.tensor(t.prate_a), min=0)],
                     torch.tensor(t.lam_default))
    rb = torch.where(torch.tensor(t.prate_b) >= 0, rate[torch.clamp(torch.tensor(t.prate_b), min=0)],
                     torch.tensor(t.lam_default))
    prate = 0.5 * (ra + rb)
    ma, mb = torch.tensor(t.pmand_a), torch.tensor(t.pmand_b)
    me, mo = torch.tensor(t.m_e, dtype=torch.long), torch.tensor(t.m_o, dtype=torch.long)
    md_d, mkind, mbeta, mov = torch.tensor(t.m_d), torch.tensor(t.m_kind), torch.tensor(t.m_beta), torch.tensor(t.m_ov)
    mx = torch.tensor(t.m_xsec)

    def scat(n_idx, vals):
        return torch.zeros(B, t.C, dtype=DT).index_add(1, n_idx, vals)

    rho, v = wb["rho"][:, 0].clone(), wb["v"][:, 0].clone()
    w_up = torch.zeros(B, len(t.sources))
    w_on = torch.zeros(B, len(t.onramps))
    rhos, vs, ws = [rho], [v], [torch.cat([w_up, w_on], 1)]
    sfs = []
    for k in range(T):
        if bptt_steps and k > 0 and k % bptt_steps == 0:
            rho, v, w_up, w_on = rho.detach(), v.detach(), w_up.detach(), w_on.detach()
        # pre-step pin: boundary cells at the data (time k)
        rho = rho.index_copy(1, bnd, wb["rho"][:, k, bnd])
        v = v.index_copy(1, bnd, wb["v"][:, k, bnd])
        S = cap * torch.clamp((rmax - rho) / gap_c, 0.0, 1.0)                     # receiving flow, veh/h
        if return_shortfall:
            # entry shortfall (veh/h): this step's NEW demand the first cell's supply cannot take,
            # max(0, demand - supply) -- what makes the origin queue grow. No queue in it: with
            # the (detached) queue added as queue/dt, 500 waiting vehicles read as 900,000 veh/h
            # and the term became a queue-length penalty no single step's supply could answer
            # (first version, never run). The gradient reaches only this step's supply.
            d_up_ = rho[:, srcs] * torch.clamp(v[:, srcs], min=0.1)
            # off_up = d_up_ + (w_up.detach() / dh if t.origin_queue else 0.0)
            # off_on = wb["ramp_q"][:, k] + (w_on.detach() / dh if t.origin_queue else 0.0)
            off_up = d_up_
            off_on = wb["ramp_q"][:, k]
            sfs.append(torch.cat([torch.clamp(off_up - S[:, succ_of_src], min=0.0),
                                  torch.clamp(off_on - S[:, on], min=0.0)], 1))
        if t.origin_queue:
            v0 = torch.clamp(v[:, srcs], min=0.1)
            d_up = rho[:, srcs] * v0
            offer = d_up + w_up / dh
            w_up = w_up + dh * (d_up - torch.minimum(offer, S[:, succ_of_src]))
            rho = rho.index_copy(1, srcs, offer / v0)
        q = rho * v
        D = q[:, e_src] * e_sh
        if t.diverges:
            D = diverge_demands(t, q, D)
        F1 = torch.minimum(D, S[:, e_dst])
        tot = scat(e_dst, F1)
        scale = torch.where(tot > S, S / torch.where(tot > S, tot, torch.ones_like(tot)), torch.ones_like(tot))
        F = F1 * scale[:, e_dst]
        inflow = scat(e_dst, F)
        outflow = scat(e_src, F) + torch.where(no_succ, q, torch.zeros_like(q))
        d_on = wb["ramp_q"][:, k]
        if t.origin_queue:
            offer_on = d_on + w_on / dh
            ent = torch.minimum(offer_on, S[:, on])
            w_on = w_on + dh * (d_on - ent)
        else:
            ent = torch.minimum(d_on, S[:, on])
        ext = scat(on, ent)
        rho_flow = rho + (dh / L) * (inflow + ext - outflow)
        # --- lateral (time-k state), vehicles per pair ---
        rho_a, rho_b, v_a, v_b = rho[:, pa], rho[:, pb], v[:, pa], v[:, pb]
        gap_a = torch.clamp(1.0 - rho_a / rmax[pa], min=0.0)
        gap_b = torch.clamp(1.0 - rho_b / rmax[pb], min=0.0)
        a2b = prate * torch.clamp(v_b - v_a, min=0.0) / vf[pa] * rho_a * gap_b
        b2a = prate * torch.clamp(v_a - v_b, min=0.0) / vf[pb] * rho_b * gap_a
        a2b = torch.where(mb, torch.zeros_like(a2b), a2b)
        b2a = torch.where(ma, torch.zeros_like(b2a), b2a)
        n_ab = torch.minimum(a2b * pov * d_s, rho_a * pov)
        n_ba = torch.minimum(b2a * pov * d_s, rho_b * pov)
        lat = scat(pb, n_ab) - scat(pa, n_ab) + scat(pa, n_ba) - scat(pb, n_ba)          # vehicles
        arr = scat(pb, n_ab) + scat(pa, n_ba)
        mom = scat(pb, n_ab * v_a) + scat(pa, n_ba * v_b)
        if len(t.m_e):
            rho_e, rho_o, v_e, v_o = rho[:, me], rho[:, mo], v[:, me], v[:, mo]
            q_x = q @ mx.T                                                            # [B, M] cross-section flow
            rho_t = torch.where(mkind == 1, torch.minimum(mbeta * q_x / vf[me], rc[me]), torch.zeros_like(q_x))
            exc = rho_e - rho_t
            g_o = torch.clamp(1.0 - rho_o / rmax[mo], min=0.0)
            g_e = torch.clamp(1.0 - rho_e / rmax[me], min=0.0)
            out_n = torch.minimum(torch.clamp(exc, min=0.0) * v_e / md_d * g_o * mov * dh, rho_e * mov)
            in_n = torch.minimum(torch.clamp(-exc, min=0.0) * v_o / md_d * g_e * mov * dh, rho_o * mov)
            out_n = torch.where(exc > 0, out_n, torch.zeros_like(out_n))
            in_n = torch.where(exc < 0, in_n, torch.zeros_like(in_n))
            lat = lat - scat(me, out_n) + scat(mo, out_n) + scat(me, in_n) - scat(mo, in_n)
            arr = arr + scat(mo, out_n) + scat(me, in_n)
            mom = mom + scat(mo, out_n * v_e) + scat(me, in_n * v_o)
        mass_new = rho_flow * L + lat
        # --- eq. (3) at time k ---
        V = vf * torch.exp(-(1.0 / alpha) * (torch.clamp(rho, min=1e-12) / rc) ** alpha)
        num = scat(pm_d, (q * v)[:, pm_s])
        den = scat(pm_d, q[:, pm_s])
        v_multi = (num + net.FLOW_EPS * v) / (den + net.FLOW_EPS)
        v_up = torch.where(multi_up, v_multi, torch.where(single_up, v[:, up_single], v))
        v_up = v_up.index_copy(1, on, wb["ramp_v"][:, k])
        dn_multi = scat(sm_d, (rho * rho)[:, sm_s]) / (scat(sm_d, rho[:, sm_s]) + net.DENSITY_EPS)
        rho_dn = torch.where(multi_dn, dn_multi, torch.where(single_dn, rho[:, dn_single], rho))
        ramp_in = scat(pr_d, q[:, pr_s])
        merge = torch.where(has_rp, md * dh * ramp_in * v / (L * (rho + kap)), torch.zeros_like(v))
        v_new = (v + (d_s / tau) * (V - v) + (dh * v / dx_up) * (v_up - v)
                 - (eta * d_s / (tau * dx_dn)) * (rho_dn - rho) / (rho + kap) - merge)
        stay = torch.clamp(mass_new - arr, min=0.0)
        tot_m = stay + arr
        v_new = torch.where(arr > 0, (stay * v_new + mom) / torch.where(tot_m > 1e-12, tot_m, torch.ones_like(tot_m)), v_new)
        rho = torch.clamp(mass_new / L, min=0.0)
        v = torch.clamp(v_new, min=0.0)
        # post-step pin (what simulation.py records)
        rho = rho.index_copy(1, bnd, wb["rho"][:, k + 1, bnd])
        v = v.index_copy(1, bnd, wb["v"][:, k + 1, bnd])
        rhos.append(rho)
        vs.append(v)
        if return_queue:
            ws.append(torch.cat([w_up, w_on], 1))
    if return_shortfall:                     # [B, T, sources + on-ramps], veh/h, steps 0..T-1
        return torch.stack(rhos, 1), torch.stack(vs, 1), torch.stack(sfs, 1)
    if return_queue:
        return torch.stack(rhos, 1), torch.stack(vs, 1), torch.stack(ws, 1)
    return torch.stack(rhos, 1), torch.stack(vs, 1)


# --loss: "original" = eq. 5 (squared errors), "wasserstein" = normalized 1-D Wasserstein distances per
# scored cell over each window's steps, same weights and scales (metanet_lanes_jax.LOSS documents both)
LOSS_KIND = "original"


def wasserstein_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """W1 between the empirical distributions of a and b over dim 1 (steps), per window and cell."""
    return (torch.sort(a, dim=1).values - torch.sort(b, dim=1).values).abs().mean(1)


# def eq5(topo: LaneTopology, wb: dict, rho: torch.Tensor, v: torch.Tensor, scale) -> torch.Tensor:
def eq5(topo: LaneTopology, wb: dict, rho: torch.Tensor, v: torch.Tensor, scale, kind: str = None) -> torch.Tensor:
    """The data term: eq. 5 or its Wasserstein form (kind None = --loss)."""
    kind = LOSS_KIND if kind is None else kind
    vmax, rmax, qmax = scale
    li = torch.tensor(topo.loss_idx, dtype=torch.long)
    r, vv = rho[:, 1:, li], v[:, 1:, li]
    ro, vo = wb["rho"][:, 1:, li], wb["v"][:, 1:, li]
    W = net.WEIGHTS
    if kind == "wasserstein":
        return (W["v"] * wasserstein_1d(vv, vo) / vmax + W["rho"] * wasserstein_1d(r, ro) / rmax
                + W["q"] * wasserstein_1d(r * vv, ro * vo) / qmax).mean()
    return (W["v"] * ((vv - vo) / vmax) ** 2 + W["rho"] * ((r - ro) / rmax) ** 2
            + W["q"] * ((r * vv - ro * vo) / qmax) ** 2).mean()


# --------------------------------------------------------------------------- #
# Optional terms: cross-section waves, per-lane smoothness
# --------------------------------------------------------------------------- #
# The wave terms are the lane-merged calibrator's (fw.wave_loss, fw.wave_speed_loss,
# fw.speed_dist_loss -- spectrum + amplitude, 600 m lagged-correlation curves, sorted
# congested speeds), applied to the CROSS-SECTION speed of each scored station: the
# flow-weighted speed over its lanes, sum(rho v) / sum(rho). Per lane they would be
# much noisier, and what the bubble coupling needs is realistic waves across the road.
XSEC_EPS = 0.1          # veh/km: an empty cross-section takes its lanes' mean speed


def xsec_speed(topo: LaneTopology, rho, v):
    """Cross-section speed [B, T, X] (km/h) of per-lane rho, v [B, T, C] (torch or numpy)."""
    M = topo.xsec_M
    if isinstance(rho, torch.Tensor):
        M = torch.tensor(M)
    n = M.sum(1)
    return ((rho * v) @ M.T + XSEC_EPS * (v @ M.T) / n) / (rho @ M.T + XSEC_EPS)


# Low-pass before the wave terms (fix A, 2026-11-29): the amplitude part of the wave term
# (std of everything faster than the 10-minute trend) and the speed-distribution term are
# blind to timescale, so with the simulated waves at half the data's amplitude the
# optimiser paid for both with grid-scale oscillation (neighbouring 100 m cells
# alternating every few steps: the vertical streaks in the viewer). A centred moving
# average over lowpass_s, applied identically to the simulation and the data, removes
# that reward; for the spectrum and the wave-speed curves the common filter cancels
# (same attenuation on both sides).
def lowpass(x, k: int):
    """Centred moving average over k steps along axis 1 ([B, T, X]; edges replicated); k <= 1: x."""
    if k <= 1:
        return x
    import sim_calibration_metanet_network_full_forward as fw
    return fw._detrend(x, k)[1]


def lowpass_steps(lowpass_s: float, d_s: float) -> int:
    return int(round(lowpass_s / d_s)) if lowpass_s > 0 else 0


# Free-flow counterpart of the wave terms (2026-11-29): the wave / wave-speed /
# speed-distribution terms only look where the DATA is congested (weighted by its
# congested share / masked to its congested steps), so waves that keep running after
# the real jam has cleared cost them nothing -- the held-out runs with wave terms had
# about twice the error in whichever hour the data cleared. This term looks at the
# data's free-flowing steps (10-minute trend speed >= fw.CONGESTED_KMH) of each window
# and cross-section and compares, phase-insensitively as the others:
#   * the sorted speeds at those steps (fw.speed_dist_loss's form, / SPEED_DIST_SCALE):
#     a lingering jam puts simulated low speeds where the data has none;
#   * the RMS of the speed minus its 10-minute trend at those steps, as a
#     sqrt(ms + 1 (km/h)^2) (finite gradient at 0) difference / WAVE_AMP_SCALE:
#     waves at a high mean speed;
# weighted by the free-flow share / numel (as the others by the congested share).
def free_flow_features(vx: torch.Tensor, d_s: float):
    """(sorted data speeds at free-flow steps, rest parked [B, T, X], free mask [B, T, X],
    free share [B, X], data mean squared detrended speed at free steps [B, X]) of the data's
    cross-section speeds vx [B, T, X]; None if the window is too short."""
    import sim_calibration_metanet_network_full_forward as fw
    T = vx.shape[1]
    k = int(min(fw.WAVE_TREND_S / d_s, T // 2))
    if k < 3:
        return None
    d, trend = fw._detrend(vx, k)
    f = (trend >= fw.CONGESTED_KMH).to(vx.dtype)
    srt = torch.sort(torch.where(f > 0, vx, torch.full_like(vx, fw._DIST_FILL)), dim=1).values
    ms = (f * d ** 2).sum(1) / torch.clamp(f.sum(1), min=1.0)
    return srt, f, f.mean(1), ms


def free_flow_trend_steps(T: int, d_s: float) -> int:
    import sim_calibration_metanet_network_full_forward as fw
    return int(min(fw.WAVE_TREND_S / d_s, T // 2))


def free_flow_loss(sim_v: torch.Tensor, emp_feat, d_s: float) -> torch.Tensor:
    import sim_calibration_metanet_network_full_forward as fw
    if emp_feat is None:
        return torch.zeros((), dtype=sim_v.dtype)
    e_srt, f, share, e_ms = emp_feat
    d, _ = fw._detrend(sim_v, free_flow_trend_steps(sim_v.shape[1], d_s))
    s_srt = torch.sort(torch.where(f > 0, sim_v, torch.full_like(sim_v, fw._DIST_FILL)), dim=1).values
    n = torch.clamp(f.sum(1), min=1.0)
    dist = (((s_srt - e_srt) / fw.SPEED_DIST_SCALE) ** 2).sum(1) / n
    ms = (f * d ** 2).sum(1) / n
    amp = ((torch.sqrt(ms + 1.0) - torch.sqrt(e_ms + 1.0)) / fw.WAVE_AMP_SCALE) ** 2
    return (share / share.numel() * (dist + amp)).sum()


def wave_terms_data(topo: LaneTopology, wb: dict, d_s: float, use: dict, lowpass_s: float = 0.0,
                    rough: bool = False) -> dict:
    """The data side of the wave terms (and of the roughness penalty) on a window batch
    (steps 1..T), None per unused term."""
    import sim_calibration_metanet_network_full_forward as fw
    # vx = xsec_speed(topo, wb["rho"][:, 1:], wb["v"][:, 1:])
    vx = lowpass(xsec_speed(topo, wb["rho"][:, 1:], wb["v"][:, 1:]), lowpass_steps(lowpass_s, d_s))
    gap = fw.wave_pair_gap(topo.xsec_m)
    return {"wave": fw.wave_features(vx, d_s) if use["wave"] else None,
            "speed": fw.wave_speed_features(vx, d_s, gap=gap) if use["speed"] else None,
            "dist": fw.speed_dist_features(vx, d_s) if use["dist"] else None, "gap": gap,
            "free": free_flow_features(vx, d_s) if use.get("free") else None,
            "lowpass_k": lowpass_steps(lowpass_s, d_s),
            "rough": roughness_ms(topo, wb["v"][:, 1:]) if rough else None}


# Grid-scale roughness penalty (fix B): mean squared second differences of the per-lane
# speeds along each lane (three consecutive scored cells) and in time (scored cells),
# per window, against the same quantities of the data in that window. Only roughness
# ABOVE the data's is charged -- real wave fronts, which the data has too, are free:
#   per window  relu(log rms_sim/rms_data)^2  (space)  +  the same in time,
# averaged over windows.
def roughness_ms(topo: LaneTopology, v):
    """(space, time) mean squared second differences [B] of speeds v [B, T, C] (km/h)."""
    I, J, K = (topo.tri[:, c] for c in range(3))
    s2 = v[:, :, J] - 0.5 * (v[:, :, I] + v[:, :, K])
    rc = topo.rough_cells
    t2 = v[:, 1:-1, rc] - 0.5 * (v[:, :-2, rc] + v[:, 2:, rc])
    return (s2 ** 2).mean((1, 2)), (t2 ** 2).mean((1, 2))


def roughness_penalty(topo: LaneTopology, v: torch.Tensor, emp_rough) -> torch.Tensor:
    ms, mt = roughness_ms(topo, v)
    ds, dt = emp_rough
    es = torch.clamp(0.5 * torch.log((ms + 1e-12) / (ds + 1e-12)), min=0.0)
    et = torch.clamp(0.5 * torch.log((mt + 1e-12) / (dt + 1e-12)), min=0.0)
    return (es ** 2 + et ** 2).mean()


# Smoothness along each lane: neighbouring scored cells of the same lane (one station
# apart), every parameter as a fraction of its bounds, through the lane-merged
# calibrator's Charbonnier (fw.SMOOTH_EPS), as variation per fw.SMOOTH_REF_M (200 m) of
# road. Nothing across lanes. The lane-change rate counts as one more parameter of a
# station: neighbouring stations' rates, weighted 1 against the cells' 7 parameters.
def smoothness_penalty(topo: LaneTopology, lp: "LaneParams", p: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    import sim_calibration_metanet_network_full_forward as fw
    a, b = torch.tensor(topo.sm_a, dtype=torch.long), torch.tensor(topo.sm_b, dtype=torch.long)
    frac = (p - lp.lo) / (lp.hi - lp.lo)
    d = frac[b] - frac[a]
    cell = (torch.sqrt(d ** 2 + fw.SMOOTH_EPS ** 2) - fw.SMOOTH_EPS).mean()
    fr = (rate - RATE_BOUNDS[0]) / (RATE_BOUNDS[1] - RATE_BOUNDS[0])
    dr = fr[1:] - fr[:-1]
    rt = (torch.sqrt(dr ** 2 + fw.SMOOTH_EPS ** 2) - fw.SMOOTH_EPS).mean()
    return (7.0 * cell + rt) / 8.0 * (fw.SMOOTH_REF_M / topo.xsec_m)


# Entry shortfall (2026-11-30): 10-17% of the upstream demand never entered (entrance
# capacity at or below the median demand, rho_max at its bound); eq. 5 only feels that
# as slightly light lanes. Penalty: mean over steps and entrances (upstream lanes, then
# on-ramps) of (shortfall / ENTRY_SCALE_VEH_H)^2, shortfall from simulate(return_shortfall).
ENTRY_SCALE_VEH_H = 500.0      # as the lane-merged calibrator's entry penalty


def entry_penalty(sf: torch.Tensor) -> torch.Tensor:
    return ((sf / ENTRY_SCALE_VEH_H) ** 2).mean()


def total_loss(topo, lp, wb, rho, v, p, rate, scale, weights: dict, emp: dict, d_s: float, sf=None):
    """(total, parts) with parts = [eq5, wave, wave speed, speed dist, smooth, rough, free], unweighted."""
    import sim_calibration_metanet_network_full_forward as fw
    base = eq5(topo, wb, rho, v, scale)
    z = torch.zeros((), dtype=DT)
    # vx = xsec_speed(topo, rho[:, 1:], v[:, 1:]) if any(...) else None
    vx = (lowpass(xsec_speed(topo, rho[:, 1:], v[:, 1:]), emp.get("lowpass_k", 0))
          if any(emp.get(k) is not None for k in ("wave", "speed", "dist", "free")) else None)
    wv = fw.wave_loss(vx, emp["wave"], d_s) if emp["wave"] is not None else z
    ws = fw.wave_speed_loss(vx, emp["speed"], d_s, emp["gap"]) if emp["speed"] is not None else z
    wd = fw.speed_dist_loss(vx, emp["dist"]) if emp["dist"] is not None else z
    sm = smoothness_penalty(topo, lp, p, rate) if weights["smooth"] > 0 else z
    rg = roughness_penalty(topo, v[:, 1:], emp["rough"]) if emp.get("rough") is not None else z
    ff = free_flow_loss(vx, emp["free"], d_s) if emp.get("free") is not None else z
    en = entry_penalty(sf) if sf is not None else z
    tot = (base + weights["wave"] * wv + weights["speed"] * ws + weights["dist"] * wd + weights["smooth"] * sm
           + weights.get("rough", 0.0) * rg + weights.get("free", 0.0) * ff + weights.get("entry", 0.0) * en)
    # return tot, [base, wv, ws, wd, sm, rg]
    # return tot, [base, wv, ws, wd, sm, rg, ff]
    return tot, [base, wv, ws, wd, sm, rg, ff, en]


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
class LaneParams:
    """raw tensors <-> bounded paper-unit parameters: p [C, 7], merge delta, rates [stations]."""

    # def __init__(self, topo: LaneTopology):
    # def __init__(self, topo: LaneTopology, rho_max_min: Optional[float] = None):
    # def __init__(self, topo: LaneTopology, rho_max_min: Optional[float] = None, tau_max: Optional[float] = None):
    # def __init__(self, topo: LaneTopology, rho_max_min: Optional[float] = None, tau_max: Optional[float] = None,
    #              kappa_min: Optional[float] = None):
    def __init__(self, topo: LaneTopology, rho_max_min: Optional[float] = None, tau_max: Optional[float] = None,
                 kappa_min: Optional[float] = None, eta_max: Optional[float] = None,
                 alpha_max: Optional[float] = None):
        """``rho_max_min``: lower bound on rho_max (veh/km/lane) for every cell, replacing
        BOUNDS' 40 (the I-24 data's jam densities are ~60-90 per lane). ``tau_max``: upper
        bound on tau (s) for every cell, replacing BOUNDS' 90 (2026-12-01: a quarter of the
        9-day fit's cells sat at tau = 90 s, which damps every wave). ``kappa_min``: lower
        bound on kappa (veh/km/lane), replacing BOUNDS' 1. ``eta_max`` (km^2/h) / ``alpha_max``:
        upper bounds replacing BOUNDS' 90 / 6. Any of them may also WIDEN the
        bounds (2026-12-18: the shared live fits pin tau at 90, rho_max at 60, kappa near 1).
        To read a result whose values lie outside BOUNDS, pass bounds that cover them
        (sim_evaluation_metanet_lanes_full.evaluate does); with all None a value outside
        BOUNDS is clamped onto the bound."""
        lo, hi = [], []
        for c in topo.cells:
            b = BOUNDS if c.road_id == topo.road else RAMP_BOUNDS
            row_lo = [b[k][0] for k in PARAMS]
            row_hi = [b[k][1] for k in PARAMS]
            if rho_max_min is not None:
                row_lo[PARAMS.index("rho_max_veh_per_km_lane")] = float(rho_max_min)
            if tau_max is not None:
                row_hi[PARAMS.index("tau_s")] = float(tau_max)
            if kappa_min is not None:
                row_lo[PARAMS.index("kappa_veh_per_km_lane")] = float(kappa_min)
            if eta_max is not None:
                row_hi[PARAMS.index("eta_km2_per_h")] = float(eta_max)
            if alpha_max is not None:
                row_hi[PARAMS.index("alpha")] = float(alpha_max)
            row_lo[0], row_hi[0] = max(row_lo[0], topo.d_s), max(row_hi[0], topo.d_s)
            lo.append(row_lo)
            hi.append(row_hi)
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)
        self.n_rate = len(topo.stations)
        # --block-cells: block index per cell (cell_blocks), None = every cell its own parameters
        self.blocks = None

    def bounded(self, raw, md_raw, rate_raw):
        p = self.lo + (self.hi - self.lo) * torch.sigmoid(raw)
        md = MD_BOUNDS[0] + (MD_BOUNDS[1] - MD_BOUNDS[0]) * torch.sigmoid(md_raw)
        rate = RATE_BOUNDS[0] + (RATE_BOUNDS[1] - RATE_BOUNDS[0]) * torch.sigmoid(rate_raw)
        return p, md, rate

    def raw_from(self, vals: torch.Tensor, md: float, rate: torch.Tensor):
        logit = lambda f: torch.log(f / (1 - f))  # noqa: E731
        f = ((vals - self.lo) / (self.hi - self.lo)).clamp(1e-6, 1 - 1e-6)
        fm = torch.tensor(min(max((md - MD_BOUNDS[0]) / (MD_BOUNDS[1] - MD_BOUNDS[0]), 1e-6), 1 - 1e-6))
        fr = ((rate - RATE_BOUNDS[0]) / (RATE_BOUNDS[1] - RATE_BOUNDS[0])).clamp(1e-6, 1 - 1e-6)
        return logit(f), logit(fm), logit(fr)


def cell_blocks(topo: LaneTopology, n: int) -> np.ndarray:
    """Block index per cell for --block-cells n: each mainline lane is cut into blocks of ~n
    consecutive cells that share one parameter set (n = 4 on the 100 m grid gives ~400 m, the
    MIT paper's segment length). With one 100 m cell per parameter set the fits throttled
    single cells (neighbouring capacities alternating 1,500 / 4,500 veh/h, throughput set by the
    weakest) and closed a ramp; a block can only throttle a whole stretch.

    A block never spans a ramp junction (an on-ramp's merge cell starts a block, an off-ramp's
    feeder ends one) or a step where the set of lanes changes (lane adds / drops). Within each
    remaining run a lane's cells are split into max(1, round(len / n)) near-equal blocks
    (np.array_split), so blocks are n +- n/2 cells. Ramp cells and boundary cells (pinned to
    the data) keep their own parameters. Returns block ids 0..B-1, one per cell."""
    C = topo.C
    blk = np.arange(C)
    if n <= 1:
        return blk
    cells, main = topo.cells, topo.is_main
    step = {i: int(cells[i].cell_id.rsplit("_step_", 1)[1]) for i in range(C) if main[i]}
    lanes_at = {}
    for i, s in step.items():
        lanes_at.setdefault(s, set()).add(cells[i].lane)
    cuts = set()                              # a cut at s: steps s-1 and s are never in one block
    ss = sorted(lanes_at)
    for a, b in zip(ss[:-1], ss[1:]):
        if lanes_at[a] != lanes_at[b] or b != a + 1:
            cuts.add(b)
    for i in range(C):
        for o in cells[i].outflow_connections:
            j = topo.idx.get(tuple(o))
            if j is None or main[i] == main[j]:
                continue
            if main[i]:                       # mainline -> ramp: off-ramp feeder ends a block
                cuts.add(step[i] + 1)
            else:                             # ramp -> mainline: the merge cell starts one
                cuts.add(step[j])
    bset = set(topo.boundary)
    by_lane = {}
    for i, s in step.items():
        if i not in bset:
            by_lane.setdefault(cells[i].lane, []).append((s, i))
    nxt = C
    for items in by_lane.values():
        items.sort()
        runs, cur = [], [items[0]]
        for (s0, _), (s1, i1) in zip(items[:-1], items[1:]):
            if s1 != s0 + 1 or s1 in cuts:
                runs.append(cur)
                cur = []
            cur.append((s1, i1))
        runs.append(cur)
        for r in runs:
            for chunk in np.array_split(np.array([i for _, i in r]), max(1, int(round(len(r) / n)))):
                blk[chunk] = nxt
                nxt += 1
    return np.unique(blk, return_inverse=True)[1]


def block_mean(x: torch.Tensor, blocks: np.ndarray) -> torch.Tensor:
    """Per-cell rows [C, k] replaced by their block's mean (blocks from cell_blocks)."""
    idx = torch.as_tensor(blocks, dtype=torch.long)
    B = int(blocks.max()) + 1
    s = torch.zeros((B,) + tuple(x.shape[1:]), dtype=x.dtype).index_add_(0, idx, x)
    cnt = torch.zeros(B, dtype=x.dtype).index_add_(0, idx, torch.ones(len(blocks), dtype=x.dtype))
    return (s / cnt.reshape((B,) + (1,) * (x.dim() - 1)))[idx]


def tie_start(lp: LaneParams, x0, blocks: np.ndarray):
    """Start values with every block's cells equal: the block mean of the physical values
    (cells of a block share their bounds, so they also get one raw value). Gradients are then
    block-averaged every step (fit), and Adam, elementwise, keeps the cells equal exactly."""
    raw, md_raw, rate_raw = x0
    with torch.no_grad():
        p, md, rate = lp.bounded(raw, md_raw, rate_raw)
        raw_t = lp.raw_from(block_mean(p, blocks), float(md), rate)[0]
    return raw_t, md_raw, rate_raw


def initial_from_lane_merged(topo: LaneTopology, lp: LaneParams, result_path: Optional[str], rate0: float,
                             rho_max_init: float = 120.0):
    """Start values: projected by position from a lane-merged result (each lane cell gets
    its segment's parameters; ramps their ramp entry), else bound midpoints; lane-change
    rate ``rate0`` everywhere."""
    if result_path is None:
        vals = 0.5 * (lp.lo + lp.hi)
        md = 0.5 * (MD_BOUNDS[0] + MD_BOUNDS[1])
    else:
        import metanet_params_full
        table = metanet_params_full.table_from_results([result_path])
        rows = []
        for c in topo.cells:
            p = metanet_params_full.params_at(table, c.road_id, 0.5 * (c.start_s + c.end_s),
                                              topo.road if c.road_id != topo.road else None)
            rows.append([p[k] if k in p else rho_max_init for k in PARAMS])
        vals = torch.tensor(rows)
        md = float(table["roads"][topo.road].get("merge_delta", 0.0))
    return lp.raw_from(vals, md, torch.full((lp.n_rate,), float(rate0)))


def initial_from_lane_result(lp: LaneParams, topo: LaneTopology, path: str):
    r = json.load(open(path))
    vals = torch.tensor([[r["cells"][c.cell_id][k] for k in PARAMS] for c in topo.cells])
    rates = torch.tensor([float(r["lane_change_rate"].get(f"{topo.road}/{s}", 0.2)) for s in topo.stations])
    return lp.raw_from(vals, float(r.get("merge_delta", 0.0)), rates)


def to_result(topo: LaneTopology, lp: LaneParams, raw, md_raw, rate_raw) -> dict:
    with torch.no_grad():
        p, md, rate = lp.bounded(raw, md_raw, rate_raw)
    return {"cells": {c.cell_id: {k: float(p[i, j]) for j, k in enumerate(PARAMS)} for i, c in enumerate(topo.cells)},
            "lane_change_rate": {f"{topo.road}/{s}": float(rate[k]) for k, s in enumerate(topo.stations)},
            "merge_delta": float(md)}


# --------------------------------------------------------------------------- #
# Check against simulation.py
# --------------------------------------------------------------------------- #
def check(args) -> None:
    """This simulator against metanet_lanes_full.build_lane_simulation (simulation.py) on
    a free run with the start parameters."""
    # config = json.load(open(os.path.join(net.CONFIG_DIR, f"{args.days[0]}.json")))
    config = json.load(open(day_config_path(args.days[0])))
    d_s = float(config["road_data"][args.roads[0]]["time_step"])
    topo = LaneTopology(config, args.roads[0], d_s)
    topo.origin_queue = args.origin_queue
    lp = LaneParams(topo)
    # day = LaneDay(config, topo, args.offset, args.hours)
    day = LaneDay(config, topo, args.offset, args.hours, args.ramp_demand)
    raw, md_raw, rate_raw = (initial_from_lane_result(lp, topo, args.init_from_lanes) if args.init_from_lanes else
                             initial_from_lane_merged(topo, lp, args.init_from, args.rate_init, args.rho_max_init))
    res = to_result(topo, lp, raw, md_raw, rate_raw)
    wb = batch([day.window(0, day.K)])
    t = time.time()
    with torch.no_grad():
        rho, v, q = simulate(topo, wb, *lp.bounded(raw, md_raw, rate_raw), return_queue=True)
    t_torch = time.time() - t
    params = mlf.per_lane_params_from_result(topo.network, res)
    t = time.time()
    sim, steps = mlf.build_lane_simulation(config, params, roads=[topo.road], offset_s=args.offset, hours=args.hours,
                                           record_rollout=False, origin_queue=args.origin_queue, lateral=True)
    cells = [sim.network.get_cell(*k) for k in topo.keys]
    rs = np.zeros((steps + 1, topo.C))
    vs = np.zeros((steps + 1, topo.C))
    rs[0] = [c.mass / c.length * 1000 for c in cells]
    vs[0] = [float(c.velocity or 0) * 3.6 for c in cells]
    for k in range(1, steps + 1):
        sim.step()
        rs[k] = [c.mass / c.length * 1000 for c in cells]
        vs[k] = [float(c.velocity or 0) * 3.6 for c in cells]
    t_sim = time.time() - t
    dr = np.abs(rho[0].numpy() - rs)
    dv = np.abs(v[0].numpy() - vs)
    print(f"check {args.days[0]} road {topo.road}: {topo.C} cells, {steps} steps; max |d rho| {dr.max():.3g} veh/km "
          f"(mean {dr.mean():.3g}), max |d v| {dv.max():.3g} km/h (mean {dv.mean():.3g}); torch {t_torch:.1f} s, "
          f"simulation.py {t_sim:.1f} s")
    if args.origin_queue:
        print("  queues at the end: simulation.py", {k: round(x, 1) for k, x in sim.origin_queues.items()},
              "| torch", np.round(q[0, -1].numpy(), 1).tolist())


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def windows_of(days: List[LaneDay], minutes: float) -> Tuple[List[dict], int]:
    W = int(round(minutes * 60.0 / days[0].d_s))
    if W <= 0 or days[0].K % W:
        raise SystemExit(f"window {minutes} min does not divide the {days[0].K}-step horizon")
    return [d.window(s, W) for d in days for s in range(0, d.K, W)], W


def fit(topo, lp, days, args, raw0, md0, rate0, label, checkpoint=None):
    """Adam over the window stages (as the lane-merged fit(): gradient-norm clipping,
    spike steps skipped, cosine learning-rate decay, early stopping, best kept)."""
    params = [x.clone().requires_grad_(True) for x in (raw0, md0, rate0)]
    li = topo.loss_idx
    scale = (max(float(d.v[1:, li].max()) for d in days), max(float(d.rho[1:, li].max()) for d in days),
             max(float((d.rho * d.v)[1:, li].max()) for d in days))
    bptt = int(round(args.bptt_minutes * 60.0 / topo.d_s)) if args.bptt_minutes > 0 else None
    history = []
    weights = dict(wave=args.wave_weight, speed=args.wave_speed_weight, dist=args.speed_dist_weight,
                   smooth=args.smooth_weight, rough=args.rough_weight, free=args.wave_free_weight,
                   entry=args.entry_weight)
    use_entry = weights["entry"] > 0
    shoot = int(round(args.shooting_minutes * 60.0 / topo.d_s)) if args.shooting_minutes > 0 else None
    if shoot and args.backend != "jax":
        raise SystemExit("--shooting-minutes needs --backend jax")
    if shoot and any(weights[k] > 0 for k in ("wave", "speed", "dist", "free", "rough")):
        raise SystemExit("--shooting-minutes supports eq. 5 (+ smooth, entry) only: the wave / free-flow / "
                         "roughness terms need whole windows")
    for si, minutes in enumerate(args.window_minutes):
        wins, W = windows_of(days, minutes)
        t_start = time.time()
        # wave terms only in stages whose windows resolve 1-20 minute waves (as the lane-merged fit)
        long_enough = minutes >= args.wave_min_window
        # use = {k: weights[k] > 0 and long_enough for k in ("wave", "speed", "dist")}
        use = {k: weights[k] > 0 and long_enough for k in ("wave", "speed", "dist", "free")}
        # emp = wave_terms_data(topo, batch(wins), topo.d_s, use)
        emp = wave_terms_data(topo, batch(wins), topo.d_s, use, lowpass_s=args.wave_lowpass_s,
                              rough=weights["rough"] > 0)
        # extra = any(use.values()) or weights["smooth"] > 0
        extra = any(use.values()) or weights["smooth"] > 0 or weights["rough"] > 0 or use_entry
        if args.backend == "jax":
            import metanet_lanes_jax as mlj
            mlj.LOSS = LOSS_KIND                      # --loss (read by make_loss)
            wb_np = {k: np.stack([w[k] for w in wins]) for k in ("rho", "v", "ramp_q", "ramp_v")}
            # jval, jvg = mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
            #                           RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt)
            terms = mlj.lane_terms(topo, lp, weights, emp, topo.d_s) if extra else None
            # jval, jvg, jparts = mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
            #                                   RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt, terms=terms,
            #                                   return_parts=True)
            ms_on = bool(shoot) and W % shoot == 0 and W // shoot >= 2
            if shoot and not ms_on:
                print(f"{label} stage {minutes:g} min: shooting segment {args.shooting_minutes:g} min "
                      f"{'does not divide' if W % shoot else 'is the whole'} window -> single shooting", flush=True)
            # mk = mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
            #                    RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt, terms=terms,
            #                    return_parts=True, return_states=ms_on)
            # jval, jvg, jparts = mk[:3]
            # if args.day_parallel > 1 and not ms_on:
            if args.day_parallel > 1:
                # --day-parallel: the window batch split into shards (one per day when it equals the
                # number of days) run at the same time on separate XLA CPU devices, losses / gradients
                # combined exactly (mlj.make_loss_parallel)
                mk = mlj.make_loss_parallel(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                                            RATE_BOUNDS, MD_BOUNDS, args.day_parallel, bptt_steps=bptt, terms=terms)
                if ms_on:
                    # (2026-12-18) multiple shooting is day-parallel too (the true eq. 5 here, the shooting
                    # loss in mlj.make_loss_parallel_shoot below); the free-run states for the shooting
                    # start values come from a single-device make_loss, used once (jit compiles on first call)
                    mk = mk + (mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                                             RATE_BOUNDS, MD_BOUNDS, terms=terms, return_parts=True,
                                             return_states=True)[3],)
            else:
                mk = mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                                   RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt, terms=terms,
                                   return_parts=True, return_states=ms_on)
            jval, jvg, jparts = mk[:3]
            shoot_x = []
            if ms_on:
                # multiple shooting (mlj.make_loss(shoot_steps)): the shooting states join Adam's
                # variables; best / early stop / checkpoints follow the TRUE single-shooting eq. 5
                # ms = mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                #                    RATE_BOUNDS, MD_BOUNDS, terms=terms, shoot_steps=shoot)
                if args.day_parallel > 1:
                    ms = mlj.make_loss_parallel_shoot(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS,
                                                      net.WEIGHTS, RATE_BOUNDS, MD_BOUNDS, args.day_parallel, shoot,
                                                      terms=terms)
                else:
                    ms = mlj.make_loss(topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                                       RATE_BOUNDS, MD_BOUNDS, terms=terms, shoot_steps=shoot)
                N = ms["N"]
                idx = np.arange(1, N) * shoot                      # segment start times
                rr, vv_, wu, wo = (np.asarray(a) for a in mk[3](*(x.detach().numpy() for x in params)))
                if args.shooting_init == "sim":
                    r0, v0 = rr[:, idx - 1], vv_[:, idx - 1]       # states index k = time k+1
                else:
                    r0, v0 = wb_np["rho"][:, idx], wb_np["v"][:, idx]
                qs = mlj.SHOOT_QUEUE_SCALE
                shoot_x = [torch.tensor(np.asarray(a, dtype=np.float64)).requires_grad_(True)
                           for a in (r0 / scale[1], v0 / scale[0], wu[:, idx - 1] / qs, wo[:, idx - 1] / qs)]
                mu0, mu1 = (args.continuity_weight + args.continuity_weight)[:2] if len(args.continuity_weight) == 1 \
                    else args.continuity_weight[:2]
                mu = {"now": float(mu0)}

            def evaluate(grad):
                args_ = tuple(x.detach().numpy() for x in params)
                if not grad:
                    return float(jval(*args_)), None
                if ms_on:
                    val, gs = ms["vg"](*args_, *(x.detach().numpy() for x in shoot_x), mu["now"])
                else:
                    val, gs = jvg(*args_)
                return float(val), [torch.from_numpy(np.array(g, dtype=np.float64)) for g in gs]

            def ms_status():
                return [float(a) for a in ms["parts"](*(x.detach().numpy() for x in params + shoot_x))]

            def parts_of(x):
                return [float(a) for a in jparts(*(t.detach().numpy() for t in x))]
        else:
            wb = batch(wins)
            ms_on, shoot_x = False, []

            def evaluate(grad):
                for x in params:
                    x.grad = None
                with torch.set_grad_enabled(grad):
                    p_, md_, rate_ = lp.bounded(*params)
                    # rho, v = simulate(topo, wb, p_, md_, rate_, bptt_steps=bptt)
                    # loss = eq5(topo, wb, rho, v, scale)
                    out = simulate(topo, wb, p_, md_, rate_, bptt_steps=bptt, return_shortfall=use_entry)
                    rho, v, sf = out if use_entry else (*out, None)
                    loss, _ = total_loss(topo, lp, wb, rho, v, p_, rate_, scale, weights, emp, topo.d_s, sf=sf)
                if not grad:
                    return float(loss), None
                loss.backward()
                return float(loss), [x.grad.clone() for x in params]

            def parts_of(x):
                with torch.no_grad():
                    p_, md_, rate_ = lp.bounded(*x)
                    # rho, v = simulate(topo, wb, p_, md_, rate_)
                    out = simulate(topo, wb, p_, md_, rate_, return_shortfall=use_entry)
                    rho, v, sf = out if use_entry else (*out, None)
                    return [float(a) for a in total_loss(topo, lp, wb, rho, v, p_, rate_, scale, weights, emp,
                                                         topo.d_s, sf=sf)[1]]

        # opt = torch.optim.Adam(params, lr=args.lr)
        groups = [{"params": params, "lr": args.lr}]
        if shoot_x:
            groups.append({"params": shoot_x, "lr": args.shooting_lr if args.shooting_lr else args.lr})
        opt = torch.optim.Adam(groups)
        opt_vars = params + shoot_x
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * args.lr_min_frac)
                 if args.lr_min_frac > 0 else None)
        start, _ = evaluate(False)
        start_parts = parts_of(params) if extra else None
        best = {"loss": start, "x": [x.detach().clone() for x in params], "it": 0}
        norms, skipped, since, stopped = [], 0, 0, None
        recovered_at = []       # steps where divergence recovery rolled back to the best
        ms_start = ms_status() if ms_on else None
        true_loss = start
        for it in range(1, args.iters + 1):
            if ms_on:   # continuity weight: geometric mu0 -> mu1 over the stage
                mu["now"] = mu0 * (mu1 / mu0) ** ((it - 1) / max(args.iters - 1, 1))
            loss, grads = evaluate(True)
            # if not math.isfinite(loss):
            #     grads = [torch.zeros_like(g) for g in grads]
            # elif loss < best["loss"]:
            #     best.update(loss=loss, x=[x.detach().clone() for x in params], it=it)
            #     since = 0
            # else:
            #     since += 1
            if ms_on:
                # the shooting objective is not eq. 5 until the gaps close: judge the parameters by the
                # true (single-shooting, whole-window) eq. 5 every --shooting-eval-every steps
                if not math.isfinite(loss):
                    grads = [torch.zeros_like(g) for g in grads]
                if it == 1 or it % args.shooting_eval_every == 0:
                    true_loss, _ = evaluate(False)
                    if math.isfinite(true_loss) and true_loss < best["loss"]:
                        best.update(loss=true_loss, x=[x.detach().clone() for x in params], it=it)
                        since = 0
                    else:
                        since += args.shooting_eval_every if it > 1 else 1
                    if it == 1 or it % (5 * args.shooting_eval_every) == 0:
                        st = ms_status()
                        print(f"{label}   step {it}: true eq5 {true_loss:.4g} (best {best['loss']:.4g}) | segments "
                              f"eq5 {st[0]:.4g}, continuity {st[1]:.3g} x mu {mu['now']:.3g}, rms gap "
                              f"{st[2]:.2f} veh/km {st[3]:.2f} km/h {st[4]:.2f} veh", flush=True)
            elif not math.isfinite(loss):
                grads = [torch.zeros_like(g) for g in grads]
            elif loss < best["loss"]:
                best.update(loss=loss, x=[x.detach().clone() for x in params], it=it)
                since = 0
            else:
                since += 1
            # divergence recovery (--diverge-factor): a rollout that blows up (loss above factor x the
            # stage's best, or non-finite) rolls the parameters back to the best, resets Adam's moments
            # (polluted by the blow-up) and scales the learning rate (and the cosine schedule) by
            # --diverge-lr-mult; at most --diverge-max times per stage, then the old behaviour
            if (args.diverge_factor and not ms_on and len(recovered_at) < args.diverge_max
                    and (not math.isfinite(loss) or loss > args.diverge_factor * best["loss"])):
                with torch.no_grad():
                    for x, b in zip(params, best["x"]):
                        x.copy_(b)
                opt.state.clear()
                for g in opt.param_groups:
                    g["lr"] *= args.diverge_lr_mult
                if sched is not None:
                    sched.base_lrs = [b * args.diverge_lr_mult for b in sched.base_lrs]
                    sched.eta_min *= args.diverge_lr_mult
                    sched.step()
                recovered_at.append(it)
                since = 0
                print(f"{label}   step {it}: loss {loss:.4g} > {args.diverge_factor:g} x best {best['loss']:.4g} "
                      f"(step {best['it']}) -> back to the best, lr x {args.diverge_lr_mult:g} "
                      f"(now {opt.param_groups[0]['lr']:.3g}), recovery {len(recovered_at)}/{args.diverge_max}",
                      flush=True)
                opt.zero_grad()
                if checkpoint is not None:
                    checkpoint(si, minutes, it, loss, best, params)
                continue
            # for x, g in zip(params, grads):
            for x, g in zip(opt_vars, grads):
                x.grad = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            if lp.blocks is not None:
                # --block-cells: one gradient per block (the mean; Adam is scale-free), so tied cells stay equal
                params[0].grad = block_mean(params[0].grad, lp.blocks)
            # gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip_grad))
            # gn = float(torch.nn.utils.clip_grad_norm_(opt_vars, args.clip_grad))
            # clip the parameters on their own: one joint clip let the (mu-scaled) shooting-state
            # gradients shrink the parameter step to nothing. Spike detection follows the parameters.
            gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip_grad))
            if shoot_x:
                torch.nn.utils.clip_grad_norm_(shoot_x, args.clip_grad)
            recent = norms[-50:]
            norms.append(gn)
            if args.spike_factor and len(recent) >= 20 and gn > args.spike_factor * float(np.median(recent)):
                opt.zero_grad()
                skipped += 1
            else:
                opt.step()
            if sched is not None:
                sched.step()
            if checkpoint is not None:
                # checkpoint(si, minutes, it, loss, best)
                # checkpoint(si, minutes, it, loss, best, params)
                checkpoint(si, minutes, it, true_loss if ms_on else loss, best, params)
            if args.patience and since >= args.patience:
                stopped = it
                break
        with torch.no_grad():
            for x, b in zip(params, best["x"]):
                x.copy_(b)
        end_parts = parts_of(params) if extra else None
        ms_end = ms_status() if ms_on else None     # the last iterate's shooting states with the best parameters
        # names = ["eq5", "wave", "wave speed", "speed dist", "smooth"]
        # on = [True, use["wave"], use["speed"], use["dist"], weights["smooth"] > 0]
        # names = ["eq5", "wave", "wave speed", "speed dist", "smooth", "rough"]
        # on = [True, use["wave"], use["speed"], use["dist"], weights["smooth"] > 0, weights["rough"] > 0]
        names = ["eq5", "wave", "wave speed", "speed dist", "smooth", "rough", "free flow", "entry"]
        on = [True, use["wave"], use["speed"], use["dist"], weights["smooth"] > 0, weights["rough"] > 0,
              use["free"], use_entry]
        history.append({"window_minutes": minutes, "windows": len(wins), "loss_start": start, "loss_end": best["loss"],
                        "best_at": best["it"], "steps": len(norms), "grad_norm_median": float(np.median(norms)),
                        "grad_norm_max": float(np.max(norms)), "spike_steps_skipped": skipped,
                        "stopped_early_at": stopped, "divergence_recoveries_at": recovered_at,
                        "seconds": round(time.time() - t_start, 1),
                        "weights": {k: (weights[k] if (use[k] if k in use else weights[k] > 0) else 0.0)
                                    for k in weights},
                        "parts_start": dict(zip(names, start_parts)) if extra else None,
                        "parts_end": dict(zip(names, end_parts)) if extra else None,
                        "shooting": ({"segment_minutes": args.shooting_minutes, "segments": N, "init": args.shooting_init,
                                      "mu": [mu0, mu1], "eval_every": args.shooting_eval_every,
                                      "start": dict(zip(["segments_eq5", "continuity", "rms_gap_rho_veh_km",
                                                         "rms_gap_v_kmh", "rms_gap_queue_veh"], ms_start)),
                                      "end": dict(zip(["segments_eq5", "continuity", "rms_gap_rho_veh_km",
                                                       "rms_gap_v_kmh", "rms_gap_queue_veh"], ms_end))}
                                     if ms_on else None)})
        # print(f"{label} stage {minutes:g} min ({len(wins)} windows of {W} steps): eq5 {start:.4g} -> {best['loss']:.4g} "
        parts_txt = (" [" + ", ".join(f"{n} {a:.4g} -> {b:.4g}" for n, a, b, o in zip(names, start_parts, end_parts, on)
                                      if o) + "]") if extra else ""
        print(f"{label} stage {minutes:g} min ({len(wins)} windows of {W} steps): "
              f"{'loss' if extra else 'eq5'} {start:.4g} -> {best['loss']:.4g}{parts_txt} "
              f"(best at step {best['it']}), grad norm median {np.median(norms):.3g} max {np.max(norms):.3g}"
              + (f", {skipped} spike steps skipped" if skipped else "")
              + (f", stopped at step {stopped}" if stopped else "")
              + (f", {len(recovered_at)} divergence recoveries (steps {recovered_at})" if recovered_at else "")
              + (f", multiple shooting {N} x {args.shooting_minutes:g} min, rms gap {ms_end[2]:.2f} veh/km "
                 f"{ms_end[3]:.2f} km/h" if ms_on else "")
              + f", {time.time() - t_start:.0f} s", flush=True)
    return [x.detach() for x in params], history


# --------------------------------------------------------------------------- #
# --share-main-lanes: one joint fit of several roads with ONE parameter set for every main-lane cell
# --------------------------------------------------------------------------- #
MAIN_LANES = (-1, -2, -3, -4)


def shared_layout(topos, lps):
    """Free rows <-> each road's [C, 7] raw matrix for --share-main-lanes. Row 0 is the single
    7-value set of every main-lane cell (lanes -1..-4 of the road itself, every station) on every
    road; rows 1.. are one per other cell (lane -5, ramps), road by road, as before. Returns
    (idx per road: [C] row index of each cell, number of rows, row-0 (lo, hi) bounds)."""
    idx, n, ref = [], 1, None
    for topo, lp in zip(topos, lps):
        main = np.array([c.road_id == topo.road and c.lane in MAIN_LANES for c in topo.cells])
        lo, hi = lp.lo.numpy()[main], lp.hi.numpy()[main]
        if not (np.allclose(lo, lo[0]) and np.allclose(hi, hi[0])):
            raise SystemExit(f"--share-main-lanes: road {topo.road}'s main-lane cells have different bounds")
        if ref is not None and not (np.allclose(lo[0], ref[0]) and np.allclose(hi[0], ref[1])):
            raise SystemExit("--share-main-lanes: the roads' main-lane bounds differ")
        ref = (lo[0], hi[0])
        own = np.flatnonzero(~main)
        ix = np.zeros(topo.C, dtype=np.int64)
        ix[own] = np.arange(n, n + len(own))
        idx.append(ix)
        n += len(own)
    return idx, n, ref


def shared_start(topos, lps, x0s, idx, n, ref):
    """Start rows from the per-road start values: row 0 = the mean (in parameter units) over every
    main-lane cell of every road, the others each cell's own raw values."""
    Z = torch.zeros((n, len(PARAMS)), dtype=torch.float64)
    main_vals = []
    for topo, lp, x0, ix in zip(topos, lps, x0s, idx):
        raw = x0[0].to(torch.float64)
        own = ix > 0
        Z[torch.from_numpy(ix[own])] = raw[torch.from_numpy(own)]
        with torch.no_grad():
            p, _, _ = lp.bounded(*x0)
        main_vals.append(p[torch.from_numpy(~own)].to(torch.float64))
    lo, hi = (torch.from_numpy(np.asarray(a, dtype=np.float64)) for a in ref)
    f = ((torch.cat(main_vals).mean(0) - lo) / (hi - lo)).clamp(1e-6, 1 - 1e-6)
    Z[0] = torch.log(f / (1 - f))
    return Z


def fit_shared(topos, lps, days_by_road, args, Z0, idx, md_rate0, label, checkpoint=None):
    """fit() for several roads at once with shared rows (shared_layout): Adam over
    [Z, md_1, rate_1, md_2, rate_2, ...]; each road's raw matrix is Z[idx_road]. The loss is the
    mean over roads of each road's loss (itself the mean over its windows, as fit()); a road's
    raw-matrix gradient is scattered back onto Z (row 0 collects every main-lane cell of every
    road). The roads run at the same time (one thread each; with --day-parallel N each road's shards
    on its own N XLA devices). Same Adam / clipping / spike skipping / cosine / divergence recovery /
    patience / best as fit(); JAX backend, eq. 5 (+ smooth, entry), no multiple shooting."""
    from concurrent.futures import ThreadPoolExecutor
    import metanet_lanes_jax as mlj
    mlj.LOSS = LOSS_KIND                              # --loss (read by make_loss)
    if args.backend != "jax" or args.shooting_minutes > 0:
        raise SystemExit("--share-main-lanes needs --backend jax and no --shooting-minutes")
    R = len(topos)
    params = [Z0.clone().requires_grad_(True)]
    for md0, rate0 in md_rate0:
        params += [md0.clone().to(torch.float64).requires_grad_(True), rate0.clone().to(torch.float64).requires_grad_(True)]
    weights = dict(wave=args.wave_weight, speed=args.wave_speed_weight, dist=args.speed_dist_weight,
                   smooth=args.smooth_weight, rough=args.rough_weight, free=args.wave_free_weight,
                   entry=args.entry_weight)
    scales = [(max(float(d.v[1:, t.loss_idx].max()) for d in ds), max(float(d.rho[1:, t.loss_idx].max()) for d in ds),
               max(float((d.rho * d.v)[1:, t.loss_idx].max()) for d in ds)) for t, ds in zip(topos, days_by_road)]
    pool = ThreadPoolExecutor(max_workers=R)
    history = []

    def road_args(x, k):
        Zn = x[0].detach().numpy()
        return Zn[idx[k]], x[1 + 2 * k].detach().numpy(), x[2 + 2 * k].detach().numpy()

    for si, minutes in enumerate(args.window_minutes):
        t_start = time.time()
        jval, jvg, n_wins = [], [], []
        for k, (topo, lp, days) in enumerate(zip(topos, lps, days_by_road)):
            wins, W = windows_of(days, minutes)
            n_wins.append(len(wins))
            bptt = int(round(args.bptt_minutes * 60.0 / topo.d_s)) if args.bptt_minutes > 0 else None
            use = {k_: weights[k_] > 0 and minutes >= args.wave_min_window for k_ in ("wave", "speed", "dist", "free")}
            emp = wave_terms_data(topo, batch(wins), topo.d_s, use, lowpass_s=args.wave_lowpass_s,
                                  rough=weights["rough"] > 0)
            extra = any(use.values()) or weights["smooth"] > 0 or weights["rough"] > 0 or weights["entry"] > 0
            terms = mlj.lane_terms(topo, lp, weights, emp, topo.d_s) if extra else None
            wb_np = {k_: np.stack([w[k_] for w in wins]) for k_ in ("rho", "v", "ramp_q", "ramp_v")}
            if args.day_parallel > 1:
                mk = mlj.make_loss_parallel(topo, lp, wb_np, scales[k], net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                                            RATE_BOUNDS, MD_BOUNDS, args.day_parallel, bptt_steps=bptt, terms=terms,
                                            device_offset=k * args.day_parallel)
            else:
                mk = mlj.make_loss(topo, lp, wb_np, scales[k], net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS,
                                   RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt, terms=terms, return_parts=True)
            jval.append(mk[0])
            jvg.append(mk[1])

        def evaluate(grad, x=params):
            outs = list(pool.map(lambda k: jvg[k](*road_args(x, k)) if grad else (jval[k](*road_args(x, k)), None),
                                 range(R)))
            per_road = [float(o[0]) for o in outs]
            loss = sum(per_road) / R
            if not grad:
                return loss, None, per_road
            gZ = np.zeros(tuple(params[0].shape), dtype=np.float64)
            grads = [None] * len(params)
            for k, (_, gs) in enumerate(outs):
                np.add.at(gZ, idx[k], np.asarray(gs[0], dtype=np.float64) / R)
                grads[1 + 2 * k] = torch.tensor(np.asarray(gs[1], dtype=np.float64) / R, dtype=torch.float64)
                grads[2 + 2 * k] = torch.tensor(np.asarray(gs[2], dtype=np.float64) / R, dtype=torch.float64)
            grads[0] = torch.from_numpy(gZ)
            return loss, grads, per_road

        opt = torch.optim.Adam(params, lr=args.lr)
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * args.lr_min_frac)
                 if args.lr_min_frac > 0 else None)
        start, _, start_roads = evaluate(False)
        best = {"loss": start, "x": [x.detach().clone() for x in params], "it": 0}
        norms, skipped, since, stopped, recovered_at = [], 0, 0, None, []
        for it in range(1, args.iters + 1):
            loss, grads, _ = evaluate(True)
            if not math.isfinite(loss):
                grads = [torch.zeros_like(g) for g in grads]
            elif loss < best["loss"]:
                best.update(loss=loss, x=[x.detach().clone() for x in params], it=it)
                since = 0
            else:
                since += 1
            if (args.diverge_factor and len(recovered_at) < args.diverge_max
                    and (not math.isfinite(loss) or loss > args.diverge_factor * best["loss"])):
                with torch.no_grad():
                    for x, b in zip(params, best["x"]):
                        x.copy_(b)
                opt.state.clear()
                for g in opt.param_groups:
                    g["lr"] *= args.diverge_lr_mult
                if sched is not None:
                    sched.base_lrs = [b * args.diverge_lr_mult for b in sched.base_lrs]
                    sched.eta_min *= args.diverge_lr_mult
                    sched.step()
                recovered_at.append(it)
                since = 0
                print(f"{label}   step {it}: loss {loss:.4g} > {args.diverge_factor:g} x best {best['loss']:.4g} "
                      f"(step {best['it']}) -> back to the best, lr x {args.diverge_lr_mult:g} "
                      f"(now {opt.param_groups[0]['lr']:.3g}), recovery {len(recovered_at)}/{args.diverge_max}",
                      flush=True)
                opt.zero_grad()
                if checkpoint is not None:
                    checkpoint(si, minutes, it, loss, best, params)
                continue
            for x, g in zip(params, grads):
                x.grad = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip_grad))
            recent = norms[-50:]
            norms.append(gn)
            if args.spike_factor and len(recent) >= 20 and gn > args.spike_factor * float(np.median(recent)):
                opt.zero_grad()
                skipped += 1
            else:
                opt.step()
            if sched is not None:
                sched.step()
            if checkpoint is not None:
                checkpoint(si, minutes, it, loss, best, params)
            if args.patience and since >= args.patience:
                stopped = it
                break
        with torch.no_grad():
            for x, b in zip(params, best["x"]):
                x.copy_(b)
        _, _, end_roads = evaluate(False)
        roads = [t.road for t in topos]
        history.append({"window_minutes": minutes, "windows": dict(zip(roads, n_wins)), "loss_start": start,
                        "loss_end": best["loss"], "loss_start_per_road": dict(zip(roads, start_roads)),
                        "loss_end_per_road": dict(zip(roads, end_roads)), "best_at": best["it"], "steps": len(norms),
                        "grad_norm_median": float(np.median(norms)), "grad_norm_max": float(np.max(norms)),
                        "spike_steps_skipped": skipped, "stopped_early_at": stopped,
                        "divergence_recoveries_at": recovered_at, "seconds": round(time.time() - t_start, 1)})
        print(f"{label} stage {minutes:g} min ({' + '.join(f'road {r}: {n_}' for r, n_ in zip(roads, n_wins))} windows): "
              f"loss {start:.4g} -> {best['loss']:.4g} ["
              + ", ".join(f"road {r} {a:.4g} -> {b:.4g}" for r, a, b in zip(roads, start_roads, end_roads))
              + f"] (best at step {best['it']}), grad norm median {np.median(norms):.3g} max {np.max(norms):.3g}"
              + (f", {skipped} spike steps skipped" if skipped else "")
              + (f", stopped at step {stopped}" if stopped else "")
              + (f", {len(recovered_at)} divergence recoveries (steps {recovered_at})" if recovered_at else "")
              + f", {time.time() - t_start:.0f} s", flush=True)
    pool.shutdown()
    return [x.detach() for x in params], history


def report_day(topo, lp, day: LaneDay, x, label: str) -> dict:
    """Free-running over the whole period: per-hour errors per lane and per cross-section,
    origin queues, lane loads."""
    wb = batch([day.window(0, day.K)])
    with torch.no_grad():
        rho, v, q = simulate(topo, wb, *lp.bounded(*x), return_queue=True)
    rho, v, q = rho[0].numpy(), v[0].numpy(), q[0].numpy()
    li = topo.loss_idx
    station = np.array([int(c.cell_id.rsplit("_step_", 1)[1]) for c in topo.cells])
    lanes = np.array([c.lane for c in topo.cells])
    per_h = int(round(3600.0 / day.d_s))
    hours = []
    for h in range(1, day.K + 1, per_h):
        sl = slice(h, min(h + per_h, day.K + 1))
        r_s, r_o, v_s, v_o = rho[sl][:, li], day.rho[sl][:, li], v[sl][:, li], day.v[sl][:, li]
        xs_r, xs_v = [], []
        for s in sorted(set(station[li])):
            m = li[station[li] == s]
            a, b = rho[sl][:, m].sum(1), day.rho[sl][:, m].sum(1)
            qa, qb = (rho[sl][:, m] * v[sl][:, m]).sum(1), (day.rho[sl][:, m] * day.v[sl][:, m]).sum(1)
            xs_r.append(np.abs(a - b).mean())
            xs_v.append(np.abs(qa / np.maximum(a, 1e-9) - qb / np.maximum(b, 1e-9)).mean())
        hours.append({"lane_rho_mae": float(np.abs(r_s - r_o).mean()), "lane_v_mae": float(np.abs(v_s - v_o).mean()),
                      "xsec_rho_mae": float(np.mean(xs_r)), "xsec_v_mae": float(np.mean(xs_v))})
    names = [f"upstream lane {topo.cells[s].lane}" for s in topo.sources] + list(topo.onramps)
    queues = {n: {"max": float(q[:, j].max()), "end": float(q[-1, j])} for j, n in enumerate(names)}
    # demand offered over the period (vehicles) and the share still waiting at the end
    dh = day.d_s / 3600.0
    offered = [float((day.rho[:-1, s] * np.maximum(day.v[:-1, s], 0.1)).sum() * dh) for s in topo.sources] \
        + [float(day.ramp_q[:-1, j].sum() * dh) for j in range(len(topo.onramps))]
    for j, n in enumerate(names):
        queues[n]["demand"] = offered[j]
        queues[n]["unsatisfied_share"] = queues[n]["end"] / max(offered[j], 1e-9)
    n_up = len(topo.sources)
    unsat_up = sum(queues[n]["end"] for n in names[:n_up]) / max(sum(offered[:n_up]), 1e-9)
    unsat_all = sum(queues[n]["end"] for n in names) / max(sum(offered), 1e-9)
    loads = {int(l): (float(rho[1:, li][:, lanes[li] == l].mean()), float(day.rho[1:, li][:, lanes[li] == l].mean()))
             for l in sorted(set(lanes[li]))}
    print(f"{label}: free-running per hour, per lane |d rho| (veh/km/lane) "
          + " ".join(f"{h['lane_rho_mae']:.1f}" for h in hours) + " | |d v| (km/h) "
          + " ".join(f"{h['lane_v_mae']:.1f}" for h in hours) + " || cross-section |d rho| (veh/km) "
          + " ".join(f"{h['xsec_rho_mae']:.1f}" for h in hours) + " | |d v| "
          + " ".join(f"{h['xsec_v_mae']:.1f}" for h in hours), flush=True)
    print(f"{label}: mean density per lane sim/data " + ", ".join(f"{l}: {a:.1f}/{b:.1f}" for l, (a, b) in loads.items())
          + " | origin queues max/end " + ", ".join(f"{n} {d['max']:.0f}/{d['end']:.0f}" for n, d in queues.items()),
          flush=True)
    # return {"per_hour": hours, "origin_queues": queues, "lane_density_sim_data": loads}
    # Waves on the cross-section speed (what the wave terms fit), and eq. 5 over the whole
    # free run (scaled by this day's own data maxima).
    import sim_calibration_metanet_network_full_forward as fw
    vx_s = xsec_speed(topo, rho[None, 1:], v[None, 1:])[0]
    vx_o = xsec_speed(topo, day.rho[None, 1:], day.v[None, 1:])[0]
    waves = {}
    for name, vx in (("data", vx_o), ("simulation", vx_s)):
        waves[name] = fw.wave_stats_np(vx, day.d_s)
        waves[name]["wave_speed_kmh"] = fw.wave_speed_np(vx, day.d_s, topo.xsec_m)
    scale = (float(day.v[1:, li].max()), float(day.rho[1:, li].max()), float((day.rho * day.v)[1:, li].max()))
    full = batch([day.window(0, day.K)])
    # e5 = float(eq5(topo, full, torch.tensor(rho)[None], torch.tensor(v)[None], scale))
    e5 = float(eq5(topo, full, torch.tensor(rho)[None], torch.tensor(v)[None], scale, kind="original"))
    if LOSS_KIND == "wasserstein":             # the trained loss too; eq5 above stays comparable across runs
        ew = float(eq5(topo, full, torch.tensor(rho)[None], torch.tensor(v)[None], scale, kind="wasserstein"))
        print(f"{label}: free-running Wasserstein loss {ew:.4f}", flush=True)
    print(f"{label}: free-running eq5 {e5:.4f} | cross-section waves data/sim: amplitude "
          f"{waves['data']['amplitude_kmh']:.1f}/{waves['simulation']['amplitude_kmh']:.1f} km/h, period "
          f"{waves['data']['period_min']:.1f}/{waves['simulation']['period_min']:.1f} min, wave speed "
          f"{waves['data']['wave_speed_kmh']:.1f}/{waves['simulation']['wave_speed_kmh']:.1f} km/h", flush=True)
    print(f"{label}: demand unsatisfied at the end: upstream {100 * unsat_up:.1f}%, all entrances "
          f"{100 * unsat_all:.1f}% | " + ", ".join(f"{n.replace('upstream lane ', 'up ')} "
                                                   f"{100 * queues[n]['unsatisfied_share']:.0f}%" for n in names),
          flush=True)
    # return {"per_hour": hours, "origin_queues": queues, "lane_density_sim_data": loads, "free_running_eq5": e5,
    #         "waves": waves}
    return {"per_hour": hours, "origin_queues": queues, "lane_density_sim_data": loads, "free_running_eq5": e5,
            "waves": waves, "unsatisfied_upstream": unsat_up, "unsatisfied_all": unsat_all}


def calibrate_road(args, road: str):
    # configs = [json.load(open(os.path.join(net.CONFIG_DIR, f"{d}.json"))) for d in args.days]
    configs = [json.load(open(day_config_path(d))) for d in args.days]
    d_s = float(configs[0]["road_data"][road]["time_step"])
    topo = LaneTopology(configs[0], road, d_s)
    topo.origin_queue = args.origin_queue
    # lp = LaneParams(topo)
    # lp = LaneParams(topo, rho_max_min=args.rho_max_min)
    # lp = LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max)
    # lp = LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max, kappa_min=args.kappa_min)
    lp = LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max, kappa_min=args.kappa_min,
                    eta_max=args.eta_max, alpha_max=args.alpha_max)
    # days = [LaneDay(c, topo, args.offset, args.hours) for c in configs]
    days = [LaneDay(c, topo, args.offset, args.hours, args.ramp_demand) for c in configs]
    print(f"road {road}: {topo.C} lane cells ({len(topo.loss_idx)} interior mainline), {len(topo.pa)} lane pairs, "
          f"{len(topo.m_e)} mandatory pair-directions, {len(topo.stations)} stations, on-ramps {topo.onramps}; "
          f"{len(days)} days x {days[0].K} steps of {d_s:g} s", flush=True)
    warm = net.pick_warm_start([args.init_from_lanes], road) if args.init_from_lanes else None
    if warm:
        x0 = initial_from_lane_result(lp, topo, warm)
    else:
        merged = net.pick_warm_start([args.init_from], road) if args.init_from else None
        x0 = initial_from_lane_merged(topo, lp, merged, args.rate_init, args.rho_max_init)
    if args.block_cells > 1:
        lp.blocks = cell_blocks(topo, args.block_cells)
        x0 = tie_start(lp, x0, lp.blocks)
        sizes = np.bincount(lp.blocks)
        tied = sizes[sizes > 1]
        print(f"road {road}: --block-cells {args.block_cells}: {topo.C} cells -> {len(sizes)} parameter sets "
              f"({len(tied)} blocks of {tied.min()}-{tied.max()} cells, median {np.median(tied):g}; "
              f"{int((sizes == 1).sum())} cells on their own)", flush=True)
    ck_root = os.path.join(args.output_dir, "checkpoints", f"road{road}")
    os.makedirs(ck_root, exist_ok=True)

    def write(path, doc):
        tmp = path + ".tmp"
        with open(tmp, "w") as h:
            json.dump(doc, h, indent=1)
        os.replace(tmp, path)

    state = {"best_key": None, "best_loss": float("inf")}

    def checkpoint(si, minutes, it, loss, best, current=None):
        key = si
        if state["best_key"] != key or best["loss"] < state["best_loss"]:
            doc = {"road_id": road, "days": args.days, **to_result(topo, lp, *best["x"]),
                   "checkpoint": {"stage": si + 1, "window_minutes": minutes, "best_loss": best["loss"],
                                  "as_of_iteration": it}}
            write(os.path.join(ck_root, "best.json"), doc)
            state.update(best_key=key, best_loss=best["loss"])
        # if args.checkpoint_every and it % args.checkpoint_every == 0:
        #     pass   (was never implemented: only best.json was written)
        if args.checkpoint_every and current is not None and it % args.checkpoint_every == 0:
            # the parameters after this step (Adam's current iterate) and the loss just evaluated
            doc = {"road_id": road, "days": args.days, **to_result(topo, lp, *current),
                   "checkpoint": {"stage": si + 1, "window_minutes": minutes, "iteration": it,
                                  "loss_at_iteration": loss, "best_loss_in_stage": best["loss"],
                                  "written": time.strftime("%Y-%m-%d %H:%M:%S")}}
            folder = os.path.join(ck_root, f"{si + 1:02d}_{minutes:g}min", f"iter_{it:05d}")
            os.makedirs(folder, exist_ok=True)
            write(os.path.join(folder, f"checkpoint_road{road}.json"), doc)
            write(os.path.join(ck_root, "latest.json"), doc)

    x, history = fit(topo, lp, days, args, *x0, f"road {road}", checkpoint)
    res = {"road_id": road, "days": args.days, "model": "per-lane network METANET (forward fit)",
           "window": {"offset_s": args.offset, "hours": args.hours}, "origin_queue": args.origin_queue,
           "ramp_demand": args.ramp_demand,
           "grid": {"cell_length_m": "network.json", "time_step_s": d_s, "cells": topo.ids},
           "optimiser": {"stages": history, "lr": args.lr, "iters_per_stage": args.iters, "backend": args.backend,
                         "init_from": args.init_from, "init_from_lanes": args.init_from_lanes,
                         "bptt_minutes": args.bptt_minutes, "block_cells": args.block_cells, "loss": args.loss,
                         "divergence_recovery": ({"factor": args.diverge_factor, "lr_mult": args.diverge_lr_mult,
                                                  "max": args.diverge_max} if args.diverge_factor else None),
                         "shooting": ({"segment_minutes": args.shooting_minutes, "mu": args.continuity_weight,
                                       "init": args.shooting_init, "lr": args.shooting_lr,
                                       "eval_every": args.shooting_eval_every} if args.shooting_minutes > 0 else None),
                         "weights": {"wave": args.wave_weight, "wave_speed": args.wave_speed_weight,
                                     "speed_dist": args.speed_dist_weight, "smooth": args.smooth_weight,
                                     "wave_min_window": args.wave_min_window, "rough": args.rough_weight,
                                     "wave_lowpass_s": args.wave_lowpass_s, "wave_free": args.wave_free_weight,
                                     "entry": args.entry_weight, "rho_max_min": args.rho_max_min,
                                     # "tau_max": args.tau_max}},
                                     "tau_max": args.tau_max, "kappa_min": args.kappa_min,
                                     "eta_max": args.eta_max, "alpha_max": args.alpha_max}},
           **to_result(topo, lp, *x), "report": {}}
    for day, cfg_day in zip(days, args.days):
        res["report"][cfg_day] = report_day(topo, lp, day, x, f"{cfg_day} road {road}")
    return res


def calibrate_roads_shared(args, roads) -> dict:
    """--share-main-lanes: calibrate_road() for every road in ``roads`` at once, with ONE 7-value
    parameter set shared by every main-lane cell (lanes -1..-4, every station) of every road; lane -5
    and ramp cells, lane-change rates and merge delta stay per cell / per road. Checkpoints and
    results are written per road in calibrate_road()'s exact formats (every main-lane cell carries
    the shared values); the checkpoints' losses are the joint loss (mean over roads)."""
    # configs = [json.load(open(os.path.join(net.CONFIG_DIR, f"{d}.json"))) for d in args.days]
    configs = [json.load(open(day_config_path(d))) for d in args.days]
    topos, lps, days_by_road, x0s, ck_roots = [], [], [], [], []
    for road in roads:
        d_s = float(configs[0]["road_data"][road]["time_step"])
        topo = LaneTopology(configs[0], road, d_s)
        topo.origin_queue = args.origin_queue
        # lp = LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max)
        # lp = LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max, kappa_min=args.kappa_min)
        lp = LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max, kappa_min=args.kappa_min,
                        eta_max=args.eta_max, alpha_max=args.alpha_max)
        # days = [LaneDay(c, topo, args.offset, args.hours) for c in configs]
        days = [LaneDay(c, topo, args.offset, args.hours, args.ramp_demand) for c in configs]
        n_main =sum(c.road_id == road and c.lane in MAIN_LANES for c in topo.cells)
        print(f"road {road}: {topo.C} lane cells ({len(topo.loss_idx)} interior mainline, {n_main} main-lane cells "
              f"shared), {len(topo.pa)} lane pairs, {len(topo.m_e)} mandatory pair-directions, {len(topo.stations)} "
              f"stations, on-ramps {topo.onramps}; {len(days)} days x {days[0].K} steps of {d_s:g} s", flush=True)
        warm = net.pick_warm_start([args.init_from_lanes], road) if args.init_from_lanes else None
        if warm:
            x0 = initial_from_lane_result(lp, topo, warm)
        else:
            merged = net.pick_warm_start([args.init_from], road) if args.init_from else None
            x0 = initial_from_lane_merged(topo, lp, merged, args.rate_init, args.rho_max_init)
        ck_root = os.path.join(args.output_dir, "checkpoints", f"road{road}")
        os.makedirs(ck_root, exist_ok=True)
        topos.append(topo), lps.append(lp), days_by_road.append(days), x0s.append(x0), ck_roots.append(ck_root)
    idx, n_rows, ref = shared_layout(topos, lps)
    Z0 = shared_start(topos, lps, x0s, idx, n_rows, ref)
    print(f"shared main lanes: roads {'+'.join(roads)}, {n_rows} parameter rows (1 shared + {n_rows - 1} lane -5 / "
          f"ramp cells) x {len(PARAMS)} = {n_rows * len(PARAMS)} cell parameters, instead of "
          f"{sum(t.C for t in topos) * len(PARAMS)}", flush=True)

    def road_x(x, k):
        return x[0][torch.from_numpy(idx[k])], x[1 + 2 * k], x[2 + 2 * k]

    def write(path, doc):
        tmp = path + ".tmp"
        with open(tmp, "w") as h:
            json.dump(doc, h, indent=1)
        os.replace(tmp, path)

    state = {"best_key": None, "best_loss": float("inf")}

    def checkpoint(si, minutes, it, loss, best, current=None):
        key = si
        new_best = state["best_key"] != key or best["loss"] < state["best_loss"]
        for k, (road, topo, lp, ck_root) in enumerate(zip(roads, topos, lps, ck_roots)):
            if new_best:
                doc = {"road_id": road, "days": args.days, **to_result(topo, lp, *road_x(best["x"], k)),
                       "checkpoint": {"stage": si + 1, "window_minutes": minutes, "best_loss": best["loss"],
                                      "as_of_iteration": it}}
                write(os.path.join(ck_root, "best.json"), doc)
            if args.checkpoint_every and current is not None and it % args.checkpoint_every == 0:
                doc = {"road_id": road, "days": args.days, **to_result(topo, lp, *road_x(current, k)),
                       "checkpoint": {"stage": si + 1, "window_minutes": minutes, "iteration": it,
                                      "loss_at_iteration": loss, "best_loss_in_stage": best["loss"],
                                      "written": time.strftime("%Y-%m-%d %H:%M:%S")}}
                folder = os.path.join(ck_root, f"{si + 1:02d}_{minutes:g}min", f"iter_{it:05d}")
                os.makedirs(folder, exist_ok=True)
                write(os.path.join(folder, f"checkpoint_road{road}.json"), doc)
                write(os.path.join(ck_root, "latest.json"), doc)
        if new_best:
            state.update(best_key=key, best_loss=best["loss"])

    x, history = fit_shared(topos, lps, days_by_road, args, Z0, idx, [(x0[1], x0[2]) for x0 in x0s],
                            f"roads {'+'.join(roads)}", checkpoint)
    out = {}
    for k, (road, topo, lp, days) in enumerate(zip(roads, topos, lps, days_by_road)):
        xr = road_x(x, k)
        res = {"road_id": road, "days": args.days, "model": "per-lane network METANET (forward fit)",
               "window": {"offset_s": args.offset, "hours": args.hours}, "origin_queue": args.origin_queue,
           "ramp_demand": args.ramp_demand,
               "grid": {"cell_length_m": "network.json", "time_step_s": topo.d_s, "cells": topo.ids},
               "optimiser": {"stages": history, "lr": args.lr, "iters_per_stage": args.iters, "backend": args.backend,
                             "init_from": args.init_from, "init_from_lanes": args.init_from_lanes,
                             "bptt_minutes": args.bptt_minutes,
                             "divergence_recovery": ({"factor": args.diverge_factor, "lr_mult": args.diverge_lr_mult,
                                                      "max": args.diverge_max} if args.diverge_factor else None),
                             "shooting": None,
                             "shared_main_lanes": {"roads": list(roads), "lanes": list(MAIN_LANES),
                                                   "parameter_rows": n_rows},
                             "weights": {"wave": args.wave_weight, "wave_speed": args.wave_speed_weight,
                                         "speed_dist": args.speed_dist_weight, "smooth": args.smooth_weight,
                                         "wave_min_window": args.wave_min_window, "rough": args.rough_weight,
                                         "wave_lowpass_s": args.wave_lowpass_s, "wave_free": args.wave_free_weight,
                                         "entry": args.entry_weight, "rho_max_min": args.rho_max_min,
                                         # "tau_max": args.tau_max}},
                                         "tau_max": args.tau_max, "kappa_min": args.kappa_min,
                                         "eta_max": args.eta_max, "alpha_max": args.alpha_max}},
               **to_result(topo, lp, *xr), "report": {}}
        for day, cfg_day in zip(days, args.days):
            res["report"][cfg_day] = report_day(topo, lp, day, xr, f"{cfg_day} road {road}")
        out[road] = res
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=["2022-11-29", "2022-11-30"])
    p.add_argument("--roads", nargs="+", default=["2"])
    p.add_argument("--offset", type=float, default=1200.0)
    p.add_argument("--hours", type=float, default=3.5)
    p.add_argument("--origin-queue", action="store_true")
    p.add_argument("--init-from", default=None, help="lane-merged result to project start values from")
    p.add_argument("--init-from-lanes", default=None, help="per-lane result to start from")
    p.add_argument("--rate-init", type=float, default=0.2, help="start lane-change rate (1/s)")
    p.add_argument("--rho-max-init", type=float, default=120.0)
    p.add_argument("--check", action="store_true", help="compare this simulator with simulation.py and exit")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--window-minutes", type=float, nargs="+", default=[70.0])
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--spike-factor", type=float, default=100.0)
    p.add_argument("--diverge-factor", type=float, default=0.0,
                   help="divergence recovery: when a step's loss exceeds this x the stage's best (or is not "
                        "finite), roll back to the best, reset Adam and scale the lr by --diverge-lr-mult; "
                        "0 = off (not with --shooting-minutes)")
    p.add_argument("--diverge-lr-mult", type=float, default=0.5)
    p.add_argument("--diverge-max", type=int, default=10, help="divergence recoveries allowed per stage")
    p.add_argument("--patience", type=int, default=0, help="end a stage after this many steps without a new best; 0 = off")
    p.add_argument("--lr-min-frac", type=float, default=0.0, help="cosine decay to this fraction of --lr; 0 = constant")
    p.add_argument("--bptt-minutes", type=float, default=5.0)
    p.add_argument("--loss", choices=["original", "wasserstein"], default="original",
                   help="data term: original = eq. 5 (squared speed/density/flow errors, weights 20/1/1 over the "
                        "data maxima); wasserstein = the same weights and scales on the 1-D Wasserstein distance "
                        "(W1) between simulated and observed values of each scored cell over each window's steps")
    p.add_argument("--block-cells", type=int, default=1,
                   help="tie each mainline lane's parameters over blocks of ~N consecutive cells (4 = ~400 m on "
                        "the 100 m grid), never across a ramp junction or a lane add/drop (cell_blocks); ramp and "
                        "boundary cells stay per cell. Results keep one entry per cell (equal within a block). "
                        "1 = off (every cell its own parameters)")
    p.add_argument("--shooting-minutes", type=float, default=0.0,
                   help="multiple shooting (jax, eq. 5 [+ smooth, entry] only): cut every window into segments of "
                        "this length, each from free start states joined by a continuity penalty; gradients cross "
                        "one segment only (--bptt-minutes ignored); 0 = off (single shooting)")
    p.add_argument("--continuity-weight", type=float, nargs="+", default=[10.0, 1000.0],
                   help="continuity penalty weight mu: one value, or START END (geometric over each stage)")
    p.add_argument("--shooting-init", choices=["data", "sim"], default="data",
                   help="segment start states: the observed state, or the current parameters' free run "
                        "(origin queues always from the free run)")
    p.add_argument("--shooting-lr", type=float, default=None, help="Adam lr of the shooting states (default --lr)")
    p.add_argument("--shooting-eval-every", type=int, default=10,
                   help="evaluate the true single-shooting eq. 5 (best / early stop / checkpoints) every N steps")
    p.add_argument("--backend", choices=["jax", "torch"], default="jax")
    p.add_argument("--wave-weight", type=float, default=0.0,
                   help="cross-section stop-and-go spectrum + amplitude term (lane-merged fw.wave_loss); 0 = off")
    p.add_argument("--wave-speed-weight", type=float, default=0.0,
                   help="cross-section 600 m lagged-correlation (wave speed) term; 0 = off")
    p.add_argument("--speed-dist-weight", type=float, default=0.0,
                   help="cross-section congested speed distribution term; 0 = off")
    p.add_argument("--wave-min-window", type=float, default=30.0,
                   help="wave terms only in stages with windows at least this long (minutes)")
    p.add_argument("--wave-lowpass-s", type=float, default=60.0,
                   help="moving average (s) applied to simulated and data cross-section speeds before the wave "
                        "terms, so grid-scale oscillation earns nothing; 0 = off (the runs before 2026-11-29 evening)")
    p.add_argument("--entry-weight", type=float, default=0.0,
                   help="entry-shortfall penalty: per step and entrance (upstream lanes, on-ramps), the new "
                        "demand the first cell's supply cannot take, (max(0, demand - supply) / 500 veh/h)^2; 0 = off")
    # p.add_argument("--rho-max-min", type=float, default=40.0,
    #                help="lower bound on rho_max (veh/km/lane), every cell; I-24 jam densities are ~60-90")
    # default None (2026-12-18): the lower bound then comes from BOUNDS / RAMP_BOUNDS' rho_max_veh_per_km_lane
    # (40 as written), so editing those takes effect; before, the default 40 always overwrote them
    p.add_argument("--rho-max-min", type=float, default=None,
                   help="lower bound on rho_max (veh/km/lane), every cell (default: BOUNDS / RAMP_BOUNDS' "
                        "rho_max_veh_per_km_lane); I-24 jam densities are ~60-90")
    p.add_argument("--tau-max", type=float, default=None,
                   help="upper bound on tau (s), every cell (default: BOUNDS' 90); a long relaxation time "
                        "damps the stop-and-go waves")
    p.add_argument("--kappa-min", type=float, default=None,
                   help="lower bound on kappa (veh/km/lane), every cell (default: BOUNDS' 1); the anticipation "
                        "term divides by rho + kappa, so a small kappa makes it stiff at low density")
    p.add_argument("--eta-max", type=float, default=None,
                   help="upper bound on eta (km^2/h), every cell (default: BOUNDS' 90)")
    p.add_argument("--alpha-max", type=float, default=None,
                   help="upper bound on alpha, every cell (default: BOUNDS' 6); a large alpha makes the "
                        "equilibrium speed curve flat up to rho_crit and steep after it")
    p.add_argument("--wave-free-weight", type=float, default=0.0,
                   help="free-flow counterpart of the wave terms: where the data's 10-min trend is free-flowing, "
                        "sorted speeds + oscillation amplitude of the simulation vs the data (penalises waves "
                        "that outlive the real jam); 0 = off")
    p.add_argument("--rough-weight", type=float, default=0.0,
                   help="grid-scale roughness penalty: per-lane speed second differences (space and time) above "
                        "the data's, per window; 0 = off")
    p.add_argument("--smooth-weight", type=float, default=0.0,
                   help="smoothness of each lane's parameters along the lane (and of the lane-change rate "
                        "between stations), per 200 m; 0 = off")
    # p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=10,
                   help="write the current parameters every N steps to checkpoints/road<id>/<stage>_<min>min/"
                        "iter_<N>/checkpoint_road<id>.json and checkpoints/road<id>/latest.json (~25 KB each); "
                        "best.json is always kept; 0 = off")
    p.add_argument("--day-parallel", type=int, default=0,
                   help="JAX backend: split each stage's window batch into this many shards (windows are "
                        "day-major: = the number of days gives one day per shard) and run them at the same "
                        "time on separate XLA CPU devices, one core each; losses and gradients are combined "
                        "exactly. For multi-day fits at ~single-day wall time per step. eq. 5 (+ smooth, entry) "
                        # "only; ignored with multiple shooting. 0/1 = off (one batch on one core)")
                        "only; also with multiple shooting (mlj.make_loss_parallel_shoot). 0/1 = off (one "
                        "batch on one core)")
    p.add_argument("--share-main-lanes", action="store_true",
                   help="fit every road in --roads in ONE joint optimisation with a single 7-value parameter set "
                        "for every main-lane cell (lanes -1..-4, every station) of every road; lane -5 and ramp "
                        "cells keep their own values, lane-change rates and merge delta stay per road. Loss = mean "
                        "of the roads' losses. Checkpoints / results per road in the usual formats. JAX backend; "
                        "with --day-parallel N the roads run at the same time on N devices each")
    p.add_argument("--ramp-demand", choices=("ids", "screenline", "mainline"), default="ids",
                   help="how on-ramp demand is measured from the data: ids = distinct vehicle ids leaving the "
                        "ramp (msf.ramp_counts; the original, over-counts fragmented tracks and misses ramps the "
                        "data does not cover, e.g. wb_on_1070403831 from 2022-11-28); screenline = vehicles "
                        "crossing the ramp's best-covered line (msf.ramp_counts_screenline; under-counts gappy "
                        "tracks); mainline = the mainline ASM flow balance across the junction "
                        "(msf.ramp_counts_mainline; closes the road's flow balance best, but ramps < ~300 m "
                        "apart are not separated). Ramp speed is the ramp's own vehicles' in every case "
                        "but screenline")
    p.add_argument("--output-dir", default=os.path.join(HERE, "run_data", "calibration_metanet_lanes_full_forward"))
    args = p.parse_args()
    global LOSS_KIND
    LOSS_KIND = args.loss
    torch.set_num_threads(args.threads)
    if args.day_parallel > 1:
        # must precede the first jax import (metanet_lanes_jax reads it to set the XLA device count)
        if "jax" in sys.modules:
            raise SystemExit("--day-parallel: jax was imported before the XLA device count could be set")
        # os.environ["METANET_LANES_JAX_DEVICES"] = str(args.day_parallel)
        # --share-main-lanes runs the roads at the same time, each on its own --day-parallel devices
        n_dev = args.day_parallel * (len(args.roads) if args.share_main_lanes else 1)
        os.environ["METANET_LANES_JAX_DEVICES"] = str(n_dev)
    if args.check:
        check(args)
        return
    os.makedirs(args.output_dir, exist_ok=True)
    # tag = ("L100_dt2_lanes_forward_" + "-".join(f"{m:g}" for m in args.window_minutes) + "min"
    #        + ("_queue" if args.origin_queue else ""))
    tag = ("L100_dt2_lanes_forward_" + "-".join(f"{m:g}" for m in args.window_minutes) + "min"
           + ("_queue" if args.origin_queue else "")
           + "".join(f"_{n}{w:g}" for n, w in (("wave", args.wave_weight), ("speed", args.wave_speed_weight),
                                                ("dist", args.speed_dist_weight), ("smooth", args.smooth_weight),
                                                ("rough", args.rough_weight), ("free", args.wave_free_weight),
                                                ("entry", args.entry_weight))
                     if w > 0)
           + (f"_lp{args.wave_lowpass_s:g}" if args.wave_lowpass_s > 0 and
              (args.wave_weight > 0 or args.wave_speed_weight > 0 or args.speed_dist_weight > 0
               or args.wave_free_weight > 0) else "")
           # + (f"_rhomax{args.rho_max_min:g}" if args.rho_max_min != 40.0 else "")
           + (f"_rhomax{args.rho_max_min:g}" if args.rho_max_min is not None and args.rho_max_min != 40.0 else "")
           + (f"_taumax{args.tau_max:g}" if args.tau_max is not None else "")
           + (f"_kappamin{args.kappa_min:g}" if args.kappa_min is not None else "")
           + (f"_etamax{args.eta_max:g}" if args.eta_max is not None else "")
           + (f"_alphamax{args.alpha_max:g}" if args.alpha_max is not None else "")
           + (f"_ms{args.shooting_minutes:g}" if args.shooting_minutes > 0 else "")
           + ("_sharedmain" if args.share_main_lanes else "")
           + (f"_ramp{args.ramp_demand}" if args.ramp_demand != "ids" else "")
           + (f"_block{args.block_cells}" if args.block_cells > 1 else "")
           + ("_wass" if args.loss == "wasserstein" else ""))
    if args.share_main_lanes and args.block_cells > 1:
        raise SystemExit("--block-cells is not implemented with --share-main-lanes (that mode already ties "
                         "every main-lane cell)")
    if args.share_main_lanes:
        for road, res in calibrate_roads_shared(args, args.roads).items():
            out = os.path.join(args.output_dir, f"lanes_joint_{'+'.join(args.days)}_road{road}_{tag}.json")
            with open(out, "w") as h:
                json.dump(res, h, indent=1)
            print(f"wrote {out}", flush=True)
        return
    for road in args.roads:
        res = calibrate_road(args, road)
        out = os.path.join(args.output_dir, f"lanes_joint_{'+'.join(args.days)}_road{road}_{tag}.json")
        with open(out, "w") as h:
            json.dump(res, h, indent=1)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
