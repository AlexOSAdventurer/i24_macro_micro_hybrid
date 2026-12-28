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
# import sim_calibration_metanet_network_full as net
import metanet_lanes_core as core          # refactor phase 1: what this script borrowed from the gen 2/3 calibrators
from metanet_lanes_core import day_config_path  # moved there; still importable from here

HERE = os.path.dirname(os.path.abspath(__file__))
DT = torch.float64
torch.set_default_dtype(DT)
PARAMS = ["tau_s", "eta_km2_per_h", "kappa_veh_per_km_lane", "v_free_kmh", "rho_crit_veh_per_km_lane", "alpha",
          "rho_max_veh_per_km_lane"]
BOUNDS = dict(core.BOUNDS, rho_max_veh_per_km_lane=(110.0, 150.0))
RAMP_BOUNDS = dict(core.RAMP_BOUNDS, rho_max_veh_per_km_lane=(110.0, 150.0))
RATE_BOUNDS = (0.0, 1.0)          # lane-change rate, 1/s (the LWR map uses ~0.23)
MD_BOUNDS = core.MERGE_DELTA_BOUNDS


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
        # (refactor phase 2, 2026-12-28: the smoothness pairs sm_a / sm_b and the roughness triples tri /
        #  rough_cells went with the smoothness and roughness penalties)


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
             bptt_steps: Optional[int] = None, return_queue: bool = False):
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
    for k in range(T):
        if bptt_steps and k > 0 and k % bptt_steps == 0:
            rho, v, w_up, w_on = rho.detach(), v.detach(), w_up.detach(), w_on.detach()
        # pre-step pin: boundary cells at the data (time k)
        rho = rho.index_copy(1, bnd, wb["rho"][:, k, bnd])
        v = v.index_copy(1, bnd, wb["v"][:, k, bnd])
        S = cap * torch.clamp((rmax - rho) / gap_c, 0.0, 1.0)                     # receiving flow, veh/h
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
        v_multi = (num + core.FLOW_EPS * v) / (den + core.FLOW_EPS)
        v_up = torch.where(multi_up, v_multi, torch.where(single_up, v[:, up_single], v))
        v_up = v_up.index_copy(1, on, wb["ramp_v"][:, k])
        dn_multi = scat(sm_d, (rho * rho)[:, sm_s]) / (scat(sm_d, rho[:, sm_s]) + core.DENSITY_EPS)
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
    if return_queue:
        return torch.stack(rhos, 1), torch.stack(vs, 1), torch.stack(ws, 1)
    return torch.stack(rhos, 1), torch.stack(vs, 1)


# (refactor phase 2, 2026-12-28: --loss wasserstein and wasserstein_1d removed; eq. 5 is the only loss)
def eq5(topo: LaneTopology, wb: dict, rho: torch.Tensor, v: torch.Tensor, scale) -> torch.Tensor:
    """The data term, eq. 5."""
    vmax, rmax, qmax = scale
    li = torch.tensor(topo.loss_idx, dtype=torch.long)
    r, vv = rho[:, 1:, li], v[:, 1:, li]
    ro, vo = wb["rho"][:, 1:, li], wb["v"][:, 1:, li]
    W = core.WEIGHTS
    return (W["v"] * ((vv - vo) / vmax) ** 2 + W["rho"] * ((r - ro) / rmax) ** 2
            + W["q"] * ((r * vv - ro * vo) / qmax) ** 2).mean()


# --------------------------------------------------------------------------- #
# Cross-section speed (report_day's wave statistics)
# --------------------------------------------------------------------------- #
# The flow-weighted speed over each scored station's lanes, sum(rho v) / sum(rho). (Refactor phase 2,
# 2026-12-28: the optional loss terms that used it -- cross-section waves, wave speed, speed
# distribution, free flow, roughness, smoothness, entry shortfall, and their total_loss -- were removed.)
XSEC_EPS = 0.1          # veh/km: an empty cross-section takes its lanes' mean speed


def xsec_speed(topo: LaneTopology, rho, v):
    """Cross-section speed [B, T, X] (km/h) of per-lane rho, v [B, T, C] (torch or numpy)."""
    M = topo.xsec_M
    if isinstance(rho, torch.Tensor):
        M = torch.tensor(M)
    n = M.sum(1)
    return ((rho * v) @ M.T + XSEC_EPS * (v @ M.T) / n) / (rho @ M.T + XSEC_EPS)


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
    # config = json.load(open(os.path.join(core.CONFIG_DIR, f"{args.days[0]}.json")))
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
    # (refactor phase 2, 2026-12-28: the optional loss terms -- --wave-weight, --wave-speed-weight,
    #  --speed-dist-weight, --smooth-weight, --rough-weight, --wave-free-weight, --entry-weight -- and
    #  multiple shooting (--shooting-minutes) were removed; the loss is eq. 5 on both backends)
    for si, minutes in enumerate(args.window_minutes):
        wins, W = windows_of(days, minutes)
        t_start = time.time()
        if args.backend == "jax":
            import metanet_lanes_jax as mlj
            wb_np = {k: np.stack([w[k] for w in wins]) for k in ("rho", "v", "ramp_q", "ramp_v")}
            if args.day_parallel > 1:
                # --day-parallel: the window batch split into shards (one per day when it equals the
                # number of days) run at the same time on separate XLA CPU devices, losses / gradients
                # combined exactly (mlj.make_loss_parallel)
                jval, jvg = mlj.make_loss_parallel(topo, lp, wb_np, scale, core.FLOW_EPS, core.DENSITY_EPS,
                                                   core.WEIGHTS, RATE_BOUNDS, MD_BOUNDS, args.day_parallel,
                                                   bptt_steps=bptt)
            else:
                jval, jvg = mlj.make_loss(topo, lp, wb_np, scale, core.FLOW_EPS, core.DENSITY_EPS, core.WEIGHTS,
                                          RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt)

            def evaluate(grad):
                args_ = tuple(x.detach().numpy() for x in params)
                if not grad:
                    return float(jval(*args_)), None
                val, gs = jvg(*args_)
                return float(val), [torch.from_numpy(np.array(g, dtype=np.float64)) for g in gs]
        else:
            wb = batch(wins)

            def evaluate(grad):
                for x in params:
                    x.grad = None
                with torch.set_grad_enabled(grad):
                    p_, md_, rate_ = lp.bounded(*params)
                    rho, v = simulate(topo, wb, p_, md_, rate_, bptt_steps=bptt)
                    loss = eq5(topo, wb, rho, v, scale)
                if not grad:
                    return float(loss), None
                loss.backward()
                return float(loss), [x.grad.clone() for x in params]

        opt = torch.optim.Adam(params, lr=args.lr)
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * args.lr_min_frac)
                 if args.lr_min_frac > 0 else None)
        start, _ = evaluate(False)
        best = {"loss": start, "x": [x.detach().clone() for x in params], "it": 0}
        norms, skipped, since, stopped = [], 0, 0, None
        recovered_at = []       # steps where divergence recovery rolled back to the best
        for it in range(1, args.iters + 1):
            loss, grads = evaluate(True)
            if not math.isfinite(loss):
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
            if lp.blocks is not None:
                # --block-cells: one gradient per block (the mean; Adam is scale-free), so tied cells stay equal
                params[0].grad = block_mean(params[0].grad, lp.blocks)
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
        history.append({"window_minutes": minutes, "windows": len(wins), "loss_start": start, "loss_end": best["loss"],
                        "best_at": best["it"], "steps": len(norms), "grad_norm_median": float(np.median(norms)),
                        "grad_norm_max": float(np.max(norms)), "spike_steps_skipped": skipped,
                        "stopped_early_at": stopped, "divergence_recoveries_at": recovered_at,
                        "seconds": round(time.time() - t_start, 1)})
        print(f"{label} stage {minutes:g} min ({len(wins)} windows of {W} steps): "
              f"eq5 {start:.4g} -> {best['loss']:.4g} "
              f"(best at step {best['it']}), grad norm median {np.median(norms):.3g} max {np.max(norms):.3g}"
              + (f", {skipped} spike steps skipped" if skipped else "")
              + (f", stopped at step {stopped}" if stopped else "")
              + (f", {len(recovered_at)} divergence recoveries (steps {recovered_at})" if recovered_at else "")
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
    patience / best as fit(); JAX backend, eq. 5."""
    from concurrent.futures import ThreadPoolExecutor
    import metanet_lanes_jax as mlj
    if args.backend != "jax":
        raise SystemExit("--share-main-lanes needs --backend jax")
    R = len(topos)
    params = [Z0.clone().requires_grad_(True)]
    for md0, rate0 in md_rate0:
        params += [md0.clone().to(torch.float64).requires_grad_(True), rate0.clone().to(torch.float64).requires_grad_(True)]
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
            wb_np = {k_: np.stack([w[k_] for w in wins]) for k_ in ("rho", "v", "ramp_q", "ramp_v")}
            if args.day_parallel > 1:
                mk = mlj.make_loss_parallel(topo, lp, wb_np, scales[k], core.FLOW_EPS, core.DENSITY_EPS, core.WEIGHTS,
                                            RATE_BOUNDS, MD_BOUNDS, args.day_parallel, bptt_steps=bptt,
                                            device_offset=k * args.day_parallel)
            else:
                mk = mlj.make_loss(topo, lp, wb_np, scales[k], core.FLOW_EPS, core.DENSITY_EPS, core.WEIGHTS,
                                   RATE_BOUNDS, MD_BOUNDS, bptt_steps=bptt)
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
    # import sim_calibration_metanet_network_full_forward as fw   (the diagnostics now in metanet_lanes_core)
    vx_s = xsec_speed(topo, rho[None, 1:], v[None, 1:])[0]
    vx_o = xsec_speed(topo, day.rho[None, 1:], day.v[None, 1:])[0]
    waves = {}
    for name, vx in (("data", vx_o), ("simulation", vx_s)):
        waves[name] = core.wave_stats_np(vx, day.d_s)
        waves[name]["wave_speed_kmh"] = core.wave_speed_np(vx, day.d_s, topo.xsec_m)
    scale = (float(day.v[1:, li].max()), float(day.rho[1:, li].max()), float((day.rho * day.v)[1:, li].max()))
    full = batch([day.window(0, day.K)])
    e5 = float(eq5(topo, full, torch.tensor(rho)[None], torch.tensor(v)[None], scale))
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
    # configs = [json.load(open(os.path.join(core.CONFIG_DIR, f"{d}.json"))) for d in args.days]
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
    warm = core.pick_warm_start([args.init_from_lanes], road) if args.init_from_lanes else None
    if warm:
        x0 = initial_from_lane_result(lp, topo, warm)
    else:
        merged = core.pick_warm_start([args.init_from], road) if args.init_from else None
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
                         "bptt_minutes": args.bptt_minutes, "block_cells": args.block_cells,
                         "divergence_recovery": ({"factor": args.diverge_factor, "lr_mult": args.diverge_lr_mult,
                                                  "max": args.diverge_max} if args.diverge_factor else None),
                         # (refactor phase 2: "loss", "shooting" and the loss-term weights dropped; the bound
                         #  overrides that shared the "weights" record now have their own)
                         "bounds": {"rho_max_min": args.rho_max_min, "tau_max": args.tau_max,
                                    "kappa_min": args.kappa_min, "eta_max": args.eta_max,
                                    "alpha_max": args.alpha_max}},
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
    # configs = [json.load(open(os.path.join(core.CONFIG_DIR, f"{d}.json"))) for d in args.days]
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
        warm = core.pick_warm_start([args.init_from_lanes], road) if args.init_from_lanes else None
        if warm:
            x0 = initial_from_lane_result(lp, topo, warm)
        else:
            merged = core.pick_warm_start([args.init_from], road) if args.init_from else None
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
                             "shared_main_lanes": {"roads": list(roads), "lanes": list(MAIN_LANES),
                                                   "parameter_rows": n_rows},
                             "bounds": {"rho_max_min": args.rho_max_min, "tau_max": args.tau_max,
                                        "kappa_min": args.kappa_min, "eta_max": args.eta_max,
                                        "alpha_max": args.alpha_max}},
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
                        "0 = off")
    p.add_argument("--diverge-lr-mult", type=float, default=0.5)
    p.add_argument("--diverge-max", type=int, default=10, help="divergence recoveries allowed per stage")
    p.add_argument("--patience", type=int, default=0, help="end a stage after this many steps without a new best; 0 = off")
    p.add_argument("--lr-min-frac", type=float, default=0.0, help="cosine decay to this fraction of --lr; 0 = constant")
    p.add_argument("--bptt-minutes", type=float, default=5.0)
    # (refactor phase 2, 2026-12-28: --loss {original,wasserstein} removed: the loss is always eq. 5)
    p.add_argument("--block-cells", type=int, default=1,
                   help="tie each mainline lane's parameters over blocks of ~N consecutive cells (4 = ~400 m on "
                        "the 100 m grid), never across a ramp junction or a lane add/drop (cell_blocks); ramp and "
                        "boundary cells stay per cell. Results keep one entry per cell (equal within a block). "
                        "1 = off (every cell its own parameters)")
    # (refactor phase 2, 2026-12-28: multiple shooting -- --shooting-minutes, --continuity-weight,
    #  --shooting-init, --shooting-lr, --shooting-eval-every -- removed)
    p.add_argument("--backend", choices=["jax", "torch"], default="jax")
    # (refactor phase 2: the optional loss terms -- --wave-weight, --wave-speed-weight, --speed-dist-weight,
    #  --wave-min-window, --wave-lowpass-s, --entry-weight, --wave-free-weight, --rough-weight,
    #  --smooth-weight -- removed)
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
    # p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=10,
                   help="write the current parameters every N steps to checkpoints/road<id>/<stage>_<min>min/"
                        "iter_<N>/checkpoint_road<id>.json and checkpoints/road<id>/latest.json (~25 KB each); "
                        "best.json is always kept; 0 = off")
    p.add_argument("--day-parallel", type=int, default=0,
                   help="JAX backend: split each stage's window batch into this many shards (windows are "
                        "day-major: = the number of days gives one day per shard) and run them at the same "
                        "time on separate XLA CPU devices, one core each; losses and gradients are combined "
                        "exactly. For multi-day fits at ~single-day wall time per step. 0/1 = off (one batch on "
                        "one core)")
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
    # (refactor phase 2: the loss-term weight, low-pass, _ms and _wass parts of the tag went with their options;
    #  with those off they added nothing, so file names are unchanged)
    tag = ("L100_dt2_lanes_forward_" + "-".join(f"{m:g}" for m in args.window_minutes) + "min"
           + ("_queue" if args.origin_queue else "")
           # + (f"_rhomax{args.rho_max_min:g}" if args.rho_max_min != 40.0 else "")
           + (f"_rhomax{args.rho_max_min:g}" if args.rho_max_min is not None and args.rho_max_min != 40.0 else "")
           + (f"_taumax{args.tau_max:g}" if args.tau_max is not None else "")
           + (f"_kappamin{args.kappa_min:g}" if args.kappa_min is not None else "")
           + (f"_etamax{args.eta_max:g}" if args.eta_max is not None else "")
           + (f"_alphamax{args.alpha_max:g}" if args.alpha_max is not None else "")
           + ("_sharedmain" if args.share_main_lanes else "")
           + (f"_ramp{args.ramp_demand}" if args.ramp_demand != "ids" else "")
           + (f"_block{args.block_cells}" if args.block_cells > 1 else ""))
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
