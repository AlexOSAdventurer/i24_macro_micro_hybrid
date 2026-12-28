"""Per-lane network METANET on the full corridor: one METANET cell per lane per
100 m station -- exactly the per-lane network.json the LWR/triangular map uses
(lanes, lane drops/adds, exit-only lanes, ramps, exit shares) -- with lane changing
on METANET's own state (simulation.METANETModel(lateral=True)).

The lane-merged counterpart is metanet_segments_full.py (one cell per station, all
lanes merged, fractional lane count). Here every cell has lanes = 1 and its own
METANET parameters; lane changing uses each station's lane-change rate
(METANETParams.lane_change_rate), speed-incentive plus the mandatory terms of
lanes that end (drop / exit), and lane changers keep their speed.

Data: per-lane observations are macro.parquet (ASM-smoothed per lane on the same
cells and the config's 2 s step, outages applied); on-ramp inflow comes from the
trajectories' vehicle counts (metanet_segments_full.ramp_counts), as in the
lane-merged pipeline.

    build_lane_simulation(config, params, ...)  -> (Simulation, steps)

``params`` maps (road_id, cell_id) -> METANETParams; per_lane_params_from_table
projects a lane-merged parameter table onto the lanes by position (a starting
point, and what the smoke tests use), per_lane_params_from_result reads a per-lane
calibration result (sim_calibration_metanet_lanes_full_forward.py).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

import metanet_segments_full as msf

MAINLINE_ROADS = ("1", "2")
Key = Tuple[str, str]


def load_lane_network(config: dict, roads: Iterable[str], here: Optional[str] = None) -> Tuple[dict, dict, set]:
    """(network.json dict filtered to ``roads`` and their ramps, network_meta.json, kept road ids).
    A ramp is kept when its mainline is; links to dropped roads are removed."""
    here = here or os.path.dirname(os.path.abspath(__file__))
    ds = os.path.join(here, config["storage_locations"]["simulation_dataset"])
    with open(os.path.join(ds, "network.json")) as h:
        net = json.load(h)
    with open(os.path.join(ds, "network_meta.json")) as h:
        meta = json.load(h)
    keep = set(roads)
    # Ramps connected to a kept mainline. A ramp that meets the mainline exactly at a
    # cut (e.g. wb_off_180933397 at westbound's upstream end) is not linked in
    # network.json and is dropped, as the lane-merged pipeline drops boundary ramps.
    for rid, r in net["roads"].items():
        if rid in keep:
            continue
        for c in r["cells"].values():
            if any(x[0] in roads for x in c["inflow_connections"] + c["outflow_connections"]):
                keep.add(rid)
                break
    net["roads"] = {rid: r for rid, r in net["roads"].items() if rid in keep}
    for r in net["roads"].values():
        for c in r["cells"].values():
            c["inflow_connections"] = [x for x in c["inflow_connections"] if x[0] in keep]
            c["outflow_connections"] = [x for x in c["outflow_connections"] if x[0] in keep]
    return net, meta, keep


def ramp_kinds(net: dict, mains: Iterable[str]) -> Dict[str, str]:
    """ramp road id -> 'on' / 'off' (from how it connects to a mainline road)."""
    mains = set(mains)
    kinds = {}
    for rid, r in net["roads"].items():
        if rid in mains:
            continue
        for c in r["cells"].values():
            if any(x[0] in mains for x in c["outflow_connections"]):
                kinds[rid] = "on"
            if any(x[0] in mains for x in c["inflow_connections"]):
                kinds[rid] = "off"
    return kinds


def per_lane_params_from_table(network, table: dict, ramp_mainline: Dict[str, str],
                               lane_change_rate: Optional[float] = None) -> Dict[Key, "METANETParams"]:
    """Per-lane cells' METANETParams projected from a lane-merged parameter table
    (metanet_params_full format) by position: each lane cell gets the parameters of
    the segment holding its midpoint (ramps their ramp entry), lanes = 1. The
    lane-change rate is ``lane_change_rate`` (1/s) everywhere, else None (the cells'
    lane_change_model.lambda_lc)."""
    import metanet_params_full
    from simulation import METANETParams

    out = {}
    for rid, road in network.roads.items():
        for cid, c in road.cells.items():
            p = metanet_params_full.params_at(table, rid, 0.5 * (c.start_s + c.end_s), ramp_mainline.get(rid))
            if p is None:
                continue
            out[(rid, cid)] = METANETParams.from_paper_units(
                tau_h=p["tau_s"] / 3600.0, eta_km2_per_h=p["eta_km2_per_h"],
                kappa_veh_per_km_lane=p["kappa_veh_per_km_lane"], v_free_kmh=p["v_free_kmh"],
                rho_crit_veh_per_km_lane=p["rho_crit_veh_per_km_lane"], alpha=p["alpha"], lanes=1.0,
                merge_delta=float(p.get("merge_delta", 0.0)),
                rho_max_veh_per_km_lane=p.get("rho_max_veh_per_km_lane"),
                lane_change_rate_per_s=lane_change_rate)
    return out


def per_lane_params_from_result(network, result: dict) -> Dict[Key, "METANETParams"]:
    """Per-lane cells' METANETParams from a per-lane calibration result:
    result["cells"][cell_id] = paper-unit parameters, result["lane_change_rate"]
    [station] = 1/s (station = the cell's step index along its road, as a string),
    result["merge_delta"] for the mainline."""
    from simulation import METANETParams

    rates = {str(k): float(v) for k, v in (result.get("lane_change_rate") or {}).items()}
    md = float(result.get("merge_delta", 0.0))
    out = {}
    for rid, road in network.roads.items():
        for cid, c in road.cells.items():
            p = result["cells"].get(cid)
            if p is None:
                continue
            station = cid.rsplit("_step_", 1)[-1]
            out[(rid, cid)] = METANETParams.from_paper_units(
                tau_h=p["tau_s"] / 3600.0, eta_km2_per_h=p["eta_km2_per_h"],
                kappa_veh_per_km_lane=p["kappa_veh_per_km_lane"], v_free_kmh=p["v_free_kmh"],
                rho_crit_veh_per_km_lane=p["rho_crit_veh_per_km_lane"], alpha=p["alpha"], lanes=1.0,
                merge_delta=md if rid in MAINLINE_ROADS else 0.0,
                rho_max_veh_per_km_lane=p.get("rho_max_veh_per_km_lane"),
                lane_change_rate_per_s=rates.get(f"{rid}/{station}"))
    return out


# def build_lane_simulation(config: dict, params: Dict[Key, "METANETParams"], roads: Iterable[str] = ("2",),
#                           offset_s: float = 1200.0, hours: float = 3.5, record_rollout: bool = True,
#                           origin_queue: bool = False, lateral: bool = True, here: Optional[str] = None):
def build_lane_simulation(config: dict, params: Dict[Key, "METANETParams"], roads: Iterable[str] = ("2",),
                          offset_s: float = 1200.0, hours: float = 3.5, record_rollout: bool = True,
                          origin_queue: bool = False, lateral: bool = True, here: Optional[str] = None,
                          ramp_demand: str = "ids"):
    """(Simulation, steps) of per-lane network METANET over ``roads`` and their ramps.

    ``ramp_demand``: how the on-ramp demand is measured, as the calibrator's --ramp-demand
    (sim_calibration_metanet_lanes_full_forward.LaneDay): "ids" = msf.ramp_counts (distinct ids
    leaving the ramp; the original), "screenline" = msf.ramp_counts_screenline, "mainline" =
    msf.ramp_counts_mainline (mainline ASM balance across the junction). Use the one the result
    was calibrated with (its "ramp_demand" entry).

    * every lane's first and last mainline cell (network_meta sources / sinks) held at
      that lane's macro.parquet data, before each step (dynamics) and after it (record);
    * on-ramps fed at their first cell by the trajectories' vehicle counts at the
      counted speed (capped at 0.95 L / step); off-ramps discharge freely, their
      share set by the exit lanes' mandatory lane changing and the diverge split;
    * initial state from macro.parquet at time_origin + offset_s (also the
      ground-truth store, the empirical heatmap);
    * ``origin_queue``: as metanet_segments_full.build_simulation, per lane at the
      upstream end and per on-ramp (sim.origin_queues);
    * ``lateral``: METANET lane changing (METANETModel(lateral=True)); False keeps the
      CTM path's FD-based exchange (for comparison only).
    """
    from simulation import GroundTruthStore, METANETModel, Network, Simulation

    here = here or os.path.dirname(os.path.abspath(__file__))
    roads = [str(r) for r in roads]
    net, meta, keep = load_lane_network(config, roads, here)
    network = Network.from_dict(net)
    kinds = ramp_kinds(net, roads)
    step = float(config["road_data"][roads[0]]["time_step"])
    t0 = float(config["time_origin"]) + float(offset_s)
    steps = int(round(hours * 3600.0 / step))
    data_end = float(config["time_origin"]) + float(config["time_length"])
    if t0 + steps * step > data_end + 1e-6:
        raise SystemExit(f"build_lane_simulation: offset {offset_s:g} s + {hours:g} h runs past the end of the data")
    missing = [(c.road_id, c.cell_id) for r in network.roads.values() for c in r.cells.values()
               if (c.road_id, c.cell_id) not in params]
    if missing:
        raise SystemExit(f"no METANET parameters for {len(missing)} lane cells, e.g. {missing[:3]}")
    model = METANETModel(params=next(iter(params.values())), per_cell_params=params, lateral=lateral)
    sim = Simulation(network=network, time_resolution=step, origin_time=t0, macro_model=model)
    sim.record_rollout = record_rollout

    ds = os.path.join(here, config["storage_locations"]["simulation_dataset"])
    df = pd.read_parquet(os.path.join(ds, "macro.parquet"),
                         filters=[("road_id", "in", sorted(keep)), ("time", ">=", t0 - 1e-6),
                                  ("time", "<", t0 + (steps + 1) * step - 1e-6)])
    gt = GroundTruthStore(macro_df=df[["time", "time_length", "road_id", "cell_id", "density", "velocity"]])
    sim.initialize_from_ground_truth(gt, time_value=t0, drives_boundaries=False)
    rho_t = df.pivot_table(index="time", columns="cell_id", values="density")
    vel_t = df.pivot_table(index="time", columns="cell_id", values="velocity")
    times = rho_t.index.to_numpy(dtype=float)
    for r in network.roads.values():
        for c in r.cells.values():
            if c.cell_id in vel_t.columns:
                c.velocity = float(vel_t[c.cell_id].iloc[0])

    boundary = [tuple(x) for x in meta["sources"] + meta["sinks"] if x[0] in roads]
    upstream = [tuple(x) for x in meta["sources"] if x[0] in roads]
    onramps = {}
    for rid, kind in kinds.items():
        if kind == "on":
            first = min(network.roads[rid].cells.values(), key=lambda c: c.start_s)
            onramps[(rid, first.cell_id)] = first.length
    # counts = msf.ramp_counts(os.path.join(ds, "micro.parquet"), {k[0]: {"kind": "on"} for k in onramps},
    #                          t0, steps + 1, step)
    on = {k[0]: {"kind": "on"} for k in onramps}
    if ramp_demand == "ids":
        counts = msf.ramp_counts(os.path.join(ds, "micro.parquet"), on, t0, steps + 1, step)
    elif ramp_demand == "screenline":
        counts = msf.ramp_counts_screenline(os.path.join(ds, "micro.parquet"), on, t0, steps + 1, step)
    elif ramp_demand == "mainline":
        counts = msf.ramp_counts_mainline(ds, on, t0, steps + 1, step)
    else:
        raise ValueError(f"ramp_demand {ramp_demand!r}: expected ids, screenline or mainline")
    vcap = {k: 0.95 * L / step for k, L in onramps.items()}

    def boundaries(current_time, resolution):
        j = int(min(max(np.searchsorted(times, current_time - 1e-6), 0), len(times) - 1))
        k = int(min(max(round((current_time - t0) / step), 0), steps))
        for key in boundary:
            cell = network.get_cell(*key)
            cell.mass = float(rho_t[key[1]].iloc[j]) * cell.length
            cell.velocity = float(vel_t[key[1]].iloc[j])
        for key in onramps:
            flow, v = counts[key[0]]
            sim.inflow_boundary_map[key] = float(flow[k])
            model.upstream_velocity_map[key] = min(float(v[k]), vcap[key])

    # origin queues (vehicles): each lane's upstream end, each on-ramp
    succ = {}
    for key in upstream:
        c = network.get_cell(*key)
        nxt = [tuple(x) for x in c.outflow_connections if x[0] == key[0]]
        if nxt:
            succ[key] = nxt[0]
    sim.origin_queues = {**{f"{k[0]}/{k[1]}": 0.0 for k in succ}, **{k[0]: 0.0 for k in onramps}}

    def boundaries_with_queues(current_time, resolution):
        boundaries(current_time, resolution)
        dt = float(resolution)
        for key, nxt in succ.items():
            c0, c1 = network.get_cell(*key), network.get_cell(*nxt)
            qkey = f"{key[0]}/{key[1]}"
            v0 = max(float(c0.velocity or 0.0), 0.1)
            demand = c0.mass / c0.length * v0
            offer = demand + sim.origin_queues[qkey] / dt
            supply = params[nxt].supply(c1.mass / c1.length)
            sim.origin_queues[qkey] = max(0.0, sim.origin_queues[qkey] + dt * (demand - min(offer, supply)))
            c0.mass = offer / v0 * c0.length
        for key in onramps:
            demand = float(sim.inflow_boundary_map[key])
            offer = demand + sim.origin_queues[key[0]] / dt
            cell = network.get_cell(*key)
            supply = params[key].supply(cell.mass / cell.length)
            sim.origin_queues[key[0]] = max(0.0, sim.origin_queues[key[0]] + dt * (demand - min(offer, supply)))
            sim.inflow_boundary_map[key] = offer

    sim.register_prestep_callback(boundaries_with_queues if origin_queue else boundaries, "metanet_lanes_boundaries")
    sim.register_poststep_callback(boundaries, "metanet_lanes_boundaries_repin")
    return sim, steps
