"""The trusted METANET calibration for the full I-24 corridor, and how cells get it.

Full-corridor METANET counterpart of fd_params.py. The canonical parameters live
in ``metanet_params_full.json`` next to this module; nothing writes that file
automatically. ``sim_calibration_metanet_full.py --joint`` writes a *candidate*
in the same format to run_data/calibration_metanet_full/; promote one by copying
it here, deliberately, as with fd_params.py:

    cp run_data/calibration_metanet_full/metanet_params_candidate_<...>.json metanet_params_full.json

Then rebuild the collapsed network so its cells carry the parameters:

    python3.12 simulation_dataset_full.py build --stages network_metanet

File format (paper units: tau s, eta km^2/h, kappa veh/km/lane, v_free km/h,
rho_crit veh/km/lane, alpha dimensionless)::

    {"source": {...how it was calibrated...},
     "roads": {"<mainline road id>": {
         "segments": [{"s_start": m, "s_end": m, "calibrated": bool, "params": {...}}, ...],
         "ramp_default": {...}}}}

Segments cover the whole road. The first and last were the calibration's
boundary segments, so they carry their interior neighbour's values
(``calibrated: false``). Ramp roads were not calibrated; they take their
mainline's ``ramp_default`` (the per-parameter median over its calibrated
segments).

Applying it: each cell takes the parameters of the segment holding its midpoint,
and its own lane count as lambda (rho_crit and kappa are per lane, so they carry
over between grids). The calibration grid is 400 m / 10 s; running on the 100 m
/ 2 s collapsed network is a different discretisation of the same model.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CANONICAL_PATH = os.path.join(HERE, "metanet_params_full.json")
PARAM_KEYS = ("tau_s", "eta_km2_per_h", "kappa_veh_per_km_lane", "v_free_kmh", "rho_crit_veh_per_km_lane", "alpha")


def load(path: Optional[str] = None) -> Optional[dict]:
    """The parameter file (CANONICAL_PATH, looked up at call time), or None if it
    does not exist."""
    path = path or CANONICAL_PATH
    if not os.path.exists(path):
        return None
    with open(path) as h:
        return json.load(h)


def params_at(table: dict, road_id: str, s: float, mainline_road: Optional[str] = None) -> Optional[dict]:
    """Paper-unit parameters for position s on road_id: the segment holding s on a
    mainline road, else the ramp default of `mainline_road`. None if neither."""
    roads = table["roads"]
    if road_id in roads:
        # Mainline: its segment's values, plus the road's merge delta (network form).
        segs = roads[road_id]["segments"]
        merge = {"merge_delta": float(roads[road_id].get("merge_delta", 0.0))}
        for seg in segs:
            if seg["s_start"] <= s < seg["s_end"]:
                return {**seg["params"], **merge}
        return {**(segs[0]["params"] if s < segs[0]["s_start"] else segs[-1]["params"]), **merge}
    if mainline_road is not None and mainline_road in roads:
        # Ramp: its own calibrated values (network form), else the mainline's default.
        ramps = roads[mainline_road].get("ramps") or {}
        return dict(ramps.get(road_id, roads[mainline_road]["ramp_default"]))
    return None


def table_from_results(result_paths) -> dict:
    """A parameter table in this module's format built from per-day (or joint)
    sim_calibration_metanet_full.py result JSONs, one per mainline road -- for
    trying a calibration (e.g. in sim_demo) without promoting it."""
    import statistics

    roads = {}
    for path in result_paths:
        with open(path) as h:
            r = json.load(h)
        params = {int(x): p for x, p in r["params_paper_units"].items()}
        interior = r["grid"]["interior"]
        segments = []
        for x, (s0, s1) in enumerate(r["grid"]["segments_s"]):
            src = min(max(x, interior[0]), interior[-1])
            segments.append({"s_start": s0, "s_end": s1, "calibrated": x in params, "params": dict(params[src])})
        entry = {
            "segments": segments,
            "ramp_default": {k: statistics.median(params[x][k] for x in interior) for k in PARAM_KEYS},
        }
        # Network-form results (sim_calibration_metanet_network_full.py) also carry
        # per-ramp parameters and the road's merge delta.
        if r.get("ramp_params_paper_units"):
            entry["ramps"] = {rid: dict(p) for rid, p in r["ramp_params_paper_units"].items()}
            entry["ramp_default"] = {k: statistics.median(p[k] for p in entry["ramps"].values())
                                     for k in PARAM_KEYS}
        if "merge_delta" in r:
            entry["merge_delta"] = float(r["merge_delta"])
        # Process-noise sigma of the speed equation, where the calibration had one
        # (fixed or learned); metanet_segments_full.build_simulation(speed_noise_kmh=None) uses it.
        if r.get("speed_noise_kmh"):
            entry["speed_noise_kmh"] = float(r["speed_noise_kmh"])
        roads[r["road_id"]] = entry
    return {"source": {"results": [os.path.basename(p) for p in result_paths]}, "roads": roads}


def per_cell_params_from_table(network, table: dict, lanes_per_cell: Dict[str, float],
                               ramp_mainline: Dict[str, str]) -> Dict[Tuple[str, str], "METANETParams"]:
    """METANETParams per cell of a collapsed network straight from a table, the
    same mapping the network_metanet stage writes (segment holding the cell's
    midpoint; ramps take their mainline's ramp default; lambda = the cell's lanes)."""
    from simulation import METANETParams

    out = {}
    for rid, road in network.roads.items():
        for cid, c in road.cells.items():
            p = params_at(table, rid, 0.5 * (c.start_s + c.end_s), ramp_mainline.get(rid))
            if p is None:
                continue
            out[(rid, cid)] = METANETParams.from_paper_units(
                tau_h=p["tau_s"] / 3600.0, eta_km2_per_h=p["eta_km2_per_h"],
                kappa_veh_per_km_lane=p["kappa_veh_per_km_lane"], v_free_kmh=p["v_free_kmh"],
                rho_crit_veh_per_km_lane=p["rho_crit_veh_per_km_lane"], alpha=p["alpha"],
                lanes=float(lanes_per_cell[f"{rid}/{cid}"]), merge_delta=float(p.get("merge_delta", 0.0)),
                rho_max_veh_per_km_lane=p.get("rho_max_veh_per_km_lane"))
    return out


def per_cell_params(network, meta: dict) -> Dict[Tuple[str, str], "METANETParams"]:
    """METANETParams per collapsed cell from network_metanet_meta.json's
    ``metanet_params_per_cell`` (written by the network_metanet stage)."""
    from simulation import METANETParams

    out = {}
    cell_params = meta.get("metanet_params_per_cell") or {}
    for key, p in cell_params.items():
        rid, cid = key.split("/", 1)
        if rid not in network.roads or cid not in network.roads[rid].cells:
            continue
        out[(rid, cid)] = METANETParams.from_paper_units(
            tau_h=p["tau_s"] / 3600.0, eta_km2_per_h=p["eta_km2_per_h"],
            kappa_veh_per_km_lane=p["kappa_veh_per_km_lane"], v_free_kmh=p["v_free_kmh"],
            rho_crit_veh_per_km_lane=p["rho_crit_veh_per_km_lane"], alpha=p["alpha"], lanes=float(p["lanes"]),
            merge_delta=float(p.get("merge_delta", 0.0)), rho_max_veh_per_km_lane=p.get("rho_max_veh_per_km_lane"))
    return out


def metanet_model_for_dataset(dataset_dir: str, **model_kwargs):
    """(Network, METANETModel) for a simulation_dataset_full/<day>/ whose
    network_metanet stage applied a parameter file."""
    from simulation import METANETModel, Network

    network = Network.from_json(os.path.join(dataset_dir, "network_metanet.json"))
    with open(os.path.join(dataset_dir, "network_metanet_meta.json")) as h:
        meta = json.load(h)
    per_cell = per_cell_params(network, meta)
    if not per_cell:
        raise SystemExit(f"{dataset_dir}: network_metanet_meta.json has no metanet_params_per_cell; promote a "
                         f"parameter file to {CANONICAL_PATH} and rerun the network_metanet stage")
    model = METANETModel(params=next(iter(per_cell.values())), per_cell_params=per_cell, **model_kwargs)
    return network, model
