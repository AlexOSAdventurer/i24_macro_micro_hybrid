"""The full corridor as network-METANET segments: one source for the dataset and the calibration.

Builds, from a day's lane-collapsed network (network_metanet.json: one cell per
100 m station per road, all lanes merged) and its data:

* the segment network -- each mainline road cut into n equal segments of about
  ``segment_length`` (n = round(road length / segment_length)), lanes merged, lambda
  the length-weighted lane count of the stations a segment covers (fractional
  where a lane starts or ends inside it); each ramp one cell spanning the ramp;
  a ramp joins / leaves the mainline segment holding its attachment station's
  midpoint; off-ramp cells carry the measured exit share (exit_probability);
* observations on it at ``time_step``: mainline density and speed overlap-weighted
  in space (stations -> segments) and time (the data's 2 s boxes -> blocks), with
  v = q / rho; ramp cells from the trajectories' vehicle counts (flow of distinct
  vehicles leaving an on-ramp / entering an off-ramp in a centred window, at their
  mean speed), because the cameras mostly see only the stretch of ramp next to
  the mainline, which biases the ramps' macro densities low.

Used by simulation_dataset_full.py (stages network_metanet_segments and
macro_metanet_segments) and sim_calibration_metanet_network_full.py.

Cell ids: ``road_<road>_segment_<x>`` (mainline x = 0..n-1, 0 and n-1 being the
boundary segments the calibration holds at the data) and ``road_<ramp>_segment_0``.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

MAINLINE_ROADS = ("1", "2")
# The segment grid (single source: simulation_dataset_full.py and the METANET
# calibrators fall back to these when a config has no "metanet_segments" block).
# DEFAULT_SEGMENT_LENGTH = 200.0
# DEFAULT_TIME_STEP = 5.0
# 100 m / 2 s: at 200 m / 5 s numerical diffusion merged neighbouring stop-and-go
# waves (the same parameters at 100 m cut time in long jams roughly in half), and
# 100 m / 2 s is macro_metanet's own grid. CFL: 140 km/h x 2 s = 78 m < 100 m.
DEFAULT_SEGMENT_LENGTH = 100.0
DEFAULT_TIME_STEP = 2.0
COUNT_WINDOW_S = 60.0


def grid_settings(config: dict) -> Tuple[float, float]:
    """(segment length m, time step s) of a config: its "metanet_segments" block, else the defaults."""
    s = {"segment_length": DEFAULT_SEGMENT_LENGTH, "time_step": DEFAULT_TIME_STEP,
         **(config.get("metanet_segments") or {})}
    return float(s["segment_length"]), float(s["time_step"])


def check_dataset_grid(ds_dir: str, segment_length: float, time_step: float) -> None:
    """Refuse a segment dataset built on a different grid than the config asks for
    (e.g. still 200 m / 5 s after the default became 100 m / 2 s): every step and
    observation index would be silently wrong."""
    import pyarrow.parquet as pq

    with open(os.path.join(ds_dir, "network_metanet_segments_meta.json")) as h:
        built_len = float(json.load(h).get("segment_length_target", float("nan")))
    pf = pq.ParquetFile(os.path.join(ds_dir, "macro_metanet_segments.parquet"))
    built_step = float(pf.read_row_group(0, columns=["time_length"]).column(0)[0].as_py())
    if abs(built_len - segment_length) > 1e-6 or abs(built_step - time_step) > 1e-9:
        raise SystemExit(
            f"{ds_dir}: the METANET segment dataset was built at {built_len:g} m / {built_step:g} s, but the "
            f"config asks for {segment_length:g} m / {time_step:g} s. Rebuild it: simulation_dataset_full.py build "
            f"--stages network_metanet_segments macro_metanet_segments")


def segment_cell_id(road_id: str, x: int) -> str:
    return f"road_{road_id}_segment_{x}"


def _stations(net: dict, road_id: str):
    cells = sorted(net["roads"][road_id]["cells"].values(), key=lambda c: c["start_s"])
    return cells, np.array([c["start_s"] for c in cells]), np.array([c["end_s"] for c in cells])


def mainline_geometry(net: dict, lanes_meta: Dict[str, float], road_id: str, segment_length: float) -> dict:
    """Segments of one mainline road: n, L (m), lo/hi (m), lambda, station weights W[x, k]."""
    cells, s0, s1 = _stations(net, road_id)
    lanes = np.array([float(lanes_meta[f"{road_id}/{c['cell_id']}"]) for c in cells])
    length = float(s1[-1] - s0[0])
    n = max(3, int(round(length / segment_length)))
    L = length / n
    lo = s0[0] + L * np.arange(n)
    hi = lo + L
    W = np.clip(np.minimum(hi[:, None], s1[None, :]) - np.maximum(lo[:, None], s0[None, :]), 0.0, None) / L
    return {"road_id": road_id, "n": n, "L": L, "lo": lo, "hi": hi, "lam": W @ lanes, "W": W,
            "station_ids": [c["cell_id"] for c in cells], "mids": 0.5 * (s0 + s1), "s_start": float(s0[0])}


def ramp_attachments(net: dict, geoms: Dict[str, dict]) -> Dict[str, dict]:
    """ramp road id -> {kind: on|off, mainline, segment, length (m), exit_share}."""
    out = {}
    for rid, r in net["roads"].items():
        if rid in MAINLINE_ROADS:
            continue
        cells = list(r["cells"].values())
        attach = None
        for main, g in geoms.items():
            index = {cid: k for k, cid in enumerate(g["station_ids"])}
            for c in cells:
                for orid, ocid in c["outflow_connections"]:
                    if orid == main:
                        attach = ("on", main, index[ocid])
            for c in net["roads"][main]["cells"].values():
                for orid, _ in c["outflow_connections"]:
                    if orid == rid:
                        attach = ("off", main, index[c["cell_id"]])
        if attach is None:
            continue
        kind, main, k = attach
        g = geoms[main]
        x = int(min(max(math.floor((g["mids"][k] - g["s_start"]) / g["L"]), 0), g["n"] - 1))
        share = next((c.get("exit_probability") for c in cells if c.get("exit_probability") is not None), None)
        out[rid] = {"kind": kind, "mainline": main, "segment": x,
                    "length": float(sum(c["end_s"] - c["start_s"] for c in cells)),
                    "exit_share": float(share) if share is not None else None}
    return out


def build_segment_network(net: dict, lanes_meta: Dict[str, float], segment_length: float) -> Tuple[dict, dict]:
    """(network JSON in Network.from_json's format, meta) for the segment network."""
    geoms = {rid: mainline_geometry(net, lanes_meta, rid, segment_length) for rid in MAINLINE_ROADS
             if rid in net["roads"]}
    ramps = ramp_attachments(net, geoms)
    out = {"network_id": net["network_id"] + "_segments", "roads": {}}
    lanes_per_cell: Dict[str, float] = {}

    def per_lane_fd(rid):
        # Station FDs are lane-aggregated (rho_j x the station's lanes); undo that.
        c = next(iter(net["roads"][rid]["cells"].values()))
        fd = dict(c["fd"])
        if "rho_j" in fd:
            fd["rho_j"] = fd["rho_j"] / float(lanes_meta[f"{rid}/{c['cell_id']}"])
        return fd

    def cell(rid, cid, s0, s1, fd_lane, lam):
        # The FD is decorative under METANET (viewer colouring); scaled to the cell's lanes.
        fd = dict(fd_lane)
        if "rho_j" in fd:
            fd["rho_j"] = fd["rho_j"] * float(lam)
        return {"road_id": rid, "cell_id": cid, "lane": -1, "start_s": float(s0), "end_s": float(s1),
                "mass": 0.0, "mask_mass": 0.0, "velocity": None, "inflow_connections": [],
                "outflow_connections": [], "fd": fd, "lane_change_model": {"type": "no_lane_change"}}

    for rid, g in geoms.items():
        src = net["roads"][rid]
        fd = per_lane_fd(rid)
        cells = {}
        for x in range(g["n"]):
            cid = segment_cell_id(rid, x)
            cells[cid] = cell(rid, cid, g["lo"][x], g["hi"][x], fd, g["lam"][x])
            lanes_per_cell[f"{rid}/{cid}"] = float(g["lam"][x])
        for x in range(g["n"] - 1):
            a, b = segment_cell_id(rid, x), segment_cell_id(rid, x + 1)
            cells[a]["outflow_connections"].append([rid, b])
            cells[b]["inflow_connections"].append([rid, a])
        out["roads"][rid] = {k: src[k] for k in ("road_id", "left_polyline", "right_polyline", "lane_data")}
        out["roads"][rid]["cells"] = cells
    for rid, info in ramps.items():
        src = net["roads"][rid]
        lam = float(np.mean([lanes_meta[f"{rid}/{k}"] for k in src["cells"]]))
        cid = segment_cell_id(rid, 0)
        c = cell(rid, cid, 0.0, info["length"], per_lane_fd(rid), lam)
        if info["kind"] == "off" and info["exit_share"] is not None:
            c["exit_probability"] = info["exit_share"]
        main_cid = segment_cell_id(info["mainline"], info["segment"])
        main_cell = out["roads"][info["mainline"]]["cells"][main_cid]
        if info["kind"] == "on":
            c["outflow_connections"].append([info["mainline"], main_cid])
            main_cell["inflow_connections"].append([rid, cid])
        else:
            main_cell["outflow_connections"].append([rid, cid])
            c["inflow_connections"].append([info["mainline"], main_cid])
        out["roads"][rid] = {k: src[k] for k in ("road_id", "left_polyline", "right_polyline", "lane_data")}
        out["roads"][rid]["cells"] = {cid: c}
        lanes_per_cell[f"{rid}/{cid}"] = lam
    meta = {
        "description": "Network METANET segments: mainline roads cut into equal segments (lanes merged, lambda = "
                       "length-weighted lane count), one cell per ramp. See metanet_segments_full.py.",
        "segment_length_target": segment_length,
        "mainline": {rid: {"segments": g["n"], "segment_length": g["L"],
                           "boundary_segments": [segment_cell_id(rid, 0), segment_cell_id(rid, g["n"] - 1)]}
                     for rid, g in geoms.items()},
        "ramps": ramps,
        "lanes_per_cell": lanes_per_cell,
    }
    return out, meta


def mainline_observations(macro_metanet: pd.DataFrame, geom: dict, t0: float, n_blocks: int,
                          time_step: float) -> Tuple[np.ndarray, np.ndarray]:
    """(rho veh/m, q veh/s) as [block, segment] for blocks [t0 + j d, t0 + (j+1) d)."""
    rid = geom["road_id"]
    df = macro_metanet[macro_metanet["road_id"] == rid]
    df = df[(df["time"] >= t0 - 2.0 * time_step) & (df["time"] < t0 + (n_blocks + 1) * time_step)].copy()
    df["flow"] = df["density"] * df["velocity"]
    rho_box = df.pivot_table(index="time", columns="cell_id", values="density").reindex(columns=geom["station_ids"])
    q_box = df.pivot_table(index="time", columns="cell_id", values="flow").reindex(columns=geom["station_ids"])
    rho_box, q_box = rho_box.ffill().bfill(), q_box.ffill().bfill()
    tb = rho_box.index.to_numpy(dtype=float)
    box_len = float(df["time_length"].iloc[0])
    blo = t0 + time_step * np.arange(n_blocks)
    Tw = np.clip(np.minimum(blo[:, None] + time_step, tb[None, :] + box_len) - np.maximum(blo[:, None], tb[None, :]),
                 0.0, None)
    Tw /= Tw.sum(axis=1, keepdims=True)
    return Tw @ rho_box.to_numpy() @ geom["W"].T, Tw @ q_box.to_numpy() @ geom["W"].T


def ramp_counts(micro_parquet: str, ramps: Dict[str, dict], t0: float, n_blocks: int, time_step: float,
                window: float = COUNT_WINDOW_S) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """ramp id -> (flow veh/s, speed m/s) per block: distinct vehicles leaving an
    on-ramp (last sample) / entering an off-ramp (first sample) in a window centred
    on the block, at their mean speed (ramp median where the window is empty)."""
    import duckdb

    if not ramps:
        return {}
    con = duckdb.connect()
    ids = ", ".join(f"'{r}'" for r in ramps)
    half = window / 2.0
    t_end = t0 + n_blocks * time_step
    veh = con.execute(f"""
        SELECT road_id, id, min(time) AS t_first, max(time) AS t_last,
               (max(s) - min(s)) / nullif(max(time) - min(time), 0) AS v
        FROM read_parquet('{micro_parquet}')
        WHERE road_id IN ({ids}) AND time >= {t0 - half - 60.0} AND time < {t_end + half + 60.0}
        GROUP BY road_id, id""").fetchdf()
    centres = t0 + time_step * (np.arange(n_blocks) + 0.5)
    out = {}
    for rid, info in ramps.items():
        vv = veh[veh["road_id"] == rid]
        event = np.sort((vv["t_last"] if info["kind"] == "on" else vv["t_first"]).to_numpy())
        speed = vv["v"].to_numpy(dtype=float)
        order = np.argsort((vv["t_last"] if info["kind"] == "on" else vv["t_first"]).to_numpy())
        speed = speed[order]
        good = np.isfinite(speed) & (speed > 1.0 / 3.6) & (speed < 150.0 / 3.6)   # 1-150 km/h
        fallback = float(np.median(speed[good])) if good.any() else 50.0 / 3.6
        lo = np.searchsorted(event, centres - half, side="left")
        hi = np.searchsorted(event, centres + half, side="left")
        flow = (hi - lo) / window
        v = np.empty(n_blocks)
        for j in range(n_blocks):
            sw = speed[lo[j]:hi[j]][good[lo[j]:hi[j]]]
            v[j] = float(np.mean(sw)) if sw.size else fallback
        out[rid] = (flow, v)
    return out


def build_simulation(config: dict, table: Optional[dict] = None, offset_s: float = 7200.0, hours: float = 1.0,
                     record_rollout: bool = True, here: Optional[str] = None,
                     speed_noise_kmh: float = 0.0, noise_seed: Optional[int] = None):
    """(Simulation, steps) of network METANET on a day's segment network, set up
    as the calibration (sim_calibration_metanet_network_full.py) sets it up:

    * parameters from `table` (metanet_params_full format, e.g.
      metanet_params_full.table_from_results) or, without one, from the segment
      meta's metanet_params_per_cell (a promoted calibration);
    * only the mainline roads the parameters cover, with their ramps; a ramp the
      calibration left to the boundary (attached to a boundary segment or its
      neighbour) is dropped, as there;
    * boundary segments held at macro_metanet_segments every step (before the step,
      for the dynamics, and after it, for what a viewer records); on-ramps fed by
      their counted flow at their counted speed (capped at 0.95 L / step, as in the
      calibration); off-ramps split by their exit share and discharge freely;
    * initial state from macro_metanet_segments at time_origin + offset_s, which is
      also the ground-truth store (empirical heatmap);
    * optional process noise on the mainline speed equation (METANETModel
      speed_noise_kmh: std accumulated over one minute by a 100 m cell; noise_seed
      for a reproducible draw). 0 = the deterministic model.
    """
    import json as _json

    import metanet_params_full
    from simulation import GroundTruthStore, METANETModel, Network, Simulation

    here = here or os.path.dirname(os.path.abspath(__file__))
    ds = os.path.join(here, config["storage_locations"]["simulation_dataset"])
    with open(os.path.join(ds, "network_metanet_segments.json")) as h:
        net = _json.load(h)
    with open(os.path.join(ds, "network_metanet_segments_meta.json")) as h:
        meta = _json.load(h)
    # step = float((config.get("metanet_segments") or {"time_step": DEFAULT_TIME_STEP})["time_step"])
    seg_len, step = grid_settings(config)
    check_dataset_grid(ds, seg_len, step)
    mains = [rid for rid in MAINLINE_ROADS if rid in net["roads"]
             and (table is None or rid in table["roads"])]
    keep = set(mains)
    for rid, info in meta["ramps"].items():
        n = meta["mainline"][info["mainline"]]["segments"]
        if info["mainline"] in keep and 1 < int(info["segment"]) < n - 2:
            keep.add(rid)
    net["roads"] = {rid: r for rid, r in net["roads"].items() if rid in keep}
    for r in net["roads"].values():
        for c in r["cells"].values():
            c["inflow_connections"] = [x for x in c["inflow_connections"] if x[0] in keep]
            c["outflow_connections"] = [x for x in c["outflow_connections"] if x[0] in keep]
    network = Network.from_dict(net)
    ramp_mainline = {rid: info["mainline"] for rid, info in meta["ramps"].items()}
    if table is not None:
        per_cell = metanet_params_full.per_cell_params_from_table(network, table, meta["lanes_per_cell"],
                                                                  ramp_mainline)
    else:
        per_cell = metanet_params_full.per_cell_params(network, meta)
    missing = [k for r in network.roads.values() for k in ((c.road_id, c.cell_id) for c in r.cells.values())
               if k not in per_cell]
    if missing:
        raise SystemExit(f"no METANET parameters for {len(missing)} cells, e.g. {missing[:3]}")
    # model = METANETModel(params=next(iter(per_cell.values())), per_cell_params=per_cell)
    model = METANETModel(params=next(iter(per_cell.values())), per_cell_params=per_cell,
                         speed_noise_kmh=speed_noise_kmh, noise_seed=noise_seed, noise_roads=mains)
    t0 = float(config["time_origin"]) + float(offset_s)
    steps = int(round(hours * 3600.0 / step))
    # Past the data the boundaries and ramp counts would just repeat their last
    # values, so a run longer than the data is refused rather than silently frozen.
    data_end = float(config["time_origin"]) + float(config["time_length"])
    if t0 + steps * step > data_end + 1e-6:
        raise SystemExit(f"build_simulation: offset {offset_s:g} s + {hours:g} h runs past the end of the data "
                         f"({(data_end - t0) / 3600.0:g} h available from that offset; the window starts at "
                         f"time_origin and lasts {float(config['time_length']) / 3600.0:g} h)")
    sim = Simulation(network=network, time_resolution=step, origin_time=t0, macro_model=model)
    sim.record_rollout = record_rollout

    df = pd.read_parquet(os.path.join(ds, "macro_metanet_segments.parquet"),
                         filters=[("road_id", "in", sorted(keep)), ("time", ">=", t0 - 1e-6),
                                  ("time", "<", t0 + (steps + 1) * step - 1e-6)])
    gt = GroundTruthStore(macro_df=df[["time", "time_length", "road_id", "cell_id", "density", "velocity"]])
    sim.initialize_from_ground_truth(gt, time_value=t0, drives_boundaries=False)
    rho_t = df.pivot_table(index="time", columns="cell_id", values="density")
    vel_t = df.pivot_table(index="time", columns="cell_id", values="velocity")
    times = rho_t.index.to_numpy(dtype=float)
    for r in network.roads.values():
        for c in r.cells.values():
            c.velocity = float(vel_t[c.cell_id].iloc[0])
            if c.road_id in ramp_mainline:
                # As the calibration: ramp speed capped at 0.95 L / step, density from the
                # counted flow at that speed.
                flow = float(rho_t[c.cell_id].iloc[0]) * float(vel_t[c.cell_id].iloc[0])
                c.velocity = max(min(c.velocity, 0.95 * c.length / step), 1.0 / 3.6)
                c.mass = flow / c.velocity * c.length
    boundary = [(rid, cid) for rid in mains for cid in meta["mainline"][rid]["boundary_segments"]]
    onramps = [(rid, segment_cell_id(rid, 0)) for rid, info in meta["ramps"].items()
               if rid in keep and info["kind"] == "on"]
    vcap = {k: 0.95 * network.get_cell(*k).length / step for k in onramps}

    def boundaries(current_time, resolution):
        j = int(min(max(np.searchsorted(times, current_time - 1e-6), 0), len(times) - 1))
        for key in boundary:
            cell = network.get_cell(*key)
            cell.mass = float(rho_t[key[1]].iloc[j]) * cell.length
            cell.velocity = float(vel_t[key[1]].iloc[j])
        for key in onramps:
            v = min(float(vel_t[key[1]].iloc[j]), vcap[key])
            sim.inflow_boundary_map[key] = float(rho_t[key[1]].iloc[j]) * float(vel_t[key[1]].iloc[j])
            model.upstream_velocity_map[key] = v

    sim.register_prestep_callback(boundaries, "metanet_segments_boundaries")
    sim.register_poststep_callback(boundaries, "metanet_segments_boundaries_repin")
    return sim, steps


def segment_observations(net_metanet: dict, lanes_meta: Dict[str, float], macro_metanet: pd.DataFrame,
                         micro_parquet: str, t0: float, n_blocks: int, segment_length: float,
                         time_step: float) -> pd.DataFrame:
    """macro_metanet_segments rows (time, time_length, road_id, cell_id, density veh/m,
    velocity m/s, source) for the whole window: mainline segments from the
    collapsed macro data, ramp cells from vehicle counts (density = flow / speed)."""
    geoms = {rid: mainline_geometry(net_metanet, lanes_meta, rid, segment_length) for rid in MAINLINE_ROADS
             if rid in net_metanet["roads"]}
    ramps = ramp_attachments(net_metanet, geoms)
    times = t0 + time_step * np.arange(n_blocks)
    frames = []
    for rid, g in geoms.items():
        rho, q = mainline_observations(macro_metanet, g, t0, n_blocks, time_step)
        v = np.where(rho > 1e-12, q / np.maximum(rho, 1e-12), 0.0)
        for x in range(g["n"]):
            frames.append(pd.DataFrame({"time": times, "road_id": rid, "cell_id": segment_cell_id(rid, x),
                                        "density": rho[:, x], "velocity": v[:, x], "source": "macro_metanet"}))
    for rid, (flow, v) in ramp_counts(micro_parquet, ramps, t0, n_blocks, time_step).items():
        frames.append(pd.DataFrame({"time": times, "road_id": rid, "cell_id": segment_cell_id(rid, 0),
                                    "density": flow / np.maximum(v, 1.0 / 3.6), "velocity": v,
                                    "source": "ramp_counts"}))
    df = pd.concat(frames, ignore_index=True)
    df.insert(1, "time_length", float(time_step))
    return df
