"""Full-corridor counterpart of simulation_dataset.py.

Builds, for every config in ``config_full/``, a dataset folder
(``simulation_dataset_full/<day>/``) for the full I-24 MOTION corridor fluid
network (``sumo/full/build_i24_full_fluid_network.py``): two mainline roads with
partial auxiliary lanes plus eleven ramp roads. The 1-mile pipeline
(simulation_dataset.py, process_i24_motion_data.py, i24_motion_macro.py and
their outputs) is untouched.

Outputs per day, with the same schemas as simulation_dataset.py:

* ``network.json`` (+ ``network_meta.json`` sidecar): the fluid network.
* ``network_metanet.json``: the same roads with lanes collapsed to one cell per
  station (lane count per cell in ``network_metanet_meta.json``).
* ``micro.parquet``: every trajectory sample on the network, with
  ``id, time, class, s, t, length, width, height, road_id, lane_id``.
* ``macro.parquet``: Edie density and speed per network cell and time step,
  adaptively smoothed, with ``time, time_length, road_id, cell_id, density,
  velocity``; cell ids match network.json.
* ``macro_metanet.parquet``: the collapsed equivalent.

Stages, in order (``--stages``):

1. ``network`` / ``network_metanet``: write the network files. ``network_metanet``
   also writes METANET parameters per collapsed cell into
   network_metanet_meta.json (``metanet_params_per_cell``) when a calibration has
   been promoted to metanet_params_full.json (see metanet_params_full.py).
2. ``preprocess``: raw I-24 MOTION JSON -> per-road trajectory parquet parts in
   ``preprocessing_data_full/<day>/road_data/`` (replaces
   process_i24_motion_data.py). Records are streamed, never loaded whole.
3. ``micro``: the parts, cut to the time window and road extents, sorted.
4. ``macro_raw``: Edie boxes (one network cell x ``time_step``) per lane, in one
   DuckDB query per road (replaces I24MotionMacro.create_raw_macro_data).
5. ``macro``: ASM smoothing per contiguous lane segment, written as macro.parquet.
6. ``macro_metanet``: lane-collapsed macro data.
7. ``exit_probability``: per off-ramp, the share of vehicles at the mainline
   station before its gore that exit (seen on the ramp or in an exit-only lane
   there), from micro.parquet, written as ``exit_probability`` on the ramp's cells in
   network.json and network_metanet.json (diverge split + mandatory lane
   changing in simulation.py). Re-run it after ``network``, which rewrites
   network.json without it.
8. ``network_metanet_segments``: the corridor as network-METANET segments
   (metanet_segments_full.py): mainline cut into ~``metanet_segments.segment_length``
   (200 m) segments with lanes merged and a fractional lane count, one cell per
   ramp, off-ramps carrying their exit share; written to
   network_metanet_segments.json (+ _meta, which also gets per-cell METANET
   parameters when a calibration is promoted to metanet_params_full.json). Built
   from network_metanet.json, so run it after ``network_metanet`` and
   ``exit_probability``.
9. ``macro_metanet_segments``: observations on that grid every
   ``metanet_segments.time_step`` (5 s) as macro_metanet_segments.parquet:
   mainline overlap-weighted from macro_metanet.parquet, ramp cells from the
   trajectories' vehicle counts (``source`` column says which).

How trajectory samples are mapped onto the network
---------------------------------------------------
* Longitudinal: x/5280 is a mile marker. The surveyed mile posts
  (auxiliary_information/mile_marker_layer.csv) place it on the median; that
  point is projected onto the mainline road's left (median) border, which is
  what the network's s is measured along. Precomputed as a dense MM -> s table.
  The old pipeline's linear MM*5280 ft is off by up to 150 m along this corridor.
* Lateral, mainline: the data's own 12 ft lane bands of |y|, as before:
  [12,24) ft -> lane -1 ... [48,60) -> -4, and [60,72) -> -5 where the network
  has lane -5 at that s. ``t = -(|y| - 12 ft)`` in metres, as before.
* Ramps: samples in the outer bands (|y| >= 60 ft, not on a mainline lane -5)
  are placed in the SUMO frame (mile posts + y offset) and matched to the ramp
  road whose cross-section contains them. s and t are measured along/from the
  ramp's left border.
* Samples in [60, 62) ft that match no ramp are lane -4 spill (the
  cross-section shifts outward by a few feet in places) and stay on lane -4.
  Everything else off the network (shoulders, beyond the cuts, ramp stretches
  that are not modelled) is dropped.

Differences from the 1-mile macro pipeline (deliberate)
-------------------------------------------------------
* A box with no vehicle in it has density 0 and an UNDEFINED speed (NaN, so ASM
  ignores it). The old pipeline stored speed 0 for empty boxes, which ASM then
  averaged in as a stopped-traffic observation.
* The ASM kernel is truncated to ``asm_kernel_time_window`` /
  ``asm_kernel_space_window`` (config), not the whole domain: at +-300 s and
  +-1000 m the kernel weight is already below exp(-7).
* Lanes are smoothed per contiguous segment, so an auxiliary lane does not borrow
  data from another one hundreds of metres away. Lane -5 and ramp lanes reuse
  lane -4's ASM calibration (I24MotionData.road_lane_asm_lookup has none for them).
* A cell with no data anywhere in its ASM kernel window gets density 0 and the
  free-flow speed (fd_params.CANONICAL_FD_PARAMS["v_f"]), not speed 0.
* Outages are given in mile markers (``outage_locations_mm``) and converted to s,
  so they survive changes to the network geometry.

Usage::

    python simulation_dataset_full.py write-configs        # config/*.json -> config_full/*.json
    python simulation_dataset_full.py write-configs --cell-length 50 --time-step 2.0
    python simulation_dataset_full.py build                # every config_full/*.json, all stages
    python simulation_dataset_full.py build --configs config_full/2022-11-30.json --stages macro_raw macro
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUMO_FULL = os.path.join(HERE, "sumo", "full")
if SUMO_FULL not in sys.path:
    sys.path.insert(0, SUMO_FULL)
import evaluate_i24_full_network as corridor_geometry  # noqa: E402  (UTM frame, polyline projection)
from fd_params import CANONICAL_FD_PARAMS
import metanet_params_full  # noqa: E402  (canonical METANET parameters for the network_metanet stage)
from sample_i24_trajectories import read_record, record_offsets  # noqa: E402

FT = 0.3048
MILE_FT = 5280.0
LANE_BAND_FT = 12.0
MAINLINE_ROAD = {"eb": "1", "wb": "2"}
STAGES = ["network", "network_metanet", "preprocess", "micro", "macro_raw", "macro", "macro_metanet",
          "exit_probability", "network_metanet_segments", "macro_metanet_segments"]
# Network METANET segment grid (metanet_segments_full.py), used when a config has no
# "metanet_segments" block (configs written before it).
# DEFAULT_METANET_SEGMENTS = {"segment_length": 200.0, "time_step": 5.0}
import metanet_segments_full as _msf  # noqa: E402  (its DEFAULT_* constants are the single source)
DEFAULT_METANET_SEGMENTS = {"segment_length": _msf.DEFAULT_SEGMENT_LENGTH, "time_step": _msf.DEFAULT_TIME_STEP}

DEFAULT_CONFIG_SOURCE = os.path.join(HERE, "config")
DEFAULT_CONFIG_FULL = os.path.join(HERE, "config_full")
FLUID_GENERATOR = os.path.join(SUMO_FULL, "build_i24_full_fluid_network.py")


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
def write_config_files(source_folder: str = DEFAULT_CONFIG_SOURCE, out_folder: str = DEFAULT_CONFIG_FULL,
                       cell_length: float = 50.0, time_step: Optional[float] = None) -> None:
    """config/<day>.json -> config_full/<day>.json for the full-corridor network.

    The time window comes from the 1-mile config of the same day; road data
    comes from the fluid network the generator builds at ``cell_length``. The
    time step (macro box duration, s) is ``time_step`` if given, else the 1-mile
    config's. It must divide the time window evenly.
    """
    template_dir = os.path.join(HERE, "simulation_dataset_full")
    template_net = os.path.join(template_dir, "network.json")
    template_meta = os.path.join(template_dir, "network_meta.json")
    subprocess.run([sys.executable, FLUID_GENERATOR, "--cell-length", str(cell_length),
                    "--output", template_net, "--meta-output", template_meta], check=True, cwd=HERE)
    with open(template_meta) as h:
        side = json.load(h)
    with open(template_net) as h:
        lane_width = next(iter(next(iter(json.load(h)["roads"].values()))["lane_data"].values()))["width"]
    sumo_meta_path = os.path.join(SUMO_FULL, "i24_full_corridor.meta.json")
    with open(sumo_meta_path) as h:
        sumo_meta = json.load(h)

    os.makedirs(out_folder, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(source_folder, "*.json"))):
        day = os.path.splitext(os.path.basename(path))[0]
        with open(path) as h:
            src = json.load(h)
        step = float(time_step) if time_step is not None else float(src["time_step"])
        n_steps = src["time_length"] / step
        if step <= 0.0 or abs(n_steps - round(n_steps)) > 1e-9:
            raise SystemExit(f"{path}: time step {step} s does not divide the time window "
                             f"({src['time_length']} s) evenly")
        road_data = {}
        for rid, r in side["roads"].items():
            entry = {
                "kind": r["kind"],
                "direction": "eastbound" if r["direction"] == "eb" else "westbound",
                "road_length": r["length_m"],
                "cell_length": r["cell_length_m"],
                "n_steps": r["n_steps"],
                "lanes": r["max_lanes"],
                "lane_width": lane_width,
                "time_origin": src["time_origin"],
                "time_length": src["time_length"],
                "time_step": step,
                "outage_locations_mm": [],
            }
            if r["kind"] == "mainline":
                cw = sumo_meta["carriageways"][r["direction"]]
                entry["mm_upstream"] = cw["cut_upstream"]["mm"]
                entry["mm_downstream"] = cw["cut_downstream"]["mm"]
            else:
                entry["mainline_road"] = r["mainline_road"]
                entry["mainline_step"] = r["mainline_step"]
            road_data[rid] = entry
        # Interior data outage found by sumo/full/evaluate_i24_full_network.py on a
        # 10-day sample: westbound MM ~61.20-61.25 has almost no samples on any day.
        road_data["2"]["outage_locations_mm"] = [[61.20, 61.25]]
        config = {
            "time_origin": src["time_origin"],
            "time_length": src["time_length"],
            "time_step": step,
            "cell_length": cell_length,
            "road_data": road_data,
            "network": {
                "fluid_generator": os.path.relpath(FLUID_GENERATOR, HERE),
                "sumo_net": os.path.relpath(os.path.join(SUMO_FULL, "i24_full_corridor.net.xml"), HERE),
                "sumo_meta": os.path.relpath(sumo_meta_path, HERE),
                "mile_markers": "auxiliary_information/mile_marker_layer.csv",
            },
            "source_data": f"i24_motion_source_data/{day}.json",
            "macro": {
                "max_velocity": 45.0,
                "min_velocity": -15.0,
                "asm_kernel_time_window": 300.0,
                "asm_kernel_space_window": 1000.0,
            },
            # Network METANET segment grid (stages network_metanet_segments /
            # macro_metanet_segments): mainline segment length (m) and step (s).
            "metanet_segments": dict(DEFAULT_METANET_SEGMENTS),
            "storage_locations": {
                "preprocessing_data": f"preprocessing_data_full/{day}/",
                "simulation_dataset": f"simulation_dataset_full/{day}/",
            },
        }
        out = os.path.join(out_folder, f"{day}.json")
        with open(out, "w") as h:
            json.dump(config, h, indent=4)
        print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Geometry: trajectory sample -> (road, s, lane, t)
# --------------------------------------------------------------------------- #
class CorridorGeometry:
    """Maps I-24 MOTION samples (x, y in feet) onto the fluid network."""

    MM_TABLE_STEP = 0.0002  # mile (~0.3 m)

    def __init__(self, network_path: str, network_meta_path: str, sumo_net_path: str, sumo_meta_path: str,
                 mile_markers_path: str):
        with open(network_path) as h:
            net = json.load(h)
        with open(network_meta_path) as h:
            side = json.load(h)
        with open(sumo_meta_path) as h:
            sumo_meta = json.load(h)
        self.frame = corridor_geometry.NetFrame(ET.parse(sumo_net_path).getroot())
        with open(mile_markers_path, newline="") as h:
            posts = sorted((float(r["MM"]), float(r["Y_WGS84"]), float(r["X_WGS84"])) for r in csv.DictReader(h))
        self.pmm = np.array([p[0] for p in posts])
        self.pxy = self.frame.xy([p[1] for p in posts], [p[2] for p in posts])

        self.road_ids: List[str] = list(net["roads"])
        self.roads: Dict[str, Dict] = {}
        for rid, r in net["roads"].items():
            info = side["roads"][rid]
            # Exact extents from the cells themselves (the sidecar and config round them).
            n_steps = int(info["n_steps"])
            length = max(float(c["end_s"]) for c in r["cells"].values())
            dx = length / n_steps
            lanes_at = np.zeros(n_steps, dtype=np.int64)
            lane_exists = {}
            for c in r["cells"].values():
                step = int(c["cell_id"].rsplit("_step_", 1)[1])
                lanes_at[step] = max(lanes_at[step], -int(c["lane"]))
                lane_exists.setdefault(int(c["lane"]), np.zeros(n_steps, dtype=bool))[step] = True
            width = float(next(iter(r["lane_data"].values()))["width"])
            self.roads[rid] = {
                "kind": info["kind"], "direction": info["direction"], "length": length,
                "dx": dx, "n_steps": n_steps, "lanes_at": lanes_at, "lane_exists": lane_exists,
                "lane_width": width, "polyline": corridor_geometry.Polyline(np.array(r["left_polyline"])),
                "max_lanes": int(info["max_lanes"]),
            }
        # MM -> s tables for the mainlines.
        self.mm_table: Dict[str, Tuple[np.ndarray, np.ndarray, float, float]] = {}
        for d, rid in MAINLINE_ROAD.items():
            cw = sumo_meta["carriageways"][d]
            lo, hi = sorted((cw["cut_upstream"]["mm"], cw["cut_downstream"]["mm"]))
            # Cut to cut only: samples beyond the cuts are dropped, and past a road end
            # every point projects onto the end itself (equal s, no order).
            mm = np.append(np.arange(lo, hi, self.MM_TABLE_STEP), hi)
            s, _, _ = self.roads[rid]["polyline"].project(self.place(mm, np.zeros_like(mm)))
            length = self.roads[rid]["length"]
            interior = (s > 1e-6) & (s < length - 1e-6)
            ds = np.diff(s[interior]) * (1 if d == "eb" else -1)
            if not np.all(ds > 0):
                raise ValueError(f"{d}: MM -> s is not monotonic between the cuts; the mile posts and the network disagree")
            self.mm_table[rid] = (mm, s, lo, hi)
        self.ramps_by_dir = {d: [rid for rid, r in self.roads.items() if r["kind"] != "mainline" and r["direction"] == d]
                             for d in MAINLINE_ROAD}

    def place(self, mm: np.ndarray, y_ft: np.ndarray) -> np.ndarray:
        """Median point at MM via the mile posts, offset by y (EB y<0 is to the right of increasing MM)."""
        i = np.clip(np.searchsorted(self.pmm, mm) - 1, 0, len(self.pmm) - 2)
        f = (mm - self.pmm[i]) / (self.pmm[i + 1] - self.pmm[i])
        d = self.pxy[i + 1] - self.pxy[i]
        u = d / np.linalg.norm(d, axis=1)[:, None]
        right = np.stack([u[:, 1], -u[:, 0]], 1)
        return self.pxy[i] + f[:, None] * d + (-y_ft * FT)[:, None] * right

    def classify(self, x_ft: np.ndarray, y_ft: np.ndarray):
        """-> (road index into self.road_ids or -1, s, lane, t) per sample."""
        n = len(x_ft)
        road = np.full(n, -1, dtype=np.int64)
        s_out = np.zeros(n)
        lane_out = np.zeros(n, dtype=np.int64)
        t_out = np.zeros(n)
        mm_all = x_ft / MILE_FT
        ay_all = np.abs(y_ft)
        for d, sign_mask in (("eb", y_ft < 0), ("wb", y_ft > 0)):
            idx = np.where(sign_mask)[0]
            if not len(idx):
                continue
            mm, ay, y = mm_all[idx], ay_all[idx], y_ft[idx]
            rid = MAINLINE_ROAD[d]
            main = self.roads[rid]
            tab_mm, tab_s, lo, hi = self.mm_table[rid]
            order = np.argsort(tab_mm)
            s = np.interp(mm, tab_mm[order], tab_s[order])
            in_range = (mm >= lo) & (mm <= hi) & (s >= 0.0) & (s <= main["length"])
            step = np.clip((s // main["dx"]).astype(np.int64), 0, main["n_steps"] - 1)
            main_band = (ay >= LANE_BAND_FT) & (ay < 5 * LANE_BAND_FT)
            aux = (ay >= 5 * LANE_BAND_FT) & (ay < 6 * LANE_BAND_FT) & main["lane_exists"].get(-5, np.zeros(main["n_steps"], bool))[step]
            lane = -np.floor(ay / LANE_BAND_FT).astype(np.int64)

            # Ramps: outer-band samples not on a mainline lane -5.
            cand = np.where((ay >= 5 * LANE_BAND_FT) & ~(aux & in_range))[0]
            on_ramp = np.zeros(len(idx), dtype=bool)
            if len(cand):
                xy = self.place(mm[cand], y[cand])
                best_score = np.full(len(cand), np.inf)
                for k_ramp, ramp_id in enumerate(self.ramps_by_dir[d]):
                    rp = self.roads[ramp_id]
                    sr, lat, _ = rp["polyline"].project(xy)
                    width = rp["max_lanes"] * rp["lane_width"]
                    inside = (lat >= -1.0) & (lat <= width + 1.0) & (sr > 1e-6) & (sr < rp["length"] - 1e-6)
                    score = np.abs(lat - width / 2.0)
                    better = inside & (score < best_score)
                    if not better.any():
                        continue
                    best_score[better] = score[better]
                    sel = cand[better]
                    r_step = np.clip((sr[better] // rp["dx"]).astype(np.int64), 0, rp["n_steps"] - 1)
                    lane_r = -(np.floor(np.clip(lat[better], 0.0, width - 1e-6) / rp["lane_width"]).astype(np.int64) + 1)
                    lane_r = np.maximum(lane_r, -rp["lanes_at"][r_step])
                    road[idx[sel]] = self.road_ids.index(ramp_id)
                    s_out[idx[sel]] = sr[better]
                    lane_out[idx[sel]] = lane_r
                    t_out[idx[sel]] = -lat[better]
                    on_ramp[sel] = True

            spill = (ay >= 5 * LANE_BAND_FT) & (ay < 5 * LANE_BAND_FT + 2.0) & ~aux & ~on_ramp
            lane = np.where(spill, -4, lane)
            on_main = in_range & ~on_ramp & (main_band | aux | spill)
            sel = idx[on_main]
            road[sel] = self.road_ids.index(rid)
            s_out[sel] = s[on_main]
            lane_out[sel] = lane[on_main]
            t_out[sel] = -(ay[on_main] - LANE_BAND_FT) * FT
        return road, s_out, lane_out, t_out

    def mm_to_s(self, road_id: str, mm: float) -> float:
        tab_mm, tab_s, _, _ = self.mm_table[road_id]
        order = np.argsort(tab_mm)
        return float(np.interp(mm, tab_mm[order], tab_s[order]))


# --------------------------------------------------------------------------- #
# Preprocessing worker (raw JSON -> per-road parquet parts)
# --------------------------------------------------------------------------- #
def _preprocess_worker(job):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (raw_path, offsets, size, first, last, geometry_args, out_dir, part, flush_points) = job
    geom = CorridorGeometry(*geometry_args)
    writers = {}
    buf = {k: [] for k in ("time", "x", "y", "id", "class", "length", "width", "height")}
    n_buf = 0
    stats = {"records": 0, "samples": 0, "kept": 0}

    def flush():
        nonlocal n_buf
        if not n_buf:
            return
        cols = {k: np.concatenate(v) for k, v in buf.items()}
        road, s, lane, t = geom.classify(cols["x"], cols["y"])
        keep = road >= 0
        stats["kept"] += int(keep.sum())
        for r_idx in np.unique(road[keep]):
            m = road == r_idx
            rid = geom.road_ids[int(r_idx)]
            table = pa.table({
                "time": cols["time"][m], "length": cols["length"][m], "width": cols["width"][m],
                "height": cols["height"][m], "class": cols["class"][m], "id": cols["id"][m],
                "s": s[m], "t": t[m], "lane": lane[m],
                "road_id": pa.DictionaryArray.from_arrays(pa.array(np.zeros(int(m.sum()), dtype=np.int32)), pa.array([rid])),
            })
            if rid not in writers:
                writers[rid] = pq.ParquetWriter(os.path.join(out_dir, f"road{rid}_part{part}.parquet"), table.schema,
                                                compression="zstd")
            writers[rid].write_table(table)
        for v in buf.values():
            v.clear()
        n_buf = 0

    with open(raw_path, "rb") as fh:
        for i in range(first, last):
            rec = read_record(fh, offsets[i], offsets[i + 1] if i + 1 < len(offsets) else size)
            x = np.asarray(rec["x_position"], dtype=np.float64)
            n = len(x)
            stats["records"] += 1
            stats["samples"] += n
            if not n:
                continue
            buf["time"].append(np.asarray(rec["timestamp"], dtype=np.float64))
            buf["x"].append(x)
            buf["y"].append(np.asarray(rec["y_position"], dtype=np.float64))
            # Same running id as process_i24_motion_data.py: 1-based record index in the day file.
            buf["id"].append(np.full(n, i + 1, dtype=np.int64))
            buf["class"].append(np.full(n, int(rec["coarse_vehicle_class"]), dtype=np.int64))
            buf["length"].append(np.full(n, float(rec["length"])))
            buf["width"].append(np.full(n, float(rec["width"])))
            buf["height"].append(np.full(n, float(rec["height"])))
            n_buf += n
            if n_buf >= flush_points:
                flush()
    flush()
    for w in writers.values():
        w.close()
    return stats


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class I24SimulationDataFull:
    def __init__(self, config_path: str):
        with open(config_path) as h:
            self.config = json.load(h)
        self.config_path = config_path
        self.preprocessing_path = os.path.join(HERE, self.config["storage_locations"]["preprocessing_data"])
        self.simulation_path = os.path.join(HERE, self.config["storage_locations"]["simulation_dataset"])
        self.road_data_path = os.path.join(self.preprocessing_path, "road_data")
        self.macro_work_path = os.path.join(self.preprocessing_path, "macro")
        self.network_path = os.path.join(self.simulation_path, "network.json")
        self.network_meta_path = os.path.join(self.simulation_path, "network_meta.json")
        self.network_metanet_path = os.path.join(self.simulation_path, "network_metanet.json")
        self.network_metanet_meta_path = os.path.join(self.simulation_path, "network_metanet_meta.json")
        self.network_metanet_segments_path = os.path.join(self.simulation_path, "network_metanet_segments.json")
        self.network_metanet_segments_meta_path = os.path.join(self.simulation_path,
                                                               "network_metanet_segments_meta.json")
        self.macro_metanet_segments_path = os.path.join(self.simulation_path, "macro_metanet_segments.parquet")
        self.micro_final_path = os.path.join(self.simulation_path, "micro.parquet")
        self.macro_final_path = os.path.join(self.simulation_path, "macro.parquet")
        self.macro_metanet_path = os.path.join(self.simulation_path, "macro_metanet.parquet")
        for p in (self.simulation_path, self.road_data_path, self.macro_work_path):
            os.makedirs(p, exist_ok=True)

    # ---------------- helpers ---------------- #
    def _abs(self, rel: str) -> str:
        return os.path.join(HERE, rel)

    def geometry(self) -> CorridorGeometry:
        net = self.config["network"]
        return CorridorGeometry(self.network_path, self.network_meta_path, self._abs(net["sumo_net"]),
                                self._abs(net["sumo_meta"]), self._abs(net["mile_markers"]))

    def _load_network(self) -> dict:
        with open(self.network_path) as h:
            return json.load(h)

    @staticmethod
    def _duckdb(memory_limit: str = "48GB", threads: int = 16):
        import duckdb
        return duckdb.connect(config={"memory_limit": memory_limit, "threads": threads})

    def _parts(self, road_id: Optional[str] = None) -> List[str]:
        pattern = f"road{road_id}_part*.parquet" if road_id is not None else "road*_part*.parquet"
        return sorted(glob.glob(os.path.join(self.road_data_path, pattern)))

    # ---------------- 1. networks ---------------- #
    def create_network_file(self):
        subprocess.run([sys.executable, self._abs(self.config["network"]["fluid_generator"]),
                        "--cell-length", str(self.config["cell_length"]),
                        "--output", self.network_path, "--meta-output", self.network_meta_path],
                       check=True, cwd=HERE)
        # The config's road data must describe the network that was just written.
        with open(self.network_meta_path) as h:
            side = json.load(h)
        for rid, r in side["roads"].items():
            cfg = self.config["road_data"].get(rid)
            if cfg is None or cfg["n_steps"] != r["n_steps"] or abs(cfg["road_length"] - r["length_m"]) > 0.01:
                raise SystemExit(f"{self.config_path}: road {rid} does not match the generated network; "
                                 f"re-run `python simulation_dataset_full.py write-configs`")

    def create_network_file_metanet(self):
        """Lanes collapsed to one cell per (road, station), like
        I24WestAndEastNetworkCollapsed: density is the total across lanes, the
        FD's rho_j is scaled by the cell's lane count, no lane changing. Lane
        counts vary along a road here, so they are written per cell to
        network_metanet_meta.json (METANETParams.lanes is a single scalar)."""
        net = self._load_network()
        out = {"network_id": net["network_id"] + "_collapsed", "roads": {}}
        lanes_per_cell = {}
        step_of = lambda cid: int(cid.rsplit("_step_", 1)[1])  # noqa: E731
        for rid, r in net["roads"].items():
            width = float(next(iter(r["lane_data"].values()))["width"])
            stations: Dict[int, Dict] = {}
            for c in r["cells"].values():
                k = step_of(c["cell_id"])
                st = stations.setdefault(k, {"cells": [], "start_s": c["start_s"], "end_s": c["end_s"], "fd": c["fd"]})
                st["cells"].append(c)
            cells = {}
            for k, st in stations.items():
                n = len(st["cells"])
                fd = dict(st["fd"])
                fd["rho_j"] = fd["rho_j"] * n
                cid = f"road_{rid}_cell_collapsed_step_{k}"
                cells[cid] = {"road_id": rid, "cell_id": cid, "lane": -1, "start_s": st["start_s"], "end_s": st["end_s"],
                              "mass": 0.0, "mask_mass": 0.0, "velocity": None, "inflow_connections": [],
                              "outflow_connections": [], "fd": fd, "lane_change_model": {"type": "no_lane_change"}}
                lanes_per_cell[f"{rid}/{cid}"] = n
            out["roads"][rid] = {"road_id": rid, "left_polyline": r["left_polyline"],
                                 "right_polyline": r["right_polyline"],
                                 "lane_data": {"-1": {"lateral_position": 0.0, "width": width * len(r["lane_data"])}},
                                 "cells": cells}
        links = set()
        for rid, r in net["roads"].items():
            for c in r["cells"].values():
                a = (rid, f"road_{rid}_cell_collapsed_step_{step_of(c['cell_id'])}")
                for orid, ocid in c["outflow_connections"]:
                    b = (orid, f"road_{orid}_cell_collapsed_step_{step_of(ocid)}")
                    if a != b:
                        links.add((a, b))
        for a, b in sorted(links):
            out["roads"][a[0]]["cells"][a[1]]["outflow_connections"].append(list(b))
            out["roads"][b[0]]["cells"][b[1]]["inflow_connections"].append(list(a))
        with open(self.network_metanet_path, "w") as h:
            json.dump(out, h, indent=2)
        # METANET parameters per cell from the canonical metanet_params_full.json, if
        # one has been promoted (see metanet_params_full.py): each cell takes its
        # segment's values and its own lane count as lambda.
        meta = {"description": "Lane count per collapsed cell (density there is the total across these lanes)",
                "lanes_per_cell": lanes_per_cell}
        table = metanet_params_full.load()
        if table is None:
            print(f"no {metanet_params_full.CANONICAL_PATH}: network_metanet cells carry no METANET parameters",
                  flush=True)
        else:
            per_cell = {}
            for rid, r in out["roads"].items():
                mainline = self.config["road_data"].get(rid, {}).get("mainline_road")
                for cid, c in r["cells"].items():
                    p = metanet_params_full.params_at(table, rid, 0.5 * (c["start_s"] + c["end_s"]), mainline)
                    if p is not None:
                        per_cell[f"{rid}/{cid}"] = {**p, "lanes": lanes_per_cell[f"{rid}/{cid}"]}
            meta["metanet_params_source"] = table.get("source")
            meta["metanet_params_per_cell"] = per_cell
            print(f"METANET parameters from {metanet_params_full.CANONICAL_PATH} on {len(per_cell)} cells",
                  flush=True)
        with open(self.network_metanet_meta_path, "w") as h:
            json.dump(meta, h, indent=2)
        # Before METANET parameters: lane counts only.
        # with open(self.network_metanet_meta_path, "w") as h:
        #     json.dump({"description": "Lane count per collapsed cell (density there is the total across these lanes)",
        #                "lanes_per_cell": lanes_per_cell}, h, indent=2)

    # ---------------- 2. preprocessing ---------------- #
    def preprocess_trajectories(self, workers: int = 2, limit_records: Optional[int] = None,
                                flush_points: int = 4_000_000):
        raw_path = self._abs(self.config["source_data"])
        for old in self._parts():
            os.remove(old)
        print(f"indexing records in {raw_path} ...", flush=True)
        offsets = record_offsets(raw_path)
        size = os.path.getsize(raw_path)
        n = len(offsets) if limit_records is None else min(limit_records, len(offsets))
        net = self.config["network"]
        geometry_args = (self.network_path, self.network_meta_path, self._abs(net["sumo_net"]),
                         self._abs(net["sumo_meta"]), self._abs(net["mile_markers"]))
        bounds = np.linspace(0, n, workers + 1).astype(int)
        jobs = [(raw_path, offsets, size, int(bounds[k]), int(bounds[k + 1]), geometry_args, self.road_data_path, k,
                 flush_points) for k in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_preprocess_worker, jobs))
        total = {k: sum(r[k] for r in results) for k in results[0]}
        print(f"preprocessed {total['records']:,} records: {total['samples']:,} samples, "
              f"{total['kept']:,} on the network ({total['kept'] / max(total['samples'], 1):.1%})", flush=True)
        return total

    # ---------------- 3. micro ---------------- #
    def generate_micro_data(self):
        con = self._duckdb()
        geom = self.geometry()
        selects = []
        for rid, r in self.config["road_data"].items():
            road_length = geom.roads[rid]["length"]
            parts = self._parts(rid)
            if not parts:
                continue
            files = ", ".join(f"'{p}'" for p in parts)
            selects.append(f"""
                SELECT CAST(id AS BIGINT) AS id, time, CAST("class" AS BIGINT) AS "class", s, t,
                       length * {FT} AS length, width * {FT} AS width, height * {FT} AS height,
                       CAST(road_id AS VARCHAR) AS road_id, CAST(lane AS BIGINT) AS lane_id
                FROM read_parquet([{files}])
                WHERE time BETWEEN {r['time_origin']!r} AND {r['time_origin'] + r['time_length']!r}
                  AND s BETWEEN 0.0 AND {road_length!r}""")
        query = " UNION ALL ".join(selects)
        con.execute(f"COPY ({query} ORDER BY time, road_id, s, id) TO '{self.micro_final_path}' "
                    f"(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)")
        n = con.execute(f"SELECT count(*) FROM read_parquet('{self.micro_final_path}')").fetchone()[0]
        print(f"wrote {self.micro_final_path}: {n:,} rows", flush=True)

    # ---------------- 4. raw macro (Edie) ---------------- #
    def create_raw_macro_data(self):
        """Edie density/speed per (lane, time step, cell) for every road, matching
        I24MotionMacro.edie_totals: each vehicle's time in a box is its sample span
        plus one (median) sampling period, capped at the box duration; its speed is
        endpoint displacement over span; single-sample vehicles are settled at the
        box's mean speed. Boxes are half-open [lo, hi), as in the old grid path."""
        con = self._duckdb()
        geom = self.geometry()
        mc = self.config["macro"]
        for rid, r in self.config["road_data"].items():
            parts = self._parts(rid)
            t0, dt, n_t = r["time_origin"], r["time_step"], int(round(r["time_length"] / r["time_step"]))
            dx, n_x = geom.roads[rid]["dx"], geom.roads[rid]["n_steps"]
            lanes = list(range(-1, -r["lanes"] - 1, -1))
            density = {lane: np.zeros((n_t, n_x)) for lane in lanes}
            velocity = {lane: np.full((n_t, n_x), np.nan) for lane in lanes}
            if parts:
                files = ", ".join(f"'{p}'" for p in parts)
                rows = con.execute(f"""
                    WITH b AS (
                        SELECT CAST(lane AS INTEGER) AS lane, id, time, s,
                               CAST(floor((time - {t0!r}) / {dt!r}) AS BIGINT) AS ti,
                               CAST(floor(s / {dx!r}) AS BIGINT) AS xi
                        FROM read_parquet([{files}])
                    ), w AS (
                        SELECT *, time - lag(time) OVER (PARTITION BY lane, ti, xi, id ORDER BY time) AS gap
                        FROM b WHERE ti >= 0 AND ti < {n_t} AND xi >= 0 AND xi < {n_x}
                    )
                    SELECT lane, ti, xi, count(*) AS n, min(time) AS t_first, max(time) AS t_last,
                           arg_min(s, time) AS s_first, arg_max(s, time) AS s_last, median(gap) AS period
                    FROM w GROUP BY lane, ti, xi, id
                """).fetch_df()
                span = (rows["t_last"] - rows["t_first"]).to_numpy()
                valid = (rows["n"].to_numpy() >= 2) & (span >= 1e-8)
                period = rows["period"].to_numpy()
                occ = np.where(valid, np.minimum(span + np.nan_to_num(period), dt), 0.0)
                speed = np.where(valid, np.abs((rows["s_last"] - rows["s_first"]).to_numpy()) / np.where(valid, span, 1.0), 0.0)
                rows = rows.assign(occ=occ, dist=speed * occ, clipped=~valid, vperiod=np.where(valid, period, np.nan))
                box = rows.groupby(["lane", "ti", "xi"]).agg(tt=("occ", "sum"), td=("dist", "sum"),
                                                            clipped=("clipped", "sum"), period=("vperiod", "median"))
                tt, td = box["tt"].to_numpy(), box["td"].to_numpy()
                clipped, pmed = box["clipped"].to_numpy(), np.nan_to_num(box["period"].to_numpy())
                settle = (clipped > 0) & (tt > 1e-8)
                mean_speed = np.where(tt > 1e-8, td / np.where(tt > 1e-8, tt, 1.0), 0.0)
                tt = tt + np.where(settle, clipped * pmed, 0.0)
                td = td + np.where(settle, clipped * pmed * mean_speed, 0.0)
                rho = tt / (dx * dt)
                vel = np.where(tt > 1e-8, np.clip(td / np.where(tt > 1e-8, tt, 1.0), mc["min_velocity"], mc["max_velocity"]), np.nan)
                idx = box.index.to_frame(index=False)
                for lane in lanes:
                    m = (idx["lane"] == lane).to_numpy()
                    ti, xi = idx["ti"].to_numpy()[m], idx["xi"].to_numpy()[m]
                    density[lane][ti, xi] = rho[m]
                    velocity[lane][ti, xi] = vel[m]
            np.savez_compressed(os.path.join(self.macro_work_path, f"road_{rid}_raw.npz"),
                                **{f"density_{-l}": density[l] for l in lanes},
                                **{f"velocity_{-l}": velocity[l] for l in lanes})
            print(f"raw macro for road {rid}: {n_t} x {n_x} boxes x {len(lanes)} lanes", flush=True)

    # ---------------- 5. smoothed macro ---------------- #
    def create_processed_macro_data(self):
        import torch
        from i24_motion_data import I24MotionData
        from i24_motion_macro import AdaptiveSmoothing

        net = self._load_network()
        geom = self.geometry()
        mc = self.config["macro"]
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        v_free = float(CANONICAL_FD_PARAMS["v_f"])
        asm_lookup = I24MotionData.road_lane_asm_lookup[2]  # identical for both directions
        for rid, r in self.config["road_data"].items():
            raw = np.load(os.path.join(self.macro_work_path, f"road_{rid}_raw.npz"))
            dx, dt, n_x = geom.roads[rid]["dx"], r["time_step"], geom.roads[rid]["n_steps"]
            # Outage steps (mile markers -> s on this road), as in create_processed_macro_data.
            outage = np.zeros(n_x, dtype=bool)
            if r["kind"] == "mainline":
                for a, b in r["outage_locations_mm"]:
                    lo, hi = sorted((geom.mm_to_s(rid, a), geom.mm_to_s(rid, b)))
                    starts = np.arange(n_x) * dx
                    outage |= (starts >= lo) & (starts <= hi)
            lane_exists = geom.roads[rid]["lane_exists"]
            processed = {}
            for lane in range(-1, -r["lanes"] - 1, -1):
                exists = lane_exists.get(lane, np.zeros(n_x, bool))
                params = asm_lookup.get(lane, asm_lookup[-4]) if r["kind"] == "mainline" else asm_lookup[-4]
                v_out = np.full(raw[f"velocity_{-lane}"].shape, np.nan)
                d_out = np.full(raw[f"density_{-lane}"].shape, np.nan)
                # contiguous segments of this lane
                edges = np.flatnonzero(np.diff(np.concatenate([[0], exists.astype(int), [0]])))
                for a, b in zip(edges[::2], edges[1::2]):
                    v_in = raw[f"velocity_{-lane}"][:, a:b].copy()
                    d_in = raw[f"density_{-lane}"][:, a:b].copy()
                    v_in[:, outage[a:b]] = np.nan
                    d_in[:, outage[a:b]] = np.nan
                    asm_v = AdaptiveSmoothing(mc["asm_kernel_time_window"], mc["asm_kernel_space_window"], dx=dx, dt=dt,
                                              **params).to(device)
                    asm_d = AdaptiveSmoothing(mc["asm_kernel_time_window"], mc["asm_kernel_space_window"], dx=dx, dt=dt,
                                              **params).to(device)
                    with torch.no_grad():
                        v_t = torch.from_numpy(v_in[None, None]).to(torch.float32).to(device)
                        d_t = torch.from_numpy(d_in[None, None]).to(torch.float32).to(device)
                        v_s, w = asm_v(v_t)
                        d_s, _ = asm_d(d_t, w)  # density reuses the speed field's congestion weights, as before
                    v_out[:, a:b] = v_s.cpu().numpy().reshape(v_in.shape)
                    d_out[:, a:b] = d_s.cpu().numpy().reshape(d_in.shape)
                # No data anywhere in the kernel window: density 0 (nothing observed)
                # and free-flow speed, so an empty road does not read as stopped traffic.
                processed[lane] = (np.nan_to_num(d_out), np.where(np.isnan(v_out), v_free, v_out))
                #processed[lane] = (np.nan_to_num(d_out), np.nan_to_num(v_out))
            np.savez_compressed(os.path.join(self.macro_work_path, f"road_{rid}_processed.npz"),
                                **{f"density_{-l}": processed[l][0] for l in processed},
                                **{f"velocity_{-l}": processed[l][1] for l in processed})
            print(f"smoothed macro for road {rid}", flush=True)

    def _cells_by_road(self, net: dict) -> Dict[str, List[Tuple[int, int, str]]]:
        """road -> [(lane, step, cell_id)] for every network cell."""
        out = {}
        for rid, r in net["roads"].items():
            out[rid] = [(int(c["lane"]), int(c["cell_id"].rsplit("_step_", 1)[1]), c["cell_id"]) for c in r["cells"].values()]
        return out

    @staticmethod
    def _write_macro(path: str, frames: List):
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values(["time", "road_id", "cell_id"], kind="mergesort", ascending=True)
        sorting_columns = [
            pq.SortingColumn(column_index=0, descending=False, nulls_first=True),
            pq.SortingColumn(column_index=2, descending=False, nulls_first=True),
            pq.SortingColumn(column_index=3, descending=False, nulls_first=True),
        ]
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="zstd",
                       row_group_size=100000, sorting_columns=sorting_columns)
        print(f"wrote {path}: {len(df):,} rows", flush=True)

    def generate_macro_data(self):
        import pandas as pd

        net = self._load_network()
        frames = []
        for rid, cells in self._cells_by_road(net).items():
            r = self.config["road_data"][rid]
            proc = np.load(os.path.join(self.macro_work_path, f"road_{rid}_processed.npz"))
            n_t = int(round(r["time_length"] / r["time_step"]))
            times = r["time_origin"] + np.arange(n_t) * r["time_step"]
            for lane, step, cid in cells:
                frames.append(pd.DataFrame({
                    "time": times, "time_length": np.full(n_t, float(r["time_step"])), "road_id": rid,
                    "cell_id": cid, "density": proc[f"density_{-lane}"][:, step].astype(np.float64),
                    "velocity": proc[f"velocity_{-lane}"][:, step].astype(np.float64)}))
        self._write_macro(self.macro_final_path, frames)

    def generate_macro_data_metanet(self):
        """Collapsed stations: density summed over the lanes present, speed
        flow-weighted (unweighted mean where the station is empty), as in
        simulation_dataset.generate_macro_data_metanet."""
        import pandas as pd

        net = self._load_network()
        frames = []
        for rid, cells in self._cells_by_road(net).items():
            r = self.config["road_data"][rid]
            proc = np.load(os.path.join(self.macro_work_path, f"road_{rid}_processed.npz"))
            n_t = int(round(r["time_length"] / r["time_step"]))
            times = r["time_origin"] + np.arange(n_t) * r["time_step"]
            by_step: Dict[int, List[int]] = {}
            for lane, step, _ in cells:
                by_step.setdefault(step, []).append(lane)
            for step, lanes in sorted(by_step.items()):
                dens = np.stack([proc[f"density_{-l}"][:, step] for l in lanes]).astype(np.float64)
                vel = np.stack([proc[f"velocity_{-l}"][:, step] for l in lanes]).astype(np.float64)
                total = dens.sum(0)
                flow = (dens * vel).sum(0)
                v = np.where(total > 1e-12, flow / np.where(total > 1e-12, total, 1.0), vel.mean(0))
                frames.append(pd.DataFrame({
                    "time": times, "time_length": np.full(n_t, float(r["time_step"])), "road_id": rid,
                    "cell_id": f"road_{rid}_cell_collapsed_step_{step}", "density": total, "velocity": v}))
        self._write_macro(self.macro_metanet_path, frames)

    # ---------------- 7. off-ramp exit probabilities ---------------- #
    def estimate_exit_probabilities(self) -> Dict[str, float]:
        """beta per off-ramp, from distinct trajectory ids in micro.parquet:

            beta = |vehicles exiting| / |vehicles at the mainline station just
                   before the gore (any lane)|

        where the exiting set is every vehicle seen on the ramp plus every
        vehicle seen at that station in a lane that ends in the ramp (an
        exit-only auxiliary lane: all of its traffic leaves there). The second
        part matters because the cameras see little of several ramps but do see
        the exit lane right up to the gore. A lane that splits (continues on the
        mainline and also feeds the ramp) contributes only through the ramp.

        Written as ``exit_probability`` on every cell of the ramp in
        network.json (and network_metanet.json, if built), where
        simulation.Simulation uses it for the diverge split and
        MandatoryLaneChange for the exit-lane target.

        A ramp that diverges at the mainline's upstream cut (a boundary source)
        has no mainline upstream of it in the network and gets none."""
        con = self._duckdb()
        with open(self.network_meta_path) as h:
            side = json.load(h)
        net = self._load_network()
        micro = self.micro_final_path
        step_of = lambda cid: int(cid.rsplit("_step_", 1)[1])  # noqa: E731

        betas: Dict[str, float] = {}
        for rid, r in side["roads"].items():
            if r["kind"] != "off_ramp" or "boundary" in r:
                continue
            mroad, gore_step = r["mainline_road"], int(r["mainline_step"]) - 1
            dx = side["roads"][mroad]["cell_length_m"]
            lo, hi = gore_step * dx, (gore_step + 1) * dx
            exit_lanes = sorted({int(c["lane"]) for c in net["roads"][mroad]["cells"].values()
                                 if step_of(c["cell_id"]) == gore_step and c["outflow_connections"]
                                 and all(o[0] == rid for o in c["outflow_connections"])})
            station = f"road_id = '{mroad}' AND s >= {lo!r} AND s < {hi!r}"
            exit_lane_sql = (f"UNION SELECT id FROM read_parquet('{micro}') WHERE {station} "
                             f"AND lane_id IN ({', '.join(str(l) for l in exit_lanes)})") if exit_lanes else ""
            n_exit, n_ramp = con.execute(f"""
                WITH e AS (SELECT id FROM read_parquet('{micro}') WHERE road_id = '{rid}' {exit_lane_sql})
                SELECT count(DISTINCT id),
                       (SELECT count(DISTINCT id) FROM read_parquet('{micro}') WHERE road_id = '{rid}')
                FROM e""").fetchone()
            n_main = con.execute(f"SELECT count(DISTINCT id) FROM read_parquet('{micro}') WHERE {station}").fetchone()[0]
            if not n_main:
                print(f"  {rid}: no vehicles at mainline step {gore_step}; exit_probability left unset", flush=True)
                continue
            betas[rid] = round(n_exit / n_main, 6)
            print(f"  {rid}: {n_exit} exiting ({n_ramp} seen on the ramp, exit-only lanes {exit_lanes or 'none'}) "
                  f"of {n_main} at road {mroad} step {gore_step} -> exit_probability {betas[rid]:.4f}", flush=True)

        # Earlier estimate, kept for comparison: flow = density * speed from
        # macro.parquet, summed over the window, ramp's first station over the
        # mainline gore station. It reads ramps the cameras barely cover as
        # nearly empty (EB Old Hickory exit 0.001), since an empty ASM cell is
        # density 0.
        # def total_flow(rid: str, step: int) -> float:
        #     cells = [c["cell_id"] for c in net["roads"][rid]["cells"].values()
        #              if int(c["cell_id"].rsplit("_step_", 1)[1]) == step]
        #     ids = ", ".join(f"'{c}'" for c in cells)
        #     q = con.execute(f"""
        #         SELECT sum(density * velocity * time_length) FROM read_parquet('{self.macro_final_path}')
        #         WHERE road_id = '{rid}' AND cell_id IN ({ids})""").fetchone()[0]
        #     return float(q or 0.0)
        # for rid, r in side["roads"].items():
        #     if r["kind"] != "off_ramp" or "boundary" in r:
        #         continue
        #     gore_step = int(r["mainline_step"]) - 1
        #     ramp_q = total_flow(rid, 0)
        #     main_q = total_flow(r["mainline_road"], gore_step)
        #     if main_q > 0.0:
        #         betas[rid] = round(ramp_q / main_q, 6)

        for path in (self.network_path, self.network_metanet_path):
            if not os.path.exists(path):
                continue
            with open(path) as h:
                data = json.load(h)
            for rid, b in betas.items():
                for c in data["roads"][rid]["cells"].values():
                    c["exit_probability"] = b
            with open(path, "w") as h:
                json.dump(data, h, indent=2)
            print(f"wrote exit probabilities into {path}", flush=True)
        return betas

    # ---------------- driver ---------------- #
    # ---------------- 8. network METANET segments ---------------- #
    def _metanet_segments_settings(self) -> Tuple[float, float]:
        s = {**DEFAULT_METANET_SEGMENTS, **(self.config.get("metanet_segments") or {})}
        return float(s["segment_length"]), float(s["time_step"])

    def create_network_file_metanet_segments(self):
        """network_metanet_segments.json (+ _meta): the corridor as network-METANET
        segments (metanet_segments_full.py) built from network_metanet.json, so run
        it after network_metanet and exit_probability. When a calibration has been
        promoted to metanet_params_full.json, each cell's METANET parameters (its
        segment's or its ramp's, the road's merge delta on mainline cells) and lambda
        are written to the meta as metanet_params_per_cell."""
        import metanet_segments_full

        with open(self.network_metanet_path) as h:
            net = json.load(h)
        with open(self.network_metanet_meta_path) as h:
            lanes_meta = json.load(h)["lanes_per_cell"]
        seg_len, _ = self._metanet_segments_settings()
        out, meta = metanet_segments_full.build_segment_network(net, lanes_meta, seg_len)
        missing = [r for r, info in meta["ramps"].items() if info["kind"] == "off" and info["exit_share"] is None]
        if missing:
            print(f"off-ramps without exit_probability (run the exit_probability stage first): {missing}", flush=True)
        table = metanet_params_full.load()
        if table is None:
            print(f"no {metanet_params_full.CANONICAL_PATH}: segment cells carry no METANET parameters", flush=True)
        else:
            per_cell = {}
            for rid, r in out["roads"].items():
                mainline = meta["ramps"].get(rid, {}).get("mainline")
                for cid, c in r["cells"].items():
                    p = metanet_params_full.params_at(table, rid, 0.5 * (c["start_s"] + c["end_s"]), mainline)
                    if p is not None:
                        per_cell[f"{rid}/{cid}"] = {**p, "lanes": meta["lanes_per_cell"][f"{rid}/{cid}"]}
            meta["metanet_params_source"] = table.get("source")
            meta["metanet_params_per_cell"] = per_cell
            print(f"METANET parameters from {metanet_params_full.CANONICAL_PATH} on {len(per_cell)} cells", flush=True)
        with open(self.network_metanet_segments_path, "w") as h:
            json.dump(out, h, indent=2)
        with open(self.network_metanet_segments_meta_path, "w") as h:
            json.dump(meta, h, indent=2)
        print(f"wrote {self.network_metanet_segments_path}: "
              + ", ".join(f"road {rid} {m['segments']} x {m['segment_length']:.1f} m" for rid, m in meta["mainline"].items())
              + f", {len(meta['ramps'])} ramps", flush=True)

    def generate_macro_data_metanet_segments(self):
        """macro_metanet_segments.parquet: observations on the segment grid at the
        configured step over the whole window -- mainline from macro_metanet.parquet
        (overlap-weighted in space and time), ramps from the trajectories' vehicle
        counts (metanet_segments_full.segment_observations)."""
        import pandas as pd

        import metanet_segments_full

        with open(self.network_metanet_path) as h:
            net = json.load(h)
        with open(self.network_metanet_meta_path) as h:
            lanes_meta = json.load(h)["lanes_per_cell"]
        seg_len, step = self._metanet_segments_settings()
        n_blocks = int(round(float(self.config["time_length"]) / step))
        macro = pd.read_parquet(self.macro_metanet_path)
        df = metanet_segments_full.segment_observations(net, lanes_meta, macro, self.micro_final_path,
                                                        float(self.config["time_origin"]), n_blocks, seg_len, step)
        df.to_parquet(self.macro_metanet_segments_path, index=False)
        print(f"wrote {self.macro_metanet_segments_path}: {len(df)} rows, {df['cell_id'].nunique()} cells, "
              f"{n_blocks} blocks of {step:g} s", flush=True)

    def build(self, stages: List[str], workers: int = 2, limit_records: Optional[int] = None):
        for stage in stages:
            print(f"== {os.path.basename(self.config_path)}: {stage}", flush=True)
            if stage == "network":
                self.create_network_file()
            elif stage == "network_metanet":
                self.create_network_file_metanet()
            elif stage == "preprocess":
                self.preprocess_trajectories(workers=workers, limit_records=limit_records)
            elif stage == "micro":
                self.generate_micro_data()
            elif stage == "macro_raw":
                self.create_raw_macro_data()
            elif stage == "macro":
                self.create_processed_macro_data()
                self.generate_macro_data()
            elif stage == "macro_metanet":
                self.generate_macro_data_metanet()
            elif stage == "exit_probability":
                self.estimate_exit_probabilities()
            elif stage == "network_metanet_segments":
                self.create_network_file_metanet_segments()
            elif stage == "macro_metanet_segments":
                self.generate_macro_data_metanet_segments()
            else:
                raise ValueError(f"unknown stage {stage}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write-configs", help="config/*.json -> config_full/*.json")
    w.add_argument("--source", default=DEFAULT_CONFIG_SOURCE)
    w.add_argument("--out", default=DEFAULT_CONFIG_FULL)
    w.add_argument("--cell-length", type=float, default=50.0)
    w.add_argument("--time-step", type=float, default=None,
                   help="macro time step in s (default: each day's 1-mile config value, 1.0); "
                        "must divide the time window evenly")
    b = sub.add_parser("build", help="build the dataset for each config")
    b.add_argument("--configs", nargs="+", default=None, help="default: every config_full/*.json")
    b.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    b.add_argument("--workers", type=int, default=2, help="preprocessing processes")
    b.add_argument("--limit-records", type=int, default=None, help="testing: only the first N trajectories")
    args = p.parse_args()

    if args.command == "write-configs":
        write_config_files(args.source, args.out, args.cell_length, args.time_step)
        return
    configs = args.configs or sorted(glob.glob(os.path.join(DEFAULT_CONFIG_FULL, "*.json")))
    for config_path in configs:
        I24SimulationDataFull(config_path).build(args.stages, workers=args.workers, limit_records=args.limit_records)


if __name__ == "__main__":
    main()
