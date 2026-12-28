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
2. ``download`` (live-database days only, i.e. configs with a
   ``storage_locations.mongodb`` block): the day's MongoDB collection ->
   ``<preprocessing_data>/trajectories.parquet`` (as mongodb_data/download_test.py).
   Needs the connection string in $I24_MONGODB_URI; skipped when the file
   exists (``--redownload``). Configs come from ``new-day`` (config_full/2026/).
   ``preprocess``: raw I-24 MOTION JSON (INCEPTION) or that parquet -> per-road
   trajectory parquet parts in ``<preprocessing_data>/road_data/`` (replaces
   process_i24_motion_data.py). Records are streamed, never loaded whole.
3. ``micro``: the parts, cut to the time window and road extents, sorted.
4. ``macro_raw``: Edie boxes (one network cell x ``time_step``) per lane, in one
   DuckDB query per road (replaces I24MotionMacro.create_raw_macro_data).
5. ``macro``: ASM smoothing per contiguous lane segment, written as macro.parquet.
6. ``macro_metanet``: lane-collapsed macro data.
7. ``exit_probability``: per off-ramp, the share of the mainline flow before its
   gore that exits. Default (``--exit-method mainline``): from the mainline ASM
   balance across the gore (macro.parquet; run after ``macro``). ``--exit-method ids``
   (the original): distinct vehicles exiting (seen on the ramp or in an exit-only lane
   there) over those at the station before the gore, from micro.parquet; under-counts
   exits on fragmented live tracks. Written as ``exit_probability`` on the ramp's cells in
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
10. ``macro_corrected`` (optional, only when named; needs ``--correction <table.json>``
   from ``density_correction_full.py estimate``): a DERIVED day with the mainline
   densities corrected for undercounting, rho x g(v) x c[station] (speeds unchanged),
   fitted from vehicle conservation alone (see density_correction_full.py). Writes
   ``<simulation_dataset>_dc/`` -- corrected macro.parquet, copies of network.json and
   network_metanet.json with the exit probabilities re-estimated from the corrected
   flows, relative symlinks to micro.parquet and the meta files (macro_metanet and the
   segment files are not carried over: they would be uncorrected) -- and the derived
   config ``<config>_dc.json`` next to the original, so ``--days <day>_dc`` in the lanes
   calibrator uses it (its mainline ramp demand then also comes from the corrected
   field). Building a derived config re-runs only exit_probability; rebuild it from the
   original config's macro_corrected stage.
11. ``metanet_lanes`` (optional, only when named; hours per day and road): the day's own
   per-lane METANET calibration, cb114's recipe (METANET_LANES_FLAGS) run by
   sim_calibration_metanet_lanes_full_forward.py on that day alone, for the roads in
   ``--metanet-roads`` (default 2). Runs on the density-corrected day: given the original
   config it uses ``<config>_dc.json`` (run macro_corrected first). Writes into
   ``<simulation_dataset>_dc/``: the calibrator's run folder ``metanet_lanes/`` (checkpoints,
   result JSON, ``road<R>.log``), the final parameters ``metanet_lanes_road<R>.json`` (its
   checkpoints/road<R>/best.json, the format the demos' result_files and --metanet-road2 take)
   and ``metanet_lanes_road<R>_meta.json`` (command, recipe, parameter bounds, run time). A road
   with a result or a started run is skipped; ``--recalibrate`` deletes its run and starts over.
   After the fit the result is evaluated (sim_evaluation_metanet_lanes_full.py, free run over the
   calibration window) on its own day and on every other ``*_dc`` day next to its config:
   ``metanet_lanes_road<R>_eval.json`` + ``metanet_lanes/road<R>_eval.log``, the per-day free-running
   eq. 5 also in the sidecar. A skipped road with a result but no evaluation is evaluated.
   metanet_calibration.sh launches this stage for several days at once.

How trajectory samples are mapped onto the network
---------------------------------------------------
* Longitudinal: x/5280 is a mile marker. The surveyed mile posts
  (auxiliary_information/mile_marker_layer.csv) place it on the median; that
  point is projected onto the mainline road's left (median) border, which is
  what the network's s is measured along. Precomputed as a dense MM -> s table.
  The old pipeline's linear MM*5280 ft is off by up to 150 m along this corridor.
  The live database (2026 data) has a different x origin; its x is shifted by
  LIVE_DB_X_OFFSET_FT (300,952 ft = 57 mi - 8 ft) into this frame first.
  Its y frame is INCEPTION's.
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
  so they survive changes to the network geometry. Besides westbound's no-sample
  stretch they cover camera hand-off gaps, where broken tracks leave the raw Edie
  boxes 15-50% short (write_configs has the list and how it was found).

Usage::

    python simulation_dataset_full.py write-configs        # config/*.json -> config_full/*.json
    python simulation_dataset_full.py write-configs --cell-length 50 --time-step 2.0
    python simulation_dataset_full.py build                # every config_full/*.json, all stages
    python simulation_dataset_full.py build --configs config_full/2022-11-30.json --stages macro_raw macro

    # live database (2026 data); export I24_MONGODB_URI first
    python simulation_dataset_full.py new-day 2026-12-08                 # -> config_full/2026/2026-12-08.json
    python simulation_dataset_full.py build --configs config_full/2026/2026-12-08.json

    # density-corrected derived days (stage 10): fit the table once, then derive each day
    python density_correction_full.py estimate --days 2026-12-02 2026-12-03 2026-12-04 2026-12-07 2026-12-08 \\
        --roads 2 --out config_full/2026/density_correction.json
    python simulation_dataset_full.py build --configs config_full/2026/2026-12-02.json \\
        --stages macro_corrected --correction config_full/2026/density_correction.json
    # -> config_full/2026/2026-12-02_dc.json; calibrate with --days 2026-12-02_dc ...

    # the day's per-lane METANET calibration (stage 11, ~8 h per road) -> simulation_dataset_full/2026/
    # 2026-12-02_dc/metanet_lanes_road2.json; one process per day runs the days in parallel
    python simulation_dataset_full.py build --configs config_full/2026/2026-12-02_dc.json --stages metanet_lanes
    # or, every live _dc day at once (one background build per day): ./metanet_calibration.sh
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
STAGES = ["network", "network_metanet", "download", "preprocess", "micro", "macro_raw", "macro", "macro_metanet",
          "exit_probability", "network_metanet_segments", "macro_metanet_segments"]
# Stages that only run when named (--stages), never by default: macro_corrected needs --correction.
# OPTIONAL_STAGES = ["macro_corrected"]
# metanet_lanes (stage 11) takes hours per day and road.
OPTIONAL_STAGES = ["macro_corrected", "metanet_lanes"]
# A derived (density-corrected) dataset only re-runs these; everything else comes from its original config.
# DERIVED_STAGES = {"exit_probability"}
DERIVED_STAGES = {"exit_probability", "metanet_lanes"}
# --- Stage 11, metanet_lanes: the per-lane METANET calibration of one day, stored in its dataset --- #
METANET_LANES_CALIBRATOR = os.path.join(HERE, "sim_calibration_metanet_lanes_full_forward.py")
# cb114's recipe (run_data/lanes_eq5_noshared_road2_lr0.01_it30000_live_rampmainline_exitml_bptt15_block4_
# codebounds114, 2026-12-02_dc, ~7.7 h): 06:25-08:55 (live time_origin 05:30), origin queues, ramp demand from
# the mainline, 10 x 15-minute windows, 15-min truncated BPTT, Adam lr 0.0025 for 200k steps, eq. (5) loss,
# divergence recovery at 1000 x the stage's best -- all from its result JSON. Not recorded there and taken
# from its sibling runs (cb67 etc.): no spike skipping, cosine decay to 0.1 x lr, no early stop. The parameter
# BOUNDS are not flags: they are metanet_lanes_core.BOUNDS (formerly sim_calibration_metanet_full.BOUNDS) plus
# the lanes calibrator's rho_max (110-150), as they stand when the stage runs (cb114's: tau 5-60 s, eta 5-90,
# kappa 1-100, v_f 80-130, rho_c 15-40, alpha 1-3); the stage records them in the sidecar.
# METANET_LANES_FLAGS = [... "--block-cells", "1", "--loss", "original", "--backend", "jax", "--threads", "1"]
# (--loss removed from the calibrator in the 2026-12-28 refactor: eq. 5 is its only loss)
METANET_LANES_FLAGS = ["--offset", "3300", "--hours", "2.5", "--origin-queue", "--ramp-demand", "mainline",
                       "--window-minutes", "15", "--bptt-minutes", "15", "--lr", "0.0025", "--iters", "200000",
                       "--lr-min-frac", "0.1", "--spike-factor", "0", "--patience", "0", "--diverge-factor", "1000",
                       "--block-cells", "1", "--backend", "jax", "--threads", "1"]
METANET_LANES_DIR = "metanet_lanes"                          # the calibrator's run folder inside the dataset
METANET_LANES_RESULT = "metanet_lanes_road{road}.json"       # the final parameters (checkpoints/road<R>/best.json)
#   (read back by metanet_lanes_core.day_metanet_result, which repeats this name: keep the two equal)
METANET_LANES_SIDECAR = "metanet_lanes_road{road}_meta.json"  # how they were made
# After each fit the stage runs the evaluator on the result (free run over the calibration window, as calibrated:
# origin queues and ramp demand from the result) for the day itself and every other density-corrected day next
# to its config (held-out); ~3 s per day. Its full report is metanet_lanes_road<R>_eval.json, its log
# metanet_lanes/road<R>_eval.log, and the sidecar gets the per-day free-running eq. 5. A road with a result but
# no evaluation (e.g. one fitted before the evaluation was added) is evaluated when the stage runs again.
METANET_LANES_EVALUATOR = os.path.join(HERE, "sim_evaluation_metanet_lanes_full.py")
METANET_LANES_EVAL = "metanet_lanes_road{road}_eval.json"
DERIVED_SUFFIX = "_dc"
# exit_probability --exit-method mainline: above this share of clipped (negative) 1-min balances the gore's
# ASM is not trusted and the ramp keeps the ids ratio
EXIT_MAINLINE_MAX_CLIPPED = 0.25
# Network METANET segment grid (metanet_segments_full.py), used when a config has no
# "metanet_segments" block (configs written before it).
# DEFAULT_METANET_SEGMENTS = {"segment_length": 200.0, "time_step": 5.0}
import metanet_segments_full as _msf  # noqa: E402  (its DEFAULT_* constants are the single source)
DEFAULT_METANET_SEGMENTS = {"segment_length": _msf.DEFAULT_SEGMENT_LENGTH, "time_step": _msf.DEFAULT_TIME_STEP}

DEFAULT_CONFIG_SOURCE = os.path.join(HERE, "config")
DEFAULT_CONFIG_FULL = os.path.join(HERE, "config_full")
FLUID_GENERATOR = os.path.join(SUMO_FULL, "build_i24_full_fluid_network.py")

# --- Live I-24 MOTION database (2026 data) --- #
DEFAULT_CONFIG_FULL_2026 = os.path.join(DEFAULT_CONFIG_FULL, "2026")
DEFAULT_TEMPLATE_2026 = os.path.join(DEFAULT_CONFIG_FULL_2026, "template.json")
# Connection string (it holds the password, so it is never written to a file here):
#   export I24_MONGODB_URI='mongodb://<user>:<password>@<host>/?directConnection=true'
MONGODB_URI_ENV = "I24_MONGODB_URI"
LOCAL_TZ = "America/Chicago"
# File the download stage writes into the day's preprocessing folder.
TRAJECTORIES_PARQUET = "trajectories.parquet"
# The live database's x has a different origin than INCEPTION's (where x/5280 is the
# mile marker); y is unchanged. x_old = x_new + 300,952 ft (57 mi - 8 ft, exact). x
# increases eastbound in both frames. (A first estimate, from aligning the ramp/auxiliary
# lane profile along x against an INCEPTION sample, gave 57 mi +- a few hundred ft.)
# A config can override it with storage_locations.mongodb.x_offset_ft.
LIVE_DB_X_OFFSET_FT = 56.9984848485 * MILE_FT
MONGODB_DOWNLOAD_BATCH = 50_000
# Run catalogue (database, collection) mapping a day to its trajectories collection,
# and the processing batch whose runs are used (see find_day_collection).
MONGODB_CATALOG = ("batch_config", "batch1")
MONGODB_BATCH = "new_sys_9node_exclude_vn7"
MONGODB_FIELDS = ("coarse_vehicle_class", "direction", "first_timestamp", "last_timestamp", "timestamp",
                  "height", "length", "width", "starting_x", "ending_x", "x_position", "y_position")


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
def write_config_files(source_folder: str = DEFAULT_CONFIG_SOURCE, out_folder: str = DEFAULT_CONFIG_FULL,
                       cell_length: float = 50.0, time_step: Optional[float] = None, mvt_outages: Optional[bool] = True) -> None:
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
        # road_data["2"]["outage_locations_mm"] = [[61.20, 61.25]]
        # Camera hand-off gaps (claude_debug_junk_folder/handoff_dip_scan.py, all 10 days,
        # 06:20-09:50): 100 m cells whose raw Edie flow dips 15-50% below BOTH neighbouring
        # stretches on >= 4 days (traffic is conserved, so a local dip is a measurement
        # hole: tracks break before the cell and resume after it, leaving few samples
        # inside), at the same mile markers in both directions. Unmarked, ASM averages
        # each hole into ~500 m of neighbours and the calibration sees a road that loses
        # and regains ~10% of its vehicles (westbound's entrance: B's growing origin
        # queue). Marked as outages, ASM fills them from their neighbours instead.
        # Westbound 61.14-61.29 widens the old 61.20-61.25, which missed the worst cell
        # (52% low on all 10 days).
        # road_data["2"]["outage_locations_mm"] = [[62.28, 62.48], [61.14, 61.29], [60.85, 60.95],
        #                                          [60.05, 60.13], [59.75, 59.83]]
        # Westbound's entrance gap starts upstream of its flagged cells: trajectory crossings
        # are already short at 300-500 m, and with [62.28, 62.48] a ~5.5% flow deficit stayed
        # at segments 3-5 (entrance_flow_balance.py). Widened upstream to 300 m (MM 62.60).
        if mvt_outages:
            road_data["2"]["outage_locations_mm"] = [[62.28, 62.60], [61.14, 61.29], [60.85, 60.95],
                                                    [60.05, 60.13], [59.75, 59.83]]
            road_data["1"]["outage_locations_mm"] = [[62.35, 62.48], [61.63, 61.72], [61.22, 61.30],
                                                    [60.78, 61.04]]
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


def _mongo_client():
    from pymongo import MongoClient
    uri = os.environ.get(MONGODB_URI_ENV)
    if not uri:
        raise SystemExit(f"set {MONGODB_URI_ENV} to the I-24 MOTION MongoDB connection string "
                         f"(mongodb://<user>:<password>@<host>/?directConnection=true)")
    return MongoClient(uri, serverSelectionTimeoutMS=5000)


def find_day_collection(day: str, database: str = "trajectories", batch: str = MONGODB_BATCH) -> str:
    """The ``database`` collection holding ``day`` (YYYY-MM-DD).

    The run catalogue is MONGODB_CATALOG (database, collection): one record per
    processing run, with ``batch``, ``start_time`` and ``end_time`` (epoch s). The
    record of the ``batch`` run whose start and end both fall on ``day`` (local
    time) has an ``_id`` that is the name of that day's collection in ``database``.
    Exactly one such record must exist; otherwise pass the collection explicitly.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    tz = ZoneInfo(LOCAL_TZ)

    def local_day(t) -> str:
        return datetime.fromtimestamp(float(t), tz).date().isoformat()

    catalog_db, catalog_coll = MONGODB_CATALOG
    with _mongo_client() as client:
        runs = client[catalog_db][catalog_coll].find({"batch": batch}, {"_id": 1, "start_time": 1, "end_time": 1})
        matches = sorted(str(r["_id"]) for r in runs
                         if r.get("start_time") is not None and r.get("end_time") is not None
                         and local_day(r["start_time"]) == day and local_day(r["end_time"]) == day)
        if len(matches) == 1 and matches[0] not in client[database].list_collection_names():
            raise SystemExit(f"{catalog_db}.{catalog_coll} names {matches[0]} for {day}, "
                             f"but {database} has no such collection")
    if len(matches) != 1:
        raise SystemExit(f"{catalog_db}.{catalog_coll}: {len(matches)} '{batch}' runs on {day} ({matches}); "
                         f"pass --collection")
    return matches[0]


def write_day_config(day: str, collection: Optional[str] = None, template_path: str = DEFAULT_TEMPLATE_2026,
                     out_folder: str = DEFAULT_CONFIG_FULL_2026, force: bool = False) -> str:
    """config_full/2026/template.json -> <out_folder>/<day>.json for one live-database day.

    Copies the template and changes only what is per day: every time_origin moves
    to ``day`` at the template's local time of day (DST-safe), the MongoDB
    collection (looked up from the day when not given), and the storage folders
    (``preprocessing_data_full/<year>/<day>/``, ``simulation_dataset_full/<year>/<day>/``).
    The template's ``source_data`` is dropped: with a ``storage_locations.mongodb``
    block the preprocess stage reads the download stage's parquet instead.
    """
    from datetime import date, datetime, time as dtime
    from zoneinfo import ZoneInfo
    out = os.path.join(out_folder, f"{day}.json")
    if os.path.exists(out) and not force:
        raise SystemExit(f"{out} exists; pass --force to overwrite it")
    with open(template_path) as h:
        config = json.load(h)
    if "mongodb" not in config.get("storage_locations", {}):
        raise SystemExit(f"{template_path} has no storage_locations.mongodb block")
    tz = ZoneInfo(LOCAL_TZ)
    t_local = datetime.fromtimestamp(config["time_origin"], tz)
    start = datetime.combine(date.fromisoformat(day), dtime(t_local.hour, t_local.minute, t_local.second), tz)
    t0 = float(start.timestamp())
    config["time_origin"] = t0
    for r in config["road_data"].values():
        r["time_origin"] = t0
    mongodb = config["storage_locations"]["mongodb"]
    mongodb["collection_name"] = collection or find_day_collection(day, mongodb["database"],
                                                                   mongodb.get("batch", MONGODB_BATCH))
    year = day[:4]
    config["storage_locations"]["preprocessing_data"] = f"preprocessing_data_full/{year}/{day}/"
    config["storage_locations"]["simulation_dataset"] = f"simulation_dataset_full/{year}/{day}/"
    config.pop("source_data", None)
    os.makedirs(out_folder, exist_ok=True)
    with open(out, "w") as h:
        json.dump(config, h, indent=4)
    print(f"wrote {out}: {start.isoformat()} + {config['time_length']:.0f} s, "
          f"collection {mongodb['collection_name']}")
    return out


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
class _RoadPartWriter:
    """Buffers trajectory samples (x, y in the INCEPTION frame, feet), classifies
    them onto the network and appends them to per-road parquet parts
    ``road<rid>_part<part>.parquet``. Shared by both preprocessing workers."""
    COLUMNS = ("time", "x", "y", "id", "class", "length", "width", "height")

    def __init__(self, geom: "CorridorGeometry", out_dir: str, part: int, flush_points: int):
        self.geom, self.out_dir, self.part, self.flush_points = geom, out_dir, part, flush_points
        self.writers = {}
        self.buf = {k: [] for k in self.COLUMNS}
        self.n_buf = 0
        self.stats = {"records": 0, "samples": 0, "kept": 0}

    def add(self, n: int, **cols):
        for k in self.COLUMNS:
            self.buf[k].append(cols[k])
        self.n_buf += n
        if self.n_buf >= self.flush_points:
            self.flush()

    def flush(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.n_buf:
            return
        geom = self.geom
        cols = {k: np.concatenate(v) for k, v in self.buf.items()}
        road, s, lane, t = geom.classify(cols["x"], cols["y"])
        keep = road >= 0
        self.stats["kept"] += int(keep.sum())
        for r_idx in np.unique(road[keep]):
            m = road == r_idx
            rid = geom.road_ids[int(r_idx)]
            table = pa.table({
                "time": cols["time"][m], "length": cols["length"][m], "width": cols["width"][m],
                "height": cols["height"][m], "class": cols["class"][m], "id": cols["id"][m],
                "s": s[m], "t": t[m], "lane": lane[m],
                "road_id": pa.DictionaryArray.from_arrays(pa.array(np.zeros(int(m.sum()), dtype=np.int32)), pa.array([rid])),
            })
            if rid not in self.writers:
                self.writers[rid] = pq.ParquetWriter(
                    os.path.join(self.out_dir, f"road{rid}_part{self.part}.parquet"), table.schema, compression="zstd")
            self.writers[rid].write_table(table)
        for v in self.buf.values():
            v.clear()
        self.n_buf = 0

    def close(self) -> dict:
        self.flush()
        for w in self.writers.values():
            w.close()
        return self.stats


def _preprocess_worker(job):
    """Raw INCEPTION day file (one JSON array) -> per-road parts."""
    (raw_path, offsets, size, first, last, geometry_args, out_dir, part, flush_points) = job
    out = _RoadPartWriter(CorridorGeometry(*geometry_args), out_dir, part, flush_points)
    with open(raw_path, "rb") as fh:
        for i in range(first, last):
            rec = read_record(fh, offsets[i], offsets[i + 1] if i + 1 < len(offsets) else size)
            x = np.asarray(rec["x_position"], dtype=np.float64)
            n = len(x)
            out.stats["records"] += 1
            out.stats["samples"] += n
            if not n:
                continue
            out.add(n,
                    time=np.asarray(rec["timestamp"], dtype=np.float64),
                    x=x,
                    y=np.asarray(rec["y_position"], dtype=np.float64),
                    # Same running id as process_i24_motion_data.py: 1-based record index in the day file.
                    id=np.full(n, i + 1, dtype=np.int64),
                    **{"class": np.full(n, int(rec["coarse_vehicle_class"]), dtype=np.int64)},
                    length=np.full(n, float(rec["length"])),
                    width=np.full(n, float(rec["width"])),
                    height=np.full(n, float(rec["height"])))
    return out.close()


def _per_row_median(lists) -> np.ndarray:
    """Median of each row of a pyarrow list column (NaN for empty or null rows)."""
    import pyarrow.compute as pc
    lens = pc.fill_null(pc.list_value_length(lists), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = pc.list_flatten(lists).to_numpy(zero_copy_only=False).astype(np.float64)
    out = np.full(len(lens), np.nan)
    for k, chunk in enumerate(np.split(flat, np.cumsum(lens)[:-1])):
        if len(chunk):
            out[k] = np.median(chunk)
    return out


def _preprocess_parquet_worker(job):
    """Live-database day parquet (download stage) -> per-road parts.

    Differences from the INCEPTION records, handled here so classify() sees the
    INCEPTION frame:
    * x has a different origin: ``x_offset_ft`` is added (see LIVE_DB_X_OFFSET_FT).
      y is unchanged (EB negative, WB positive, |y| < 12 ft undefined).
    * length/width/height are per-sample lists, not one value per vehicle; each
      vehicle gets the median of its own samples so it keeps one size, as before.
    * The id is the 1-based row index in the parquet (rows are in download order),
      the counterpart of the record index used for the JSON files.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    (pq_path, row_groups, row_starts, x_offset_ft, geometry_args, out_dir, part, flush_points) = job
    out = _RoadPartWriter(CorridorGeometry(*geometry_args), out_dir, part, flush_points)
    pf = pq.ParquetFile(pq_path)
    cols = ["coarse_vehicle_class", "timestamp", "x_position", "y_position", "length", "width", "height"]

    def flat(col):
        return pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.float64)

    for g, row0 in zip(row_groups, row_starts):
        tbl = pf.read_row_group(g, columns=cols)
        lens = pc.fill_null(pc.list_value_length(tbl["x_position"]), 0).to_numpy(zero_copy_only=False).astype(np.int64)
        for c in ("timestamp", "y_position"):
            other = pc.fill_null(pc.list_value_length(tbl[c]), 0).to_numpy(zero_copy_only=False)
            if not np.array_equal(other, lens):
                raise ValueError(f"{pq_path} row group {g}: {c} and x_position lengths differ")
        out.stats["records"] += tbl.num_rows
        out.stats["samples"] += int(lens.sum())
        ids = row0 + 1 + np.arange(tbl.num_rows, dtype=np.int64)
        n = int(lens.sum())
        if not n:
            continue
        out.add(n,
                time=flat(tbl["timestamp"]),
                x=flat(tbl["x_position"]) + x_offset_ft,
                y=flat(tbl["y_position"]),
                id=np.repeat(ids, lens),
                **{"class": np.repeat(tbl["coarse_vehicle_class"].to_numpy(zero_copy_only=False).astype(np.int64),
                                      lens)},
                length=np.repeat(_per_row_median(tbl["length"]), lens),
                width=np.repeat(_per_row_median(tbl["width"]), lens),
                height=np.repeat(_per_row_median(tbl["height"]), lens))
    return out.close()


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
        # Live-database days: the download stage writes the day's trajectories here and
        # the preprocess stage reads them instead of config["source_data"].
        self.mongodb = self.config["storage_locations"].get("mongodb")
        self.trajectories_path = os.path.join(self.preprocessing_path, TRAJECTORIES_PARQUET)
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
    # ---------------- 2a. download (live database) ---------------- #
    def download_trajectories(self, redownload: bool = False, limit_records: Optional[int] = None):
        """MongoDB collection -> <preprocessing_data>/trajectories.parquet, as in
        mongodb_data/download_test.py: server-side projection, explicit schema,
        streamed in batches. Skipped when the file exists (``--redownload`` to force)
        and for configs without a storage_locations.mongodb block. Written to a
        temporary name first, so an interrupted download is never mistaken for a
        complete one."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.mongodb:
            print("no storage_locations.mongodb in the config: nothing to download", flush=True)
            return
        if os.path.exists(self.trajectories_path) and not redownload:
            print(f"{self.trajectories_path} exists; skipping (--redownload to fetch it again)", flush=True)
            return
        list_f64 = pa.list_(pa.float64())
        schema = pa.schema([("_id", pa.string()), ("coarse_vehicle_class", pa.int32()), ("direction", pa.int32()),
                            ("first_timestamp", pa.float64()), ("last_timestamp", pa.float64()),
                            ("timestamp", list_f64), ("height", list_f64), ("length", list_f64),
                            ("width", list_f64), ("starting_x", pa.float64()), ("ending_x", pa.float64()),
                            ("x_position", list_f64), ("y_position", list_f64)])
        os.makedirs(self.preprocessing_path, exist_ok=True)
        tmp = self.trajectories_path + ".part"
        db, coll = self.mongodb["database"], self.mongodb["collection_name"]
        total = 0
        with _mongo_client() as client:
            cursor = client[db][coll].find({}, {"_id": 1, **{k: 1 for k in MONGODB_FIELDS}}) \
                .batch_size(MONGODB_DOWNLOAD_BATCH)
            if limit_records is not None:
                cursor = cursor.limit(limit_records)
            writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            batch = []
            try:
                for doc in cursor:
                    batch.append({"_id": str(doc["_id"]), **{k: doc.get(k) for k in MONGODB_FIELDS}})
                    if len(batch) >= MONGODB_DOWNLOAD_BATCH:
                        writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                        total += len(batch)
                        batch.clear()
                        print(f"  {db}.{coll}: {total:,} trajectories ...", flush=True)
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    total += len(batch)
            finally:
                writer.close()
        os.replace(tmp, self.trajectories_path)
        print(f"downloaded {total:,} trajectories from {db}.{coll} -> {self.trajectories_path}", flush=True)

    # ---------------- 2b. preprocess ---------------- #
    def _geometry_args(self) -> tuple:
        net = self.config["network"]
        return (self.network_path, self.network_meta_path, self._abs(net["sumo_net"]),
                self._abs(net["sumo_meta"]), self._abs(net["mile_markers"]))

    def preprocess_trajectories(self, workers: int = 2, limit_records: Optional[int] = None,
                                flush_points: int = 4_000_000):
        for old in self._parts():
            os.remove(old)
        if self.mongodb:
            return self._preprocess_parquet(workers, limit_records, flush_points)
        raw_path = self._abs(self.config["source_data"])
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

    def _preprocess_parquet(self, workers: int, limit_records: Optional[int], flush_points: int):
        """Live-database days: the download stage's parquet -> per-road parts. Row
        groups are dealt round-robin to the workers; ``limit_records`` (testing)
        keeps whole row groups until it is reached."""
        import pyarrow.parquet as pq
        if not os.path.exists(self.trajectories_path):
            raise SystemExit(f"{self.trajectories_path} missing: run the download stage first")
        md = pq.ParquetFile(self.trajectories_path).metadata
        sizes = [md.row_group(g).num_rows for g in range(md.num_row_groups)]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        groups = list(range(len(sizes)))
        if limit_records is not None:
            groups = [g for g in groups if starts[g] < limit_records]
        x_offset = LIVE_DB_X_OFFSET_FT if self.mongodb.get("new_coordinate_system", True) else 0.0
        x_offset = float(self.mongodb.get("x_offset_ft", x_offset))
        print(f"preprocessing {self.trajectories_path}: {len(groups)} row groups, x offset {x_offset:.0f} ft "
              f"(MM = (x + offset) / {MILE_FT:.0f})", flush=True)
        workers = max(1, min(workers, len(groups)))
        jobs = [(self.trajectories_path, groups[k::workers], [int(starts[g]) for g in groups[k::workers]], x_offset,
                 self._geometry_args(), self.road_data_path, k, flush_points) for k in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_preprocess_parquet_worker, jobs))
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
    # def estimate_exit_probabilities(self) -> Dict[str, float]:   (now estimate_exit_probabilities_ids)
    def estimate_exit_probabilities(self, method: str = "mainline") -> Dict[str, float]:
        """beta per off-ramp, written as ``exit_probability`` on every cell of the ramp in
        network.json and network_metanet.json (see estimate_exit_probabilities_ids).

        method "mainline" (default): from the mainline ASM field (macro.parquet), as
        metanet_segments_full.ramp_counts_mainline measures the ramp:

            beta = mean exit flow Q(s_g - d) - Q(s_g + d) - dN/dt  /  mean Q(s_g - d)

        over the whole dataset window, s_g the gore, d <= 150 m (shorter near another
        junction). The distinct-id ratio ("ids", the original) under-counts exits on
        fragmented tracks: on the live 2026 days it gave wb_off_1138588478 ~3-4x too few
        exits, and the model was fed 550-1,700 veh/h more than the mainline carries
        (claude_debug_junk_folder/asm_check/road_demand_check.py). A ramp the mainline
        balance can't measure (no cells at s_g +- d, ramp at a boundary) falls back to ids.

        method "ids": the original distinct-id ratio (estimate_exit_probabilities_ids)."""
        if method == "ids":
            return self.estimate_exit_probabilities_ids()
        if method != "mainline":
            raise ValueError(f"exit-probability method {method!r}: expected mainline or ids")
        with open(self.network_meta_path) as h:
            side = json.load(h)
        offs = [rid for rid, r in side["roads"].items() if r["kind"] == "off_ramp" and "boundary" not in r]
        ids_betas = self.estimate_exit_probabilities_ids(write=False)
        t0 = float(self.config["time_origin"])
        block = 60.0
        n_blocks = max(1, int(float(self.config["time_length"]) // block))
        betas: Dict[str, float] = {}
        for rid in offs:
            info: Dict[str, dict] = {}
            try:
                _msf.ramp_counts_mainline(self.simulation_path, {rid: {"kind": "off"}}, t0, n_blocks, block, info=info)
            except ValueError as e:
                if rid in ids_betas:
                    betas[rid] = ids_betas[rid]
                    print(f"  {rid}: mainline balance unavailable ({e}); ids exit_probability {betas[rid]:.4f}",
                          flush=True)
                continue
            i = info[rid]
            if i["up_flow_veh_per_h"] <= 1e-6:
                print(f"  {rid}: no mainline flow upstream of the gore; exit_probability left unset", flush=True)
                continue
            # a balance that goes negative in many windows is an ASM artefact at the gore (camera gap), not
            # a measurement: 2026-12-02 eb_off_1016548859 100% (-> 0.0), wb_off_19442635 40% (-> 0.065)
            if i["negative_share"] > EXIT_MAINLINE_MAX_CLIPPED and rid in ids_betas:
                betas[rid] = ids_betas[rid]
                print(f"  {rid}: mainline balance clipped in {100 * i['negative_share']:.0f}% of windows "
                      f"(> {100 * EXIT_MAINLINE_MAX_CLIPPED:.0f}%), unreliable; ids exit_probability "
                      f"{betas[rid]:.4f} (mainline would give "
                      f"{i['mean_veh_per_h'] / i['up_flow_veh_per_h']:.4f})", flush=True)
                continue
            betas[rid] = round(min(1.0, i["mean_veh_per_h"] / i["up_flow_veh_per_h"]), 6)
            print(f"  {rid}: mainline balance {i['mean_veh_per_h']:.0f} veh/h exiting of {i['up_flow_veh_per_h']:.0f} "
                  f"(road {i['road']}, gore s {i['junction_s']:.0f}, d {i['offset_m']:.0f} m, "
                  f"{100 * i['negative_share']:.0f}% of windows clipped) -> exit_probability {betas[rid]:.4f} "
                  f"(ids {ids_betas.get(rid, float('nan')):.4f})", flush=True)
        self._write_exit_probabilities(betas)
        return betas

    def _write_exit_probabilities(self, betas: Dict[str, float]) -> None:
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

    # def estimate_exit_probabilities(self) -> Dict[str, float]:
    def estimate_exit_probabilities_ids(self, write: bool = True) -> Dict[str, float]:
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

        # for path in (self.network_path, self.network_metanet_path):
        #     if not os.path.exists(path):
        #         continue
        #     with open(path) as h:
        #         data = json.load(h)
        #     for rid, b in betas.items():
        #         for c in data["roads"][rid]["cells"].values():
        #             c["exit_probability"] = b
        #     with open(path, "w") as h:
        #         json.dump(data, h, indent=2)
        #     print(f"wrote exit probabilities into {path}", flush=True)
        if write:
            self._write_exit_probabilities(betas)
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

    # ---------------- 10. density-corrected derived dataset ---------------- #
    def create_density_corrected_dataset(self, correction_path: str, exit_method: str = "mainline") -> str:
        """Derived day <config>_dc.json / <simulation_dataset>_dc/ with the mainline densities of
        macro.parquet corrected by the table (density_correction_full.apply_to_macro); see stage 10 in the
        module docstring. Returns the derived config's path."""
        import shutil

        import pandas as pd

        import density_correction_full as dcf

        if self.config.get("derived_from"):
            raise SystemExit(f"{self.config_path} is already a derived dataset")
        with open(correction_path) as h:
            table = json.load(h)
        src = self.simulation_path.rstrip(os.sep)
        dst = src + DERIVED_SUFFIX
        os.makedirs(dst, exist_ok=True)
        df = pd.read_parquet(self.macro_final_path)
        self._write_macro(os.path.join(dst, "macro.parquet"), [dcf.apply_to_macro(df, table)])
        for name in ("network.json", "network_metanet.json"):         # rewritten by exit_probability below
            if os.path.exists(os.path.join(src, name)):
                shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
        for name in ("network_meta.json", "network_metanet_meta.json", "micro.parquet"):
            link = os.path.join(dst, name)
            if os.path.lexists(link):
                os.remove(link)
            if os.path.exists(os.path.join(src, name)):
                os.symlink(os.path.relpath(os.path.join(src, name), dst), link)
        cfg = json.loads(json.dumps(self.config))
        rel_src = self.config["storage_locations"]["simulation_dataset"]
        cfg["storage_locations"]["simulation_dataset"] = rel_src.rstrip("/") + DERIVED_SUFFIX + "/"
        cfg["storage_locations"].pop("mongodb", None)                 # never downloaded into
        cfg["derived_from"] = {"config": os.path.relpath(self.config_path, HERE),
                               "density_correction": os.path.relpath(os.path.abspath(correction_path), HERE),
                               "correction_days": table.get("days"),
                               # "roads": {r: {"g": t["g"], "knots_kmh": t["knots_kmh"]}
                               #           for r, t in table["roads"].items()}}
                               "roads": {r: {"g": t["g"], "knots_kmh": t["knots_kmh"],
                                             "rho_jam_veh_per_m": ((t.get("jam") or {}).get("rho_jam_veh_per_m")
                                                                   if table.get("jam_cap", True) else None)}
                                         for r, t in table["roads"].items()}}
        out_cfg = os.path.splitext(self.config_path)[0] + DERIVED_SUFFIX + ".json"
        with open(out_cfg, "w") as h:
            json.dump(cfg, h, indent=2)
        print(f"wrote {out_cfg} -> {dst}", flush=True)
        I24SimulationDataFull(out_cfg).estimate_exit_probabilities(exit_method)
        return out_cfg

    # ---------------- 11. per-lane METANET calibration of the day ---------------- #
    def calibrate_metanet_lanes(self, roads: List[str], recalibrate: bool = False, workers: int = 1) -> None:
        """The day's own per-lane METANET calibration (sim_calibration_metanet_lanes_full_forward.py with
        METANET_LANES_FLAGS, this day only), stored in its density-corrected dataset: the run in
        <dataset>_dc/metanet_lanes/ and the final parameters (the run's checkpoints/road<R>/best.json) as
        metanet_lanes_road<R>.json, with metanet_lanes_road<R>_meta.json saying how they were made. Given
        an original config, works on its <config>_dc.json. A road that already has its result, or a
        started run, is left alone unless ``recalibrate``."""
        import shutil
        import time

        if not self.config.get("derived_from"):
            dc = os.path.splitext(self.config_path)[0] + DERIVED_SUFFIX + ".json"
            if not os.path.exists(dc):
                raise SystemExit(f"metanet_lanes: {dc} missing; run the macro_corrected stage of "
                                 f"{self.config_path} first")
            print(f"metanet_lanes: {os.path.basename(self.config_path)} -> {os.path.basename(dc)}", flush=True)
            return I24SimulationDataFull(dc).calibrate_metanet_lanes(roads, recalibrate, workers)
        day = os.path.splitext(os.path.basename(self.config_path))[0]       # e.g. 2026-12-02_dc
        # the calibrator finds its days as config_full/<day>.json or config_full/<year>/<day>.json
        expect = [os.path.join(DEFAULT_CONFIG_FULL, f"{day}.json"), os.path.join(DEFAULT_CONFIG_FULL, day[:4], f"{day}.json")]
        if not any(os.path.exists(p) and os.path.samefile(p, self.config_path) for p in expect):
            raise SystemExit(f"metanet_lanes: the calibrator would not find {self.config_path} as day {day} "
                             f"(looks for {expect})")
        run_dir = os.path.join(self.simulation_path, METANET_LANES_DIR)
        for road in roads:
            result = os.path.join(self.simulation_path, METANET_LANES_RESULT.format(road=road))
            started = os.path.join(run_dir, "checkpoints", f"road{road}")
            if not recalibrate and (os.path.exists(result) or os.path.exists(started)):
                print(f"metanet_lanes: {day} road {road} skipped ({result if os.path.exists(result) else started} "
                      f"exists; --recalibrate to run it again)", flush=True)
                if os.path.exists(result) and not os.path.exists(
                        os.path.join(self.simulation_path, METANET_LANES_EVAL.format(road=road))):
                    self.evaluate_metanet_lanes(day, road)
                continue
            if recalibrate and os.path.exists(started):
                shutil.rmtree(started)          # else the calibrator's best.json would carry the old run's best
            os.makedirs(run_dir, exist_ok=True)
            log = os.path.join(run_dir, f"road{road}.log")
            cmd = [sys.executable, "-u", METANET_LANES_CALIBRATOR, "--days", day, "--roads", str(road),
                   *METANET_LANES_FLAGS, "--day-parallel", str(workers), "--output-dir", run_dir]
            print(f"metanet_lanes: {day} road {road} -> {log} (cb114's recipe, hours)", flush=True)
            t0 = time.time()
            with open(log, "w") as h:
                h.write(" ".join(cmd) + "\n\n")
                h.flush()
                rc = subprocess.call(cmd, cwd=HERE, stdout=h, stderr=subprocess.STDOUT)
            best = os.path.join(started, "best.json")
            if rc != 0 or not os.path.exists(best):
                raise SystemExit(f"metanet_lanes: {day} road {road} failed (exit {rc}); see {log}")
            shutil.copyfile(best, result)
            import sim_calibration_metanet_lanes_full_forward as lanes      # the bounds the run used
            meta = {"day": day, "road": str(road), "result": os.path.basename(result),
                    "source": os.path.relpath(best, HERE), "calibrator": os.path.relpath(METANET_LANES_CALIBRATOR, HERE),
                    "command": [os.path.relpath(c, HERE) if os.path.isabs(c) else c for c in cmd[1:]],
                    "recipe": "cb114 (lanes_eq5_noshared_road2_lr0.01_it30000_live_rampmainline_exitml_bptt15_block4_"
                              "codebounds114)",
                    "bounds": {k: list(v) for k, v in lanes.BOUNDS.items()},
                    "ramp_bounds": {k: list(v) for k, v in lanes.RAMP_BOUNDS.items()},
                    "seconds": round(time.time() - t0, 1),
                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(os.path.join(self.simulation_path, METANET_LANES_SIDECAR.format(road=road)), "w") as h:
                json.dump(meta, h, indent=2)
            print(f"metanet_lanes: wrote {result} ({meta['seconds'] / 3600:.1f} h)", flush=True)
            self.evaluate_metanet_lanes(day, road)

    def evaluate_metanet_lanes(self, day: str, road) -> None:
        """Stage 11's evaluation of metanet_lanes_road<R>.json (sim_evaluation_metanet_lanes_full.py): free run
        over the calibration window on ``day`` and on every other density-corrected day whose config sits next
        to this one (held-out). Writes metanet_lanes_road<R>_eval.json (the evaluator's full report) and
        metanet_lanes/road<R>_eval.log, and adds the per-day free-running eq. 5 to the sidecar. A failure is
        reported, not raised: the calibration itself is already stored."""
        result = os.path.join(self.simulation_path, METANET_LANES_RESULT.format(road=road))
        out = os.path.join(self.simulation_path, METANET_LANES_EVAL.format(road=road))
        cfg_dir = os.path.dirname(os.path.abspath(self.config_path))
        others = sorted(os.path.splitext(f)[0] for f in os.listdir(cfg_dir) if f.endswith(DERIVED_SUFFIX + ".json"))
        days = [day] + [d for d in others if d != day]
        flags = METANET_LANES_FLAGS                       # the calibration window
        window = ["--offset", flags[flags.index("--offset") + 1], "--hours", flags[flags.index("--hours") + 1]]
        cmd = [sys.executable, "-u", METANET_LANES_EVALUATOR, "--results", result, "--days", *days, *window,
               "--threads", "1", "--output", out]
        run_dir = os.path.join(self.simulation_path, METANET_LANES_DIR)
        os.makedirs(run_dir, exist_ok=True)
        log = os.path.join(run_dir, f"road{road}_eval.log")
        print(f"metanet_lanes: evaluating {day} road {road} on {', '.join(days)} -> {log}", flush=True)
        with open(log, "w") as h:
            h.write(" ".join(cmd) + "\n\n")
            h.flush()
            rc = subprocess.call(cmd, cwd=HERE, stdout=h, stderr=subprocess.STDOUT)
        if rc != 0 or not os.path.exists(out):
            print(f"metanet_lanes: evaluation of {day} road {road} failed (exit {rc}); see {log}", flush=True)
            return
        with open(out) as h:
            report = json.load(h)[0]["days"]
        eq5 = {d: report[d]["free_running_eq5"] for d in days}
        sidecar = os.path.join(self.simulation_path, METANET_LANES_SIDECAR.format(road=road))
        if os.path.exists(sidecar):
            with open(sidecar) as h:
                meta = json.load(h)
            meta["evaluation"] = {"file": os.path.basename(out), "command": [os.path.relpath(c, HERE)
                                  if os.path.isabs(c) else c for c in cmd[1:]],
                                  "free_running_eq5": eq5, "calibrated_day": day}
            with open(sidecar, "w") as h:
                json.dump(meta, h, indent=2)
        print(f"metanet_lanes: wrote {out}; free-running eq5 "
              + ", ".join(f"{d} {v:.4f}" + (" (calibrated)" if d == day else "") for d, v in eq5.items()), flush=True)

    # def build(self, stages: List[str], workers: int = 2, limit_records: Optional[int] = None,
    #           redownload: bool = False):
    # def build(self, stages: List[str], workers: int = 2, limit_records: Optional[int] = None,
    #           redownload: bool = False, exit_method: str = "mainline"):
    # def build(self, stages: List[str], workers: int = 2, limit_records: Optional[int] = None,
    #           redownload: bool = False, exit_method: str = "mainline", correction: Optional[str] = None):
    def build(self, stages: List[str], workers: int = 2, limit_records: Optional[int] = None,
              redownload: bool = False, exit_method: str = "mainline", correction: Optional[str] = None,
              metanet_roads: Optional[List[str]] = None, recalibrate: bool = False):
        if self.config.get("derived_from") and not set(stages) <= DERIVED_STAGES:
            print(f"== {os.path.basename(self.config_path)}: derived dataset (from "
                  f"{self.config['derived_from']['config']}); skipped -- rebuild it with that config's "
                  f"macro_corrected stage (only {sorted(DERIVED_STAGES)} run on a derived config)", flush=True)
            return
        for stage in stages:
            print(f"== {os.path.basename(self.config_path)}: {stage}", flush=True)
            if stage == "network":
                self.create_network_file()
            elif stage == "network_metanet":
                self.create_network_file_metanet()
            elif stage == "download":
                self.download_trajectories(redownload=redownload, limit_records=limit_records)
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
                # self.estimate_exit_probabilities()
                self.estimate_exit_probabilities(exit_method)
            elif stage == "network_metanet_segments":
                self.create_network_file_metanet_segments()
            elif stage == "macro_metanet_segments":
                self.generate_macro_data_metanet_segments()
            elif stage == "macro_corrected":
                if not correction:
                    raise SystemExit("macro_corrected needs --correction <table.json> "
                                     "(density_correction_full.py estimate)")
                self.create_density_corrected_dataset(correction, exit_method)
            elif stage == "metanet_lanes":
                self.calibrate_metanet_lanes(metanet_roads or ["2"], recalibrate, workers=workers)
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
    # b.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    b.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES + OPTIONAL_STAGES)
    b.add_argument("--correction", default=None,
                   help="macro_corrected stage: density correction table (density_correction_full.py estimate)")
    b.add_argument("--workers", type=int, default=5, help="preprocessing/calibrating subprocesses")
    b.add_argument("--limit-records", type=int, default=None, help="testing: only the first N trajectories")
    b.add_argument("--redownload", action="store_true",
                   help="download stage: fetch the day again even if its trajectories.parquet exists")
    b.add_argument("--exit-method", choices=("mainline", "ids"), default="mainline",
                   help="exit_probability stage: mainline = exit share from the mainline ASM balance across "
                        "the gore (default; needs the macro stage), ids = distinct-id ratio (the original, "
                        "under-counts exits on fragmented tracks)")
    b.add_argument("--metanet-roads", nargs="+", default=["2"],
                   help="metanet_lanes stage: roads to calibrate, one after another (default: westbound 2)")
    b.add_argument("--recalibrate", action="store_true",
                   help="metanet_lanes stage: run again a road that already has a result or a started run "
                        "(its old run folder is deleted first)")
    d = sub.add_parser("new-day", help="config_full/2026/template.json -> config_full/2026/<day>.json "
                                       "for a live-database day")
    d.add_argument("days", nargs="+", help="YYYY-MM-DD")
    d.add_argument("--collection", default=None,
                   help="MongoDB collection (one day only); default: looked up from the day "
                        f"(needs {MONGODB_URI_ENV})")
    d.add_argument("--template", default=DEFAULT_TEMPLATE_2026)
    d.add_argument("--out", default=DEFAULT_CONFIG_FULL_2026)
    d.add_argument("--force", action="store_true", help="overwrite an existing config")
    args = p.parse_args()

    if args.command == "write-configs":
        write_config_files(args.source, args.out, args.cell_length, args.time_step)
        return
    if args.command == "new-day":
        if args.collection and len(args.days) > 1:
            raise SystemExit("--collection names one day's collection; give one day with it")
        for day in args.days:
            write_day_config(day, args.collection, args.template, args.out, args.force)
        return
    configs = args.configs or sorted(glob.glob(os.path.join(DEFAULT_CONFIG_FULL, "*.json")))
    for config_path in configs:
        # I24SimulationDataFull(config_path).build(args.stages, workers=args.workers, limit_records=args.limit_records,
        #                                          redownload=args.redownload)
        # I24SimulationDataFull(config_path).build(args.stages, workers=args.workers, limit_records=args.limit_records,
        #                                          redownload=args.redownload, exit_method=args.exit_method)
        # I24SimulationDataFull(config_path).build(args.stages, workers=args.workers, limit_records=args.limit_records,
        #                                          redownload=args.redownload, exit_method=args.exit_method,
        #                                          correction=args.correction)
        I24SimulationDataFull(config_path).build(args.stages, workers=args.workers, limit_records=args.limit_records,
                                                 redownload=args.redownload, exit_method=args.exit_method,
                                                 correction=args.correction, metanet_roads=args.metanet_roads,
                                                 recalibrate=args.recalibrate)


if __name__ == "__main__":
    main()
