"""I-24 MOTION vehicle classes for the micro bubble: per-day class mixes and class geometry.

The trajectories in each day's micro.parquet carry the I-24 MOTION coarse vehicle class
(column ``class``), checked against their dimensions on 2022-11-29 (median length / height):

    0 sedan   4.7 m / 1.4 m      3 pickup        5.9 m / 1.8 m
    1 midsize 4.9 m / 1.6 m      4 semi         20.9 m / 4.1 m
    2 van     6.0 m / 2.1 m      5 other truck  11.2 m / 3.1 m

For each day this module builds, from micro.parquet,
  * the class mix per road, lane and 30-minute bin (from the day's time_origin): the distance
    each class drove in that lane during the bin, in equivalent vehicles (vehicle-metres /
    road length) -- robust to the trajectories' fragmentation, which depends on class;
  * each class's geometry: the per-vehicle median length and width, as 101 quantiles,
and caches them in run_data/vehicle_classes/<day>.json. ``ClassSampler`` draws a spawned
vehicle's class from the mix where and when it enters (falling back to the road's mix,
then the day's, where a lane-bin has too few vehicles) and its length and width from the
class's distribution.

    python3.12 vehicle_classes.py --days 2022-11-29 2022-11-30     # build (or rebuild) the tables
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, "simulation_dataset_full")
CONFIG_DIR = os.path.join(HERE, "config_full")
CACHE_DIR = os.path.join(HERE, "run_data", "vehicle_classes")

CLASSES = (0, 1, 2, 3, 4, 5)
CLASS_NAMES = {0: "sedan", 1: "midsize", 2: "van", 3: "pickup", 4: "semi", 5: "truck"}
BIN_S = 1800.0                 # class-mix bins: 30 minutes from the day's time_origin
MIN_VEHICLES = 30              # fewer vehicles than this in a lane-bin: fall back to the road's bin mix
QUANTILES = np.linspace(0.0, 1.0, 101)
PHASE_S = 1.0                  # rows read once per vehicle per second (the data is at 0.04 s)


def cache_path(day: str) -> str:
    return os.path.join(CACHE_DIR, f"{day}.json")


def day_paths(day: str) -> Tuple[str, str]:
    """(config, dataset directory) of a day: config_full/<day>.json + simulation_dataset_full/<day>
    (the 2022 days, as before), else config_full/<year>/<day>.json and its storage_locations'
    simulation_dataset (the live-database days, e.g. 2026-12-02_dc)."""
    flat = os.path.join(CONFIG_DIR, f"{day}.json")
    if os.path.exists(flat):
        return flat, os.path.join(DATASET_DIR, day)
    by_year = os.path.join(CONFIG_DIR, day[:4], f"{day}.json")
    if not os.path.exists(by_year):
        raise FileNotFoundError(f"no config for {day}: neither {flat} nor {by_year}")
    ds = json.load(open(by_year))["storage_locations"]["simulation_dataset"]
    return by_year, ds if os.path.isabs(ds) else os.path.join(HERE, ds)


def build_tables(day: str, verbose: bool = True) -> dict:
    """Class mixes and geometry of one day from its micro.parquet (one pass, row group by row group)."""
    import pandas as pd
    import pyarrow.parquet as pq
    # config = json.load(open(os.path.join(CONFIG_DIR, f"{day}.json")))
    config_path, dataset_dir = day_paths(day)
    config = json.load(open(config_path))
    t_origin = float(config["time_origin"])
    n_bins = int(np.ceil(float(config["time_length"]) / BIN_S))
    # f = pq.ParquetFile(os.path.join(DATASET_DIR, day, "micro.parquet"))
    f = pq.ParquetFile(os.path.join(dataset_dir, "micro.parquet"))
    # The trajectories are fragmented (~800k ids a day for ~60k vehicles), and how often a
    # vehicle fragments depends on its class (long vehicles are occluded more), so counting
    # ids biases the mix. The mix is the distance driven per class instead (vehicle-metres in
    # the lane and bin = flow x road length x time, whatever the fragmentation), expressed as
    # equivalent vehicles: vehicle-metres / the road's length.
    # seen, geo = [], []
    dist, geo = [], []
    for g in range(f.num_row_groups):
        # df = f.read_row_group(g, columns=["id", "time", "class", "road_id", "lane_id", "length", "width"]).to_pandas()
        df = f.read_row_group(g, columns=["id", "time", "class", "s", "road_id", "lane_id", "length",
                                          "width"]).to_pandas()
        # thin to ~one row per vehicle per PHASE_S (the class of a vehicle never changes)
        df = df[(df["time"] % PHASE_S) < 0.04]
        if df.empty:
            continue
        df["bin"] = np.clip(((df["time"] - t_origin) // BIN_S).astype(int), 0, n_bins - 1)
        # seen.append(df[["id", "class", "road_id", "lane_id", "bin"]].drop_duplicates())
        span = df.groupby(["id", "class", "road_id", "lane_id", "bin"])["s"].agg(["min", "max"])
        span = (span["max"] - span["min"]).rename("m").reset_index()
        dist.append(span.groupby(["class", "road_id", "lane_id", "bin"])["m"].sum())
        geo.append(df[["id", "class", "length", "width"]])
        if verbose and g % 500 == 0:
            print(f"  {day}: row group {g}/{f.num_row_groups}", flush=True)
    # seen = pd.concat(seen).drop_duplicates()
    dist = pd.concat(dist).groupby(level=[0, 1, 2, 3]).sum()
    geo = pd.concat(geo).groupby("id").agg(cls=("class", "first"), length=("length", "median"),
                                           width=("width", "median"))
    road_len = {str(r): float(d.get("road_length", 0.0)) for r, d in config["road_data"].items()}
    mix: Dict[str, Dict[str, list]] = {}
    # for (road, lane, b), grp in seen.groupby(["road_id", "lane_id", "bin"]):
    #     counts = grp.groupby("class")["id"].nunique()
    #     ...
    for (c, road, lane, b), m in dist.items():
        if int(c) not in CLASSES:
            continue
        L = road_len.get(str(road)) or 1000.0
        row = mix.setdefault(str(road), {}).setdefault(str(int(lane)), [[0.0] * len(CLASSES) for _ in range(n_bins)])
        row[int(b)][CLASSES.index(int(c))] = round(float(m) / L, 2)
    geometry = {}
    # vehicles without a finite length / width (2026-12-08: one sedan, id 1442317, NaN in every row)
    # would make np.quantile NaN for the whole class -> every spawned vehicle of it NaN-long in
    # SUMO (NaN lane positions; simulationStep eventually never returns). Left out of the geometry.
    ok = np.isfinite(geo["length"].to_numpy(float)) & np.isfinite(geo["width"].to_numpy(float))
    if verbose and not ok.all():
        print(f"  {day}: {int((~ok).sum())} vehicle(s) without finite length/width left out of the geometry: "
              f"{geo.index[~ok].tolist()[:10]}", flush=True)
    for c in CLASSES:
        # sub = geo[geo["cls"] == c]
        sub = geo[(geo["cls"] == c) & ok]
        if len(sub):
            geometry[str(c)] = {"n": int(len(sub)),
                                "length_q": np.quantile(sub["length"], QUANTILES).round(3).tolist(),
                                "width_q": np.quantile(sub["width"], QUANTILES).round(3).tolist()}
    tables = {"day": day, "time_origin": t_origin, "bin_s": BIN_S, "n_bins": n_bins,
              "classes": {str(c): CLASS_NAMES[c] for c in CLASSES}, "mix": mix, "geometry": geometry,
              "vehicles": int(len(geo))}
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path(day), "w") as h:
        json.dump(tables, h)
    return tables


def load_tables(day: str, build: bool = True) -> dict:
    """The day's cached tables, built (once) if missing and ``build``."""
    p = cache_path(day)
    if os.path.exists(p):
        return json.load(open(p))
    if not build:
        raise FileNotFoundError(f"{p} missing; build it with: python3.12 vehicle_classes.py --days {day}")
    return build_tables(day)


class ClassSampler:
    """Draws a spawned vehicle's class from the day's mix and its geometry from the class's."""

    def __init__(self, tables: dict, rng: Optional[np.random.Generator] = None, min_vehicles: int = MIN_VEHICLES):
        self.t = tables
        self.rng = rng if rng is not None else np.random.default_rng()
        self.min_vehicles = min_vehicles
        self.n_bins = int(tables["n_bins"])
        mix = tables["mix"]
        self.lane = {(r, int(l)): np.asarray(v, float) for r, lanes in mix.items() for l, v in lanes.items()}
        self.road = {r: sum(np.asarray(v, float) for v in lanes.values()) for r, lanes in mix.items()}
        self.day = sum(self.road.values()) if self.road else np.ones((self.n_bins, len(CLASSES)))
        self.geo = {int(c): (np.asarray(g["length_q"]), np.asarray(g["width_q"]))
                    for c, g in tables["geometry"].items()}

    def bin_of(self, time_s: float) -> int:
        """Bin of an absolute time (s, epoch as the data) or of an offset from time_origin."""
        t = float(time_s)
        if t > 1e8:
            t -= float(self.t["time_origin"])
        return int(np.clip(t // float(self.t["bin_s"]), 0, self.n_bins - 1))

    def mix(self, road, lane, time_s: float) -> np.ndarray:
        """Class probabilities [6] for a vehicle entering ``road``/``lane`` at ``time_s``."""
        b = self.bin_of(time_s)
        for counts in (self.lane.get((str(road), int(lane))), self.road.get(str(road)), self.day):
            if counts is not None and counts[b].sum() >= self.min_vehicles:
                return counts[b] / counts[b].sum()
        d = self.day.sum(0)
        return d / d.sum()

    def draw_class(self, road, lane, time_s: float) -> int:
        return int(self.rng.choice(CLASSES, p=self.mix(road, lane, time_s)))

    def draw_geometry(self, cls: int) -> Tuple[float, float]:
        """(length, width) in m: a draw from the class's empirical distribution."""
        if int(cls) not in self.geo:
            cls = 1                         # midsize: the commonest class
        lq, wq = self.geo[int(cls)]
        u = float(self.rng.random()) * (len(QUANTILES) - 1)
        i = int(u)
        j = min(i + 1, len(QUANTILES) - 1)
        a = u - i
        return float(lq[i] + a * (lq[j] - lq[i])), float(wq[i] + a * (wq[j] - wq[i]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", required=True)
    args = p.parse_args()
    for day in args.days:
        t = build_tables(day)
        s = ClassSampler(t)
        print(f"{day}: {t['vehicles']} vehicles -> {cache_path(day)}")
        for road in sorted(t["mix"]):
            if road not in ("1", "2"):
                continue
            for lane in sorted(t["mix"][road], key=int):
                tot = np.asarray(t["mix"][road][lane]).sum(0)
                print(f"   road {road} lane {lane:>2}: " + " ".join(
                    f"{CLASS_NAMES[c]} {100 * tot[i] / max(tot.sum(), 1):4.1f}%" for i, c in enumerate(CLASSES)))
        for c in CLASSES:
            if c in s.geo:
                lq, wq = s.geo[c]
                print(f"   {CLASS_NAMES[c]:8s} n {t['geometry'][str(c)]['n']:6d}  length p5/p50/p95 "
                      f"{lq[5]:.1f}/{lq[50]:.1f}/{lq[95]:.1f} m  width p50 {wq[50]:.2f} m")


if __name__ == "__main__":
    main()
