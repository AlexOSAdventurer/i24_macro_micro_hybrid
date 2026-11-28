"""Calibrate the triangular-FD LWR model on the full I-24 MOTION corridor.

Full-corridor counterpart of sim_calibration_lwr_triangular.py (the 1-mile
calibration, left as it is). Searches v_f, w, rho_j (per lane) and the
lane-change rate lambda_lc with Optuna, scoring each trial on the empirical
macro data of a FIXED set of days (config_full/<day>.json,
simulation_dataset_full/<day>/).

Per trial and day
-----------------
* The day's network.json is loaded and every cell's FD (ramps included) and
  lane-change rate are replaced in memory by the trial's; exit probabilities
  and mandatory lane changing stay as built. Nothing is written back:
  network.json keeps the FD it was built with, so demos, couplers and RL are
  unaffected until fd_params.py is changed on purpose.
* The macro model runs from the window's start over ``--hours`` (default: the
  whole window) at the dataset's time step, initialised from and boundary-
  driven by the empirical macro data, as in the 1-mile calibration.
* Every ``--sample-every`` seconds, each mainline cell (excluding boundary
  cells, which are GT-driven, and cells inside the config's data outages) is
  labelled jammed (speed < JAM_THRESHOLD = 15 m/s) or free-flowing, both in
  the simulation (v = V(rho) on the trial's FD) and in the empirical data.

Score (lower is better)::

    1 - 0.5 * (jam recall + free-flow recall)

i.e. 1 - balanced accuracy, averaged over the days. Jam recall is the share of
empirically jammed samples that the simulation also has jammed, and free-flow
recall the same for free flow. Averaging the two means a model can't score well
by calling everything one regime. 0 is perfect and 0.5 is chance.

A triangular FD can match only two of v_f, w and rho_j well. A simulated
sample is jammed exactly when rho > w * rho_j / (w + 15), so the label
depends on w and rho_j, the two this calibration targets. v_f only enters
through the dynamics (how fast free-flow traffic reaches a jam), so it is
loosely determined and may well end at a bound.

The previous score (normalised density + speed L1, which pressures all three
at once) is kept commented in score_day and still recorded per day as the
"density" and "speed" diagnostics.

The study is kept in an SQLite file and resumes when re-run with the same
``--study``. The best parameters are written to ``--output`` with their
per-day scores; a parameter that ends at a search bound is flagged.

Usage::

    python3.12 sim_calibration_lwr_triangular_full.py --trials 150
    python3.12 sim_calibration_lwr_triangular_full.py --days 2022-11-29 2022-11-30 --hours 2 --trials 50
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from typing import Dict, List

import numpy as np

from simulation import GroundTruthStore, MandatoryLaneChange, Simulation, SpeedIncentiveLaneChange, TriangularFD
from simulation_dataset_full import I24SimulationDataFull

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "config_full")
MAINLINE_ROADS = ("1", "2")

# Search space. Wider than the 1-mile script's, whose best values sat on its
# bounds. v_f 22-40 m/s is ~50-90 mph; rho_j per lane.
BOUNDS = {
    "v_f": (20.0, 45.0),
    "w": (3.0, 7.0),
    "rho_j": (0.04, 0.14),
    "lambda_lc": (0.01, 0.30),
}
# Speed (m/s) below which a sample counts as jammed, as in sim_calibration_lwr_triangular.py.
JAM_THRESHOLD = 5.0


class DayData:
    """Everything a trial needs for one day, loaded once: the config, the
    empirical macro data as (time x cell) arrays for the scored cells, and the
    network path."""

    def __init__(self, config_path: str):
        with open(config_path) as h:
            self.config = json.load(h)
        self.day = os.path.splitext(os.path.basename(config_path))[0]
        ds = os.path.join(HERE, self.config["storage_locations"]["simulation_dataset"])
        self.network_path = os.path.join(ds, "network.json")
        self.dt = float(self.config["time_step"])
        self.min_cell_length = float(self.config["cell_length"])
        self.t0 = float(self.config["time_origin"])
        self.gt = GroundTruthStore.from_parquet(None, os.path.join(ds, "macro.parquet"))

        # Scored cells: mainline, not GT-driven boundary cells, not in an outage.
        with open(self.network_path) as h:
            net = json.load(h)
        geom = I24SimulationDataFull(config_path).geometry()
        outages = {}
        for rid in MAINLINE_ROADS:
            spans = []
            for a, b in self.config["road_data"][rid].get("outage_locations_mm", []):
                lo, hi = sorted((geom.mm_to_s(rid, a), geom.mm_to_s(rid, b)))
                spans.append((lo, hi))
            outages[rid] = spans
        cells = []
        for rid in MAINLINE_ROADS:
            for c in net["roads"][rid]["cells"].values():
                if not c["inflow_connections"] or not c["outflow_connections"]:
                    continue
                mid = 0.5 * (c["start_s"] + c["end_s"])
                if any(lo <= mid <= hi for lo, hi in outages[rid]):
                    continue
                cells.append((rid, c["cell_id"]))
        self.cells = sorted(cells)
        index = {k: i for i, k in enumerate(self.cells)}

        df = self.gt.macro_df
        df = df[[(r, c) in index for r, c in zip(df["road_id"], df["cell_id"])]]
        self.times = np.array(sorted(df["time"].unique()), dtype=float)
        tpos = {t: i for i, t in enumerate(self.times)}
        self.rho = np.full((len(self.times), len(self.cells)), np.nan)
        self.vel = np.full((len(self.times), len(self.cells)), np.nan)
        ti = np.array([tpos[float(t)] for t in df["time"]])
        ci = np.array([index[(r, c)] for r, c in zip(df["road_id"], df["cell_id"])])
        self.rho[ti, ci] = df["density"].to_numpy(dtype=float)
        self.vel[ti, ci] = df["velocity"].to_numpy(dtype=float)
        self.rho_std = float(np.nanstd(self.rho))
        self.vel_std = float(np.nanstd(self.vel))
        print(f"{self.day}: {len(self.cells)} scored cells, {len(self.times)} times, "
              f"density std {1000 * self.rho_std:.1f} veh/km, speed std {self.vel_std:.2f} m/s", flush=True)


def build_sim(day: DayData, params: Dict[str, float]) -> Simulation:
    sim = Simulation.from_json(json_path=day.network_path, time_resolution=day.dt, origin_time=day.t0,
                               min_cell_length=day.min_cell_length)
    # No playback here: recording clones the whole network every step (~7,200 per day per
    # trial), which costs memory and time and is never read by the score.
    sim.record_rollout = False
    fd = TriangularFD(v_f=params["v_f"], w=params["w"], rho_j=params["rho_j"])
    for road in sim.network.roads.values():
        for c in road.cells.values():
            c.fd = fd
            if isinstance(c.lane_change_model, (SpeedIncentiveLaneChange, MandatoryLaneChange)):
                c.lane_change_model.lambda_lc = params["lambda_lc"]
    sim.initialize_from_ground_truth(day.gt, time_value=day.t0)
    return sim


def score_day(day: DayData, params: Dict[str, float], hours: float, sample_every: float) -> Dict[str, float]:
    sim = build_sim(day, params)
    duration = min(hours * 3600.0, float(day.config["time_length"])) if hours else float(day.config["time_length"])
    n_steps = int(round(duration / day.dt)) - 1
    every = max(1, int(round(sample_every / day.dt)))
    fd = TriangularFD(v_f=params["v_f"], w=params["w"], rho_j=params["rho_j"])
    cells = [sim.network.get_cell(*k) for k in day.cells]
    err_rho, err_vel, n = 0.0, 0.0, 0
    # Regime confusion counts: (empirical regime, simulated regime) over all scored samples.
    jam_jam = jam_n = free_free = free_n = 0
    for k in range(1, n_steps + 1):
        sim.step()
        if k % every:
            continue
        ti = int(np.argmin(np.abs(day.times - sim.current_time)))
        if abs(day.times[ti] - sim.current_time) > day.dt:
            continue
        rho_s = np.array([c.mass / c.length for c in cells])
        vel_s = np.array([fd.velocity_from_density(r) for r in rho_s])
        rho_e, vel_e = day.rho[ti], day.vel[ti]
        ok = ~(np.isnan(rho_e) | np.isnan(vel_e))
        err_rho += float(np.abs(rho_s[ok] - rho_e[ok]).sum())
        err_vel += float(np.abs(vel_s[ok] - vel_e[ok]).sum())
        n += int(ok.sum())
        emp_jam, sim_jam = vel_e[ok] < JAM_THRESHOLD, vel_s[ok] < JAM_THRESHOLD
        jam_n += int(emp_jam.sum())
        jam_jam += int((emp_jam & sim_jam).sum())
        free_n += int((~emp_jam).sum())
        free_free += int((~emp_jam & ~sim_jam).sum())
    rho_term = err_rho / max(n, 1) / max(day.rho_std, 1e-9)
    vel_term = err_vel / max(n, 1) / max(day.vel_std, 1e-9)
    jam_recall = jam_jam / jam_n if jam_n else float("nan")
    free_recall = free_free / free_n if free_n else float("nan")
    # Previous score: normalised density + speed L1, which pressures v_f, w and rho_j all at once.
    # return {"score": 0.5 * rho_term + 0.5 * vel_term, "density": rho_term, "speed": vel_term, "samples": n}
    # Score: 1 - balanced accuracy of the jam / free-flow labelling. A day with no samples in one
    # regime scores on the other alone.
    recalls = [r for r in (jam_recall, free_recall) if not math.isnan(r)]
    score = 1.0 - float(np.mean(recalls)) if recalls else 1.0
    return {"score": score, "jam_recall": jam_recall, "free_recall": free_recall,
            "jam_fraction": jam_n / max(n, 1), "density": rho_term, "speed": vel_term, "samples": n}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=None, help="config_full day names (default: all)")
    p.add_argument("--trials", type=int, default=150)
    p.add_argument("--jobs", type=int, default=1, help="parallel trials (at most 4 to avoid crashes)")
    p.add_argument("--hours", type=float, default=0.0, help="simulate only the first N hours of each window (0 = all)")
    p.add_argument("--sample-every", type=float, default=10.0, help="seconds between scored snapshots")
    # Study / output for the regime score. The L1-scored study "lwr_triangular_full" stays in the
    # same .db (its scores aren't comparable, so it must not be resumed under this objective).
    # p.add_argument("--study", default="lwr_triangular_full")
    p.add_argument("--study", default="lwr_triangular_full_regime")
    p.add_argument("--storage", default=os.path.join(HERE, "run_data", "calibration_lwr_triangular_full.db"))
    # p.add_argument("--output", default=os.path.join(HERE, "run_data", "calibration_lwr_triangular_full.json"))
    p.add_argument("--output", default=os.path.join(HERE, "run_data", "calibration_lwr_triangular_full_regime.json"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import optuna

    if args.jobs > 4:
        raise SystemExit("--jobs is capped at 4 (to avoid crashes)")
    paths = sorted(glob.glob(os.path.join(CONFIG_DIR, "*.json")))
    if args.days:
        paths = [os.path.join(CONFIG_DIR, f"{d}.json") for d in args.days]
    days: List[DayData] = [DayData(path) for path in paths]

    def objective(trial):
        params = {k: trial.suggest_float(k, *BOUNDS[k]) for k in BOUNDS}
        t = time.time()
        per_day = {}
        for day in days:
            per_day[day.day] = score_day(day, params, args.hours, args.sample_every)
            trial.set_user_attr(day.day, per_day[day.day])
        score = float(np.mean([r["score"] for r in per_day.values()]))
        jam = np.nanmean([r["jam_recall"] for r in per_day.values()])
        free = np.nanmean([r["free_recall"] for r in per_day.values()])
        print(f"trial {trial.number}: score {score:.4f} (jam {jam:.3f}, free {free:.3f}) "
              + " ".join(f"{k}={v:.4g}" for k, v in params.items())
              + f" ({time.time() - t:.0f} s)", flush=True)
        return score

    os.makedirs(os.path.dirname(os.path.abspath(args.storage)), exist_ok=True)
    study = optuna.create_study(study_name=args.study, storage=f"sqlite:///{args.storage}", load_if_exists=True,
                                direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.trials, n_jobs=args.jobs)

    best = study.best_trial
    pinned = [k for k, (lo, hi) in BOUNDS.items()
              if math.isclose(best.params[k], lo, rel_tol=0.02) or math.isclose(best.params[k], hi, rel_tol=0.02)]
    fd = TriangularFD(v_f=best.params["v_f"], w=best.params["w"], rho_j=best.params["rho_j"])
    result = {
        "study": args.study,
        "days": [d.day for d in days],
        "hours": args.hours or None,
        "best_score": best.value,
        "best_params": best.params,
        "jam_threshold_m_per_s": JAM_THRESHOLD,
        "derived": {"rho_c": fd.rho_c, "rho_at_jam_threshold": fd.w * fd.rho_j / (fd.w + JAM_THRESHOLD), "capacity_veh_per_s_per_lane": fd.capacity,
                    "capacity_veh_per_h_per_lane": 3600.0 * fd.capacity, "v_f_mph": best.params["v_f"] * 2.23694},
        "per_day": {d.day: best.user_attrs.get(d.day) for d in days},
        "pinned_at_bound": pinned,
        "bounds": BOUNDS,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as h:
        json.dump(result, h, indent=2)
    print(json.dumps(result, indent=2))
    if pinned:
        print(f"WARNING: {pinned} ended within 2% of a search bound; widen BOUNDS and resume.")


if __name__ == "__main__":
    main()
