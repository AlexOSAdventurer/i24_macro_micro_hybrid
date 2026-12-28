"""Held-out evaluation of per-lane METANET calibrations (sim_calibration_metanet_lanes_full_forward.py).

Runs each result free (no data inside the corridor; each lane's first and last cell
held at the data, on-ramps fed by their counts, origin queues as the result was
calibrated) over the same morning window of other days, and reports, per result and
day: per-hour errors per lane and per cross-section (lanes summed), the free-running
eq. (5), lane loads, origin queues, and the cross-section stop-and-go statistics
(amplitude, period, wave speed) of the simulation against the data. Ends with a
side-by-side table of the results.

Result files: a calibration's lanes_joint_*.json, or any of its checkpoints
(best.json, latest.json, iter_*/checkpoint_road*.json).

    python3.12 sim_evaluation_metanet_lanes_full.py --results A.json B.json --days 2022-12-01
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import sim_calibration_metanet_lanes_full_forward as lf
# import sim_calibration_metanet_network_full as net   (unused: net.CONFIG_DIR appears only in a comment)


def label_of(path: str) -> str:
    """The run folder (and checkpoint file) a result comes from."""
    parts = os.path.normpath(path).split(os.sep)
    if "checkpoints" in parts:
        i = parts.index("checkpoints")
        return f"{parts[i - 1]}/{'/'.join(parts[i + 2:])}" if i > 0 else path
    return parts[-2] if len(parts) > 1 else path


# def evaluate(path: str, days, offset: float, hours: float, origin_queue) -> dict:
def evaluate(path: str, days, offset: float, hours: float, origin_queue, ramp_demand=None) -> dict:
    res = json.load(open(path))
    road = str(res.get("road_id", "2"))
    oq = bool(res.get("origin_queue", True)) if origin_queue is None else origin_queue
    # on-ramp demand measured as the result was calibrated (results before --ramp-demand: "ids")
    rd = str(res.get("ramp_demand", "ids")) if ramp_demand is None else ramp_demand
    # out = {"result": path, "road_id": road, "origin_queue": oq, "days": {}}
    out = {"result": path, "road_id": road, "origin_queue": oq, "ramp_demand": rd, "days": {}}
    for d in days:
        # config = json.load(open(os.path.join(net.CONFIG_DIR, f"{d}.json")))
        config = json.load(open(lf.day_config_path(d)))           # 2022 days or config_full/<year>/ live days
        topo = lf.LaneTopology(config, road, float(config["road_data"][road]["time_step"]))
        topo.origin_queue = oq
        missing = [c.cell_id for c in topo.cells if c.cell_id not in res["cells"]]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} of {d}'s lane cells have no parameters (e.g. {missing[:3]}); "
                             f"the day's network differs from the calibration's")
        # lp = lf.LaneParams(topo)
        # bounds wide enough for this result (runs with --tau-max / --kappa-min / --rho-max-min beyond BOUNDS),
        # so initial_from_lane_result does not clamp its values onto the default bounds
        cv = res["cells"].values()
        lp = lf.LaneParams(topo,
                           rho_max_min=min(lf.BOUNDS["rho_max_veh_per_km_lane"][0],
                                           min(c["rho_max_veh_per_km_lane"] for c in cv)),
                           tau_max=max(lf.BOUNDS["tau_s"][1], max(c["tau_s"] for c in cv)),
                           kappa_min=min(lf.BOUNDS["kappa_veh_per_km_lane"][0],
                                         min(c["kappa_veh_per_km_lane"] for c in cv)),
                           eta_max=max(lf.BOUNDS["eta_km2_per_h"][1], max(c["eta_km2_per_h"] for c in cv)),
                           alpha_max=max(lf.BOUNDS["alpha"][1], max(c["alpha"] for c in cv)))
        # day = lf.LaneDay(config, topo, offset, hours)
        day = lf.LaneDay(config, topo, offset, hours, rd)
        x = lf.initial_from_lane_result(lp, topo, path)
        # out["days"][d] = lf.report_day(topo, lp, day, x, f"{os.path.basename(os.path.dirname(path)) or path} {d}")
        out["days"][d] = lf.report_day(topo, lp, day, x, f"{label_of(path)} {d}")
    return out


def table(evals: list) -> None:
    print("\nsummary (cross-section errors per hour: density veh/km | speed km/h; waves sim vs data)")
    for d in evals[0]["days"]:
        print(f"== {d}")
        for e in evals:
            r = e["days"][d]
            h = r["per_hour"]
            w = r["waves"]
            q = r["origin_queues"]
            print(f"  {e['result']}\n"
                  f"     eq5 {r['free_running_eq5']:.4f} | xsec rho " + " ".join(f"{x['xsec_rho_mae']:5.1f}" for x in h)
                  + " | xsec v " + " ".join(f"{x['xsec_v_mae']:5.1f}" for x in h)
                  + f" | amp {w['simulation']['amplitude_kmh']:.1f}/{w['data']['amplitude_kmh']:.1f}"
                  f" period {w['simulation']['period_min']:.1f}/{w['data']['period_min']:.1f}"
                  f" speed {w['simulation']['wave_speed_kmh']:.1f}/{w['data']['wave_speed_kmh']:.1f}"
                  f" | queues end total {sum(v['end'] for v in q.values()):.0f}"
                  f" (unsatisfied: upstream {100 * r.get('unsatisfied_upstream', float('nan')):.1f}%,"
                  f" all {100 * r.get('unsatisfied_all', float('nan')):.1f}%)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--days", nargs="+", default=["2022-12-01"], help="held-out days (default 2022-12-01)")
    p.add_argument("--offset", type=float, default=1200.0)
    p.add_argument("--hours", type=float, default=3.5)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--origin-queue", dest="origin_queue", action="store_true", default=None,
                   help="force origin queues on (default: as the result was calibrated)")
    g.add_argument("--no-origin-queue", dest="origin_queue", action="store_false")
    p.add_argument("--ramp-demand", choices=("ids", "screenline", "mainline"), default=None,
                   help="on-ramp demand measurement (see the calibrator's --ramp-demand); default: as the result "
                        "was calibrated (ids for results older than the option)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", default=None, help="write all reports to this JSON file")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    # evals = [evaluate(r, args.days, args.offset, args.hours, args.origin_queue) for r in args.results]
    evals = [evaluate(r, args.days, args.offset, args.hours, args.origin_queue, args.ramp_demand)
             for r in args.results]
    table(evals)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as h:
            json.dump(evals, h, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
