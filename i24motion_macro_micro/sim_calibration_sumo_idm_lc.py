"""SUMO-in-the-loop calibration of IDM + Gaussian acceleration noise + LC2013 (Optuna).

Each trial scores one candidate parameter set (sumo_idm_calibration.PARAM_SPACE) on a
fixed batch of samples -- (day, 10-minute period) bubbles on westbound road 2, run in
parallel by a pool of single-threaded workers (sumo_idm_calibration.run_sample). The
objective is the batch mean of

    w_ds * ds + w_tp * tp + w_lc * lc + w_sv * sv

(density & speed under the bubble, bottleneck backlog at the faces, lane changes and
lane shares, speed spread; see sumo_idm_calibration). The batch is fixed (stratified
over the training days and periods, seeded), and every sample has its own fixed noise
seed, so trials are compared on the same traffic. The first trial is the current
defaults. Afterwards the best few trials are re-scored on EVERY sample (all training
days x periods) and the best of those is written to best_params.json.

    # the study (in the container, from /workspaces/i24motion_macro_micro)
    python3.12 sim_calibration_sumo_idm_lc.py --workers 32 --batch 32 --trials 300 \
        --output-dir run_data/sumo_idm_lc_calibration

    # score one parameter set on every sample
    python3.12 sim_calibration_sumo_idm_lc.py --evaluate PARAMS.json --workers 32 --output-dir ...

The study lives in OUTPUT_DIR/study.db (resumable: rerun the same command), every
trial's parts and diagnostics in OUTPUT_DIR/trials.jsonl.

PER-CLASS mode (``--classes``): vehicles carry their I-24 MOTION class and every class
has its OWN full parameter set (vType cls<k>; no shared base). The classes are
calibrated one after another (``--class-order``, default midsize, sedan, pickup, semi,
van, other truck): stage k runs a CMA-ES study over class k's 12 parameters with every
other class held at its current values, starting from class k's current values
(``--init``: a flat parameter JSON for all classes, or {"0": {...}, ..., "5": {...}}).
The stage objective is the batch mean of the aggregate parts above plus
``--class-weight`` x class k's own terms pooled over the batch
(sumo_idm_calibration.class_terms: speed relative to the traffic around it, speed
spread, lane shares, lane-change rate, follower time-gap median and IQR). After the
study the best few trials are re-scored on every sample and the best becomes class k's
values in OUTPUT_DIR/class_params.json for the following stages.

    python3.12 sim_calibration_sumo_idm_lc.py --classes --workers 16 --batch 16 --trials 500 \
        --init run_data/sumo_idm_lc_classes/init_params.json --output-dir run_data/sumo_idm_lc_classes

    # held-out day, per-class parameters
    python3.12 sim_calibration_sumo_idm_lc.py --evaluate run_data/sumo_idm_lc_classes/class_params.json \
        --days 2022-11-30 --workers 16 --output-dir run_data/sumo_idm_lc_classes

Per stage: study_cls<k>.db, trials_cls<k>.jsonl, final_rescoring_cls<k>.json and
class_params_after_cls<k>.json (a finished stage is skipped on a rerun).

``--parallel-classes N``: up to N stages at once in one process, sharing the worker
pool (threads; give --workers ~ N x --batch). Each stage then holds the other classes
at one fixed snapshot (class_params_base.json: --init, or class_params.json at the
first launch) instead of at earlier stages' results; class_params.json collects every
finished stage. Score the combined set afterwards with --evaluate.

JOINT mode (``--joint``, 2026-12-09): ONE CMA-ES over every class's parameters at once
(6 x 14 = 84, names "c<k>.<param>"), warm-started from ``--init`` with step size
``--sigma0`` (fraction of each range). Objective: the aggregate + ``--count-weight`` x
((bubble vehicle-steps sim/data - 1) / COUNT_SCALE)^2 + ``--class-weight`` x the sum of
every class's term, weighted by sqrt(data share) (sum of weights = number of classes);
the class gap term also scores the 25th percentile (``--gap-p25-weight``), and s0 is
bounded by ``--joint-s0-max`` (5 m; joint mode only). The curr3 sequential result held
16% fewer vehicles in the bubble than the data on 11-30, from short-T/large-s0 cars whose
gap p25 ran ~0.2 s long -- the stages never saw that joint effect.
Writes study_joint.db, trials_joint.jsonl, joint_best_batch.json (best batch trial so
far: usable in sim_demo while it runs), final_rescoring_joint.json and class_params.json.

    python3.12 sim_calibration_sumo_idm_lc.py --joint --workers 24 --batch 12 --parallel-trials 2 \
        --trials 2500 --init run_data/sumo_idm_lc_classes_curr3_new/class_params.json \
        --metanet-road2-per-day 'run_data/lanes_eq5_{mmdd}_opt_curr3/lanes_joint_{day}_road2_*.json' \
        --output-dir run_data/sumo_idm_lc_joint_curr3

``--resample-per-generation`` (per-class and joint mode, 2026-12-11): instead of one fixed
batch, every CMA-ES generation is scored on its own stratified --batch (seed + 1009 x
(generation + 1)); the trials of a generation share it, so CMA's ranking stays fair, and
no batch lives long enough to be overfitted (the cold joint run on a fixed 24 fitted its
batch: sedan speed spread 36.4 km/h on it vs 31.1 on all samples). A smaller batch then
buys more generations for the same compute. Batch values of different generations are
not comparable, so the end re-scores the best trial of each of the last --top
generations on every sample (raise --top for more candidates).

``--stage-gap-p25`` (per-class mode, 2026-12-12): the stages' class term also scores the gap
25th percentile at ``--gap-p25-weight``, the way joint mode and ``--joint --evaluate`` do.
Without it (as in rs24_cw05) the stages reported a class sum of ~8.1 that the joint
evaluation put at 10.8 -- the difference almost all short-gap tail the stages never saw.
Off by default so earlier stage runs resume with the scores they were run with.

``--face-flux data`` (2026-12-14): the bubble's faces pass the recorded vehicles that
crossed them, counted on the raw 0.2 s points (sumo_idm_calibration.DataFaceFlux
.fine_crossings; robust to the fragmented tracks), instead of METANET's min(demand, supply),
whose supply is the per-lane METANET fit's equilibrium peak (~1250-1500 veh/h/lane,
below the data's flows 20-26% of the cell-time): every earlier run held ~80% of the
data's vehicles in the bubble whatever the drivers (count ratio 0.78-0.83), part of the
ds floor. ``metanet_diag`` keeps METANET's faces and only logs the data's crossings
(diag face_in/out_data vs face_in/out_metanet). Scores are not comparable across modes.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sumo_idm_calibration as sic  # noqa: E402

TRAIN_DAYS = ["2022-11-21", "2022-11-22", "2022-11-23", "2022-11-24", "2022-11-25", "2022-11-28", "2022-11-29",
              "2022-12-01", "2022-12-02"]       # 2022-11-30 held out (the demo day)
PERIOD_OFFSETS = [1200.0 + 600.0 * k for k in range(21)]   # 06:20 ... 09:40 starts, 10 minutes each
METANET_RESULTS = {"2": "run_data/lanes_0620_210_smooth_rough_rhomax60_9day/checkpoints/road2/best.json"}
PENALTY = 10.0   # per failed sample
CLASS_ORDER = [1, 0, 3, 4, 2, 5]   # midsize, sedan, pickup, semi, van, other truck (by share)
MAX_TASKS_PER_CHILD = 8            # recycle workers (each grows to ~3 GB)


class RecyclingPool:
    """A spawn ProcessPoolExecutor replaced by a fresh one BETWEEN map calls once its
    workers have run about ``max_tasks_per_child`` samples each, so their memory (~3 GB
    a worker after a few samples) is returned. (ProcessPoolExecutor's own
    max_tasks_per_child deadlocks pool.map on Python 3.12.9: claude_debug_junk_folder/
    pool_recycle_repro.py hangs in its first round.)"""

    def __init__(self, workers: int, max_tasks_per_child: int):
        import threading
        self.workers, self.max_tasks = int(workers), max(1, int(max_tasks_per_child))
        self.ctx = mp.get_context("spawn")
        self.pool, self.tasks = None, 0
        # --parallel-trials: several trial threads share the pool. Submitting and
        # recycling happen under the lock; a recycle's shutdown(wait=True) lets the other
        # threads' samples finish first (their futures stay valid after the shutdown).
        self.lock = threading.Lock()

    # def map(self, fn, jobs):
    #     jobs = list(jobs)
    #     if self.pool is not None and self.tasks / self.workers >= self.max_tasks:
    #         self.pool.shutdown(wait=True)
    #         self.pool = None
    #     if self.pool is None:
    #         self.pool, self.tasks = ProcessPoolExecutor(self.workers, mp_context=self.ctx), 0
    #     self.tasks += len(jobs)
    #     return self.pool.map(fn, jobs)
    def map(self, fn, jobs):
        jobs = list(jobs)
        with self.lock:
            if self.pool is not None and self.tasks / self.workers >= self.max_tasks:
                self.pool.shutdown(wait=True)
                self.pool = None
            if self.pool is None:
                self.pool, self.tasks = ProcessPoolExecutor(self.workers, mp_context=self.ctx), 0
            self.tasks += len(jobs)
            futures = [self.pool.submit(fn, j) for j in jobs]
        return (f.result() for f in futures)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True)


def sample_seed(day: str, off: float) -> int:
    return zlib.crc32(f"{day}|{off:.0f}".encode()) % 100000


def stratified_batch(days: List[str], offsets: List[float], n: int, seed: int) -> List[Tuple[str, float]]:
    """n samples spread evenly over the days (round robin), periods drawn without
    replacement per day."""
    rng = np.random.default_rng(seed)
    per_day = {d: list(rng.permutation(offsets)) for d in days}
    out = []
    k = 0
    while len(out) < n:
        d = days[k % len(days)]
        if per_day[d]:
            out.append((d, float(per_day[d].pop())))
        k += 1
        if k > 10 * n * len(days):
            break
    return out


# --resample-per-generation: every CMA-ES generation draws its own batch (all trials of a
# generation share it, so CMA's within-generation ranking stays fair; no batch is reused
# long enough to be overfitted). The generation is the one Optuna's CmaEsSampler stores
# on the trial ("cma:generation" system attribute, set when the trial's relative params
# are sampled). Trials without one (the enqueued start) use generation 0's batch.
GEN_SEED_STRIDE = 1009


def _cma_generation(system_attrs: Dict) -> "int | None":
    for key, v in system_attrs.items():
        if key == "generation" or key.endswith(":generation"):
            return int(v)
    return None


def trial_batch(trial, args, batch: List[Tuple[str, float]]) -> Tuple[List[Tuple[str, float]], "int | None"]:
    """The samples this trial is scored on, and its CMA generation (None: fixed batch).
    Call after the trial's suggest_* calls (the generation attribute is set by then)."""
    if not args.resample_per_generation:
        return batch, None
    # (private storage call: optuna.trial.Trial has no public system_attrs in optuna 5)
    gen = _cma_generation(trial.study._storage.get_trial_system_attrs(trial._trial_id))
    gen = 0 if gen is None else gen
    return stratified_batch(args.days, PERIOD_OFFSETS, args.batch, args.seed + GEN_SEED_STRIDE * (gen + 1)), gen


def final_candidates(trials, top: int, resample: bool) -> list:
    """Trials re-scored on every sample at the end. Fixed batch: the ``top`` best batch
    values. Per-generation batches (values from different generations are not
    comparable): the best trial of each of the last ``top`` generations that are at
    least half full (a just-started generation's best is a best of few)."""
    done = [t for t in trials if t.value is not None]
    if not resample:
        return sorted(done, key=lambda t: t.value)[:top]
    by_gen: Dict[int, list] = {}
    for t in done:
        g = _cma_generation(t.system_attrs)
        by_gen.setdefault(0 if g is None else g, []).append(t)
    full = max((len(v) for v in by_gen.values()), default=0)
    gens = sorted(g for g, v in by_gen.items() if len(v) >= 0.5 * full)[-top:]
    return [min(by_gen[g], key=lambda t: t.value) for g in gens]


# def _job(args):
#     day, off, params, metanet, seed = args
#     return sic.run_sample(day, off, params, metanet, duration_s=600.0, seed=seed)
# def _job(args):
#     day, off, params, metanet, seed, class_params = args
#     return sic.run_sample(day, off, params, metanet, duration_s=600.0, seed=seed, class_params=class_params)
# def _job(args):
#     day, off, params, metanet, seed, class_params = args
#     # metanet: {road: result} for every day, or {day: {road: result}} (--metanet-road2-per-day)
#     if isinstance(metanet.get(day), dict):
#         metanet = metanet[day]
#     return sic.run_sample(day, off, params, metanet, duration_s=600.0, seed=seed, class_params=class_params)
def _job(args):
    # day, off, params, metanet, seed, class_params, face_flux = args
    # day, off, params, metanet, seed, class_params, face_flux, seed_spacing = args
    day, off, params, metanet, seed, class_params, face_flux, seed_spacing, coupling = args
    # metanet: {road: result} for every day, or {day: {road: result}} (--metanet-road2-per-day)
    if isinstance(metanet.get(day), dict):
        metanet = metanet[day]
    # r = sic.run_sample(day, off, params, metanet, duration_s=600.0, seed=seed, class_params=class_params,
    #                    face_flux=face_flux)
    r = sic.run_sample(day, off, params, metanet, duration_s=600.0, seed=seed, class_params=class_params,
                       face_flux=face_flux, seed_spacing=seed_spacing, coupling=coupling)
    if r.get("parts"):
        r["parts"].pop("face_track", None)      # lag-check trace: tests only, not shipped back
        r["parts"].pop("face_trace", None)
    return r


# --face-flux / --seed-spacing, set by main (score() builds the jobs in the main process)
FACE_FLUX = "metanet"
SEED_SPACING = "fd"
COUPLING = "legacy"


def per_day_metanet(pattern: str, days: List[str]) -> Dict[str, Dict[str, str]]:
    """{day: {"2": result}} from a glob pattern with {day} (2022-11-21) and/or {mmdd} (1121)
    placeholders; each day must match exactly one file."""
    import glob
    out = {}
    for d in days:
        pat = pattern.format(day=d, mmdd=d[5:7] + d[8:10])
        hits = sorted(glob.glob(pat if os.path.isabs(pat) else os.path.join(HERE, pat)))
        if len(hits) != 1:
            raise SystemExit(f"--metanet-road2-per-day: {pat} matches {len(hits)} files for {d} (need exactly 1)")
        out[d] = {"2": os.path.relpath(hits[0], HERE)}
    return out


# def score(pool, samples, params, metanet, weights) -> dict:
#     jobs = [(d, o, params, metanet, sample_seed(d, o)) for d, o in samples]
# def score(pool, samples, params, metanet, weights, class_params=None, stage_class=None,
#           class_weight: float = 1.0) -> dict:
def score(pool, samples, params, metanet, weights, class_params=None, stage_class=None,
          class_weight: float = 1.0, gap_p25_weight: float = 0.0) -> dict:
    """Batch score. With ``class_params`` (per-class mode) the per-class stats are pooled
    over the batch into class_terms for every class; with ``stage_class`` the objective
    adds class_weight x that class's pooled total (PENALTY when it has too little data).
    ``gap_p25_weight``: sic.class_terms' p25_weight (0 = the scores of earlier runs)."""
    # jobs = [(d, o, params, metanet, sample_seed(d, o), class_params) for d, o in samples]
    jobs = [(d, o, params, metanet, sample_seed(d, o), class_params, FACE_FLUX, SEED_SPACING, COUPLING)
            for d, o in samples]
    results = list(pool.map(_job, jobs))
    res = _score_results(results, weights)
    ok = [r["parts"]["classes"] for r in results if r["parts"] is not None and "classes" in r["parts"]]
    if ok:
        dt = ok[0]["dt"]
        sim = sic.merge_class_stats([c["sim"] for c in ok])
        data = sic.merge_class_stats([c["data"] for c in ok])
        # res["class_terms"] = {int(c): sic.class_terms(sim, data, int(c), dt) for c in sorted(set(sim) | set(data))}
        res["class_terms"] = {int(c): sic.class_terms(sim, data, int(c), dt, p25_weight=gap_p25_weight)
                              for c in sorted(set(sim) | set(data))}
    if stage_class is not None:
        ct = (res.get("class_terms") or {}).get(int(stage_class))
        res["aggregate_objective"] = res["objective"]
        res["objective"] = res["objective"] + class_weight * (ct["total"] if ct else PENALTY)
    return res


def _score_results(results, weights) -> dict:
    totals, parts, errors, skipped = [], {k: [] for k in weights}, [], []
    diag = {}
    for r in results:
        if r.get("skipped"):
            # no recorded vehicle to ride in the period: nothing to score, left out of the mean
            skipped.append({"day": r["day"], "t_offset_s": r["t_offset_s"], "reason": r["skipped"]})
            continue
        if r["parts"] is None:
            totals.append(PENALTY)
            errors.append({"day": r["day"], "t_offset_s": r["t_offset_s"], "error": r["error"]})
            continue
        p = r["parts"]
        totals.append(sum(weights[k] * p[k] for k in weights))
        for k in weights:
            parts[k].append(p[k])
        for k, v in p["diag"].items():
            if isinstance(v, (int, float)):
                diag.setdefault(k, []).append(float(v))
    return {"objective": float(np.mean(totals)) if totals else PENALTY, "skipped": skipped,
            "parts": {k: (float(np.mean(v)) if v else None) for k, v in parts.items()},
            "diag": {k: float(np.mean(v)) for k, v in diag.items()},
            "per_sample": [(r["day"], r["t_offset_s"], None if r["parts"] is None else
                            round(sum(weights[k] * r["parts"][k] for k in weights), 4)) for r in results],
            "errors": errors, "seconds": float(np.mean([r["seconds"] for r in results]))}


def suggest(trial) -> Dict[str, float]:
    return {k: trial.suggest_float(k, lo, hi, log=log) for k, (lo, hi, _, log) in sic.PARAM_SPACE.items()}


def suggest_class(trial) -> Dict[str, float]:
    """Per-class mode: PARAM_SPACE plus the within-class spreads (SPREAD_SPACE)."""
    return {k: trial.suggest_float(k, lo, hi, log=log) for k, (lo, hi, _, log) in sic.class_param_space().items()}


# def _clip_to_space(params: Dict[str, float]) -> Dict[str, float]:
#     out = dict(sic.default_params(), **params)
#     for k, (lo, hi, _, _) in sic.PARAM_SPACE.items():
#         out[k] = float(min(max(out[k], lo), hi))
#     return out
def _clip_to_space(params: Dict[str, float]) -> Dict[str, float]:
    """Defaults filled in (spreads included: a 12-parameter init starts them at
    SPREAD_SPACE's defaults) and every value clipped to its bounds."""
    out = dict(sic.default_class_params(), **params)
    for k, (lo, hi, _, _) in sic.class_param_space().items():
        out[k] = float(min(max(out[k], lo), hi))
    return out


def load_class_params(path: str) -> Dict[int, Dict[str, float]]:
    """A per-class file {"0": {...}, ..., "5": {...}} or a flat parameter set (all classes)."""
    from vehicle_classes import CLASSES
    raw = json.load(open(path))
    if all(str(k).isdigit() for k in raw):
        out = {int(k): _clip_to_space(v) for k, v in raw.items()}
        for c in CLASSES:
            out.setdefault(c, sic.default_class_params())
        return out
    return {c: _clip_to_space(raw) for c in CLASSES}


def _fmt_class_term(ct) -> str:
    if not ct:
        return "class -"
    return (f"class {ct['total']:.3f} (rel {ct['rel']:.2f} sv {ct['sv']:.2f} share {ct['share']:.2f} "
            f"lc {ct['lc']:.2f} gap {ct['gap']:.2f})")


def run_class_stages(args, pool, batch, all_samples, metanet, weights) -> None:
    """Per-class mode (module doc): one CMA-ES study per class, in args.class_order."""
    import threading

    import optuna
    from vehicle_classes import CLASS_NAMES
    cp_path = os.path.join(args.output_dir, "class_params.json")
    if os.path.exists(cp_path):
        class_params = load_class_params(cp_path)          # resume: earlier stages' results
    elif args.init:
        class_params = load_class_params(args.init)
    else:
        class_params = load_class_params_default()
    json.dump({str(k): v for k, v in class_params.items()}, open(cp_path, "w"), indent=1)
    lock = threading.Lock()
    stage_p25 = args.gap_p25_weight if args.stage_gap_p25 else 0.0   # module doc, --stage-gap-p25
    # --parallel-classes > 1: stages run at once (threads sharing the pool). Every stage
    # then holds the other classes at ONE fixed snapshot -- class_params_base.json, the
    # values at the first launch -- not at whatever another stage has finished with, so
    # the result does not depend on which stage finishes first (and a resume sees the
    # same others). class_params.json collects each finished stage's result.
    parallel = args.parallel_classes > 1
    base_path = os.path.join(args.output_dir, "class_params_base.json")
    if parallel:
        if not os.path.exists(base_path):
            json.dump({str(k): v for k, v in class_params.items()}, open(base_path, "w"), indent=1)
        others = load_class_params(base_path)
    else:
        others = class_params

    # for k in args.class_order:
    def run_stage(k):
        done_path = os.path.join(args.output_dir, f"class_params_after_cls{k}.json")
        if os.path.exists(done_path):
            print(f"class {k} ({CLASS_NAMES[k]}): done earlier ({done_path}), skipped", flush=True)
            # continue
            return
        print(f"=== class {k} ({CLASS_NAMES[k]}): {args.trials} trials, batch {len(batch)}", flush=True)
        # x0 = dict(class_params[k])
        x0 = dict(others[k])
        sampler = optuna.samplers.CmaEsSampler(x0=x0, seed=args.seed + k, n_startup_trials=1)
        study = optuna.create_study(direction="minimize", sampler=sampler, study_name=f"sumo_idm_lc_cls{k}",
                                    storage=f"sqlite:///{os.path.join(args.output_dir, f'study_cls{k}.db')}",
                                    load_if_exists=True)
        if len(study.trials) == 0:
            study.enqueue_trial(x0)
        log = open(os.path.join(args.output_dir, f"trials_cls{k}.jsonl"), "a")

        def objective(trial, k=k, log=log, study=study):
            # params = suggest(trial)
            params = suggest_class(trial)
            # cps = dict(class_params)
            cps = dict(others)
            cps[k] = params
            t = time.time()
            # res = score(pool, batch, None, metanet, weights, class_params=cps, stage_class=k,
            #             class_weight=args.class_weight)
            tbatch, gen = trial_batch(trial, args, batch)
            # res = score(pool, tbatch, None, metanet, weights, class_params=cps, stage_class=k,
            #             class_weight=args.class_weight)
            res = score(pool, tbatch, None, metanet, weights, class_params=cps, stage_class=k,
                        class_weight=args.class_weight, gap_p25_weight=stage_p25)
            for name, v in res["parts"].items():
                trial.set_user_attr(name, v)
            ct = (res.get("class_terms") or {}).get(k)
            trial.set_user_attr("class_total", None if ct is None else ct["total"])
            with lock:
                # log.write(json.dumps({"trial": trial.number, "class": k, "params": params,
                log.write(json.dumps({"trial": trial.number, "class": k, "params": params, "generation": gen,
                                      **{n: res.get(n) for n in ("objective", "aggregate_objective", "parts",
                                                                 "class_terms", "diag", "errors", "skipped",
                                                                 "seconds")},
                                      "wall": time.time() - t}) + "\n")
                log.flush()
            try:
                best_so_far = min(res["objective"], study.best_value)
            except ValueError:
                best_so_far = res["objective"]
            parts_txt = " ".join(f"{n} {v:.3f}" for n, v in res["parts"].items() if v is not None)
            # status = f"{len(batch) - len(res['errors']) - len(res['skipped'])}/{len(batch)} scored"
            status = f"{len(tbatch) - len(res['errors']) - len(res['skipped'])}/{len(tbatch)} scored"
            if gen is not None:
                status += f", gen {gen} batch"
            if res["skipped"]:
                status += f", {len(res['skipped'])} skipped"
            if res["errors"]:
                status += f", {len(res['errors'])} FAILED"
            print(f"cls{k} trial {trial.number}: {res['objective']:.4f} [{parts_txt} | {_fmt_class_term(ct)}] "
                  f"({status}, {time.time() - t:.0f} s); best so far {best_so_far:.4f}", flush=True)
            return res["objective"]

        remaining = max(0, args.trials - len([t for t in study.trials if t.state.is_finished()]))
        study.optimize(objective, n_trials=remaining, n_jobs=args.parallel_trials)

        # re-score the best few on every sample; the best becomes class k's values
        # done = sorted([t for t in study.trials if t.value is not None], key=lambda t: t.value)[:args.top]
        done = final_candidates(study.trials, args.top, args.resample_per_generation)
        finals = []
        for t in done:
            # cps = dict(class_params)
            cps = dict(others)
            cps[k] = _clip_to_space(t.params)
            # res = score(pool, all_samples, None, metanet, weights, class_params=cps, stage_class=k,
            #             class_weight=args.class_weight)
            res = score(pool, all_samples, None, metanet, weights, class_params=cps, stage_class=k,
                        class_weight=args.class_weight, gap_p25_weight=stage_p25)
            finals.append({"trial": t.number, "batch_objective": t.value, "full_objective": res["objective"],
                           "aggregate_objective": res.get("aggregate_objective"), "parts": res["parts"],
                           "class_terms": res.get("class_terms"), "diag": res["diag"], "params": cps[k],
                           "errors": len(res["errors"])})
            print(f"cls{k} trial {t.number}: batch {t.value:.4f} -> all {len(all_samples)} samples "
                  f"{res['objective']:.4f} {res['parts']} {_fmt_class_term((res.get('class_terms') or {}).get(k))}",
                  flush=True)
        json.dump(finals, open(os.path.join(args.output_dir, f"final_rescoring_cls{k}.json"), "w"), indent=1)
        # if finals:
        #     best = min(finals, key=lambda f: f["full_objective"])
        #     class_params[k] = best["params"]
        #     print(f"class {k} ({CLASS_NAMES[k]}): trial {best['trial']} -> {best['params']}", flush=True)
        # json.dump({str(c): v for c, v in class_params.items()}, open(cp_path, "w"), indent=1)
        # json.dump({str(c): v for c, v in class_params.items()}, open(done_path, "w"), indent=1)
        with lock:   # parallel stages write class_params.json in turn
            if finals:
                best = min(finals, key=lambda f: f["full_objective"])
                class_params[k] = best["params"]
                print(f"class {k} ({CLASS_NAMES[k]}): trial {best['trial']} -> {best['params']}", flush=True)
            json.dump({str(c): v for c, v in class_params.items()}, open(cp_path, "w"), indent=1)
            json.dump({str(c): v for c, v in class_params.items()}, open(done_path, "w"), indent=1)
        log.close()

    if parallel:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(args.parallel_classes) as stages:
            for f in [stages.submit(run_stage, k) for k in args.class_order]:
                f.result()       # re-raises a stage's exception
    else:
        for k in args.class_order:
            run_stage(k)
    print(f"per-class parameters -> {cp_path}")


# --------------------------------------------------------------------------- #
# JOINT mode (--joint): one CMA-ES over every class's parameters at once
# --------------------------------------------------------------------------- #
COUNT_SCALE = 0.15   # relative vehicle-step shortfall/excess in the bubble (sim/data - 1) that costs 1


def joint_space(s0_max: float) -> Dict[str, Tuple[float, float, float, bool]]:
    """class_param_space() for every class, names "c<k>.<param>"; s0's upper bound
    lowered to ``s0_max`` here only (PARAM_SPACE keeps 15 m, so existing class_params
    files with larger s0 still load unclipped in --evaluate / sim_demo)."""
    from vehicle_classes import CLASSES
    out = {}
    for c in CLASSES:
        for k, (lo, hi, dflt, log) in sic.class_param_space().items():
            if k == "s0_m":
                hi = min(hi, s0_max)
                dflt = min(dflt, hi)
            out[f"c{c}.{k}"] = (lo, hi, dflt, log)
    return out


def joint_split(flat: Dict[str, float]) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for name, v in flat.items():
        c, k = name.split(".", 1)
        out.setdefault(int(c[1:]), {})[k] = float(v)
    return out


def joint_flatten(class_params: Dict[int, Dict[str, float]], space) -> Dict[str, float]:
    """Per-class values as the joint space's names, clipped to its bounds."""
    out = {}
    for name, (lo, hi, _, _) in space.items():
        c, k = name.split(".", 1)
        out[name] = float(min(max(class_params[int(c[1:])][k], lo), hi))
    return out


def joint_objective(res: dict, class_weight: float, count_weight: float) -> dict:
    """aggregate (the weighted ds/tp/lc/sv mean, as every mode) + count_weight x the
    bubble's vehicle-step ratio term + class_weight x sum_k w_k class_k total, with w_k
    proportional to sqrt(class k's share of the data's vehicle-steps) and normalised so
    the weights sum to the number of classes (equal shares -> 1 each, as one sequential
    stage per class). sqrt: the rare classes (other truck ~1%, van ~3%) still count, but
    their noisy terms cannot drive the search. A class with data but no term
    (too few simulated steps) costs PENALTY."""
    cts = res.get("class_terms") or {}
    steps = {c: ct["steps_data"] for c, ct in cts.items() if ct is not None}
    total_steps = sum(steps.values())
    roots = {c: (n / total_steps) ** 0.5 for c, n in steps.items()} if total_steps > 0 else {}
    norm = sum(roots.values())
    w = {c: len(roots) * r / norm for c, r in roots.items()} if norm > 0 else {}
    class_sum = 0.0
    for c, ct in cts.items():
        if ct is None:
            class_sum += PENALTY
        else:
            class_sum += w.get(c, 1.0) * ct["total"]
    vs, vd = res["diag"].get("vehicle_steps_sim"), res["diag"].get("vehicle_steps_data")
    ratio = (vs / vd) if vs and vd else 0.0
    count = ((ratio - 1.0) / COUNT_SCALE) ** 2
    aggregate = res["objective"]
    return {"objective": aggregate + count_weight * count + class_weight * class_sum,
            "aggregate_objective": aggregate, "count_ratio": ratio, "count_term": count,
            "class_sum": class_sum, "class_weights": {str(c): round(v, 3) for c, v in w.items()}}


def run_joint(args, pool, batch, all_samples, metanet, weights) -> None:
    """Joint mode (module doc): every class's parameters in one CMA-ES study, warm-started
    from --init (or class_params.json / defaults), step size --sigma0 of each (normalised)
    range. Writes joint_best_batch.json (the best batch trial so far, per class) as it
    goes, and at the end re-scores the best --top on every sample into class_params.json."""
    import threading

    import optuna
    from vehicle_classes import CLASS_NAMES
    final_path = os.path.join(args.output_dir, "final_rescoring_joint.json")
    cp_path = os.path.join(args.output_dir, "class_params.json")
    if os.path.exists(final_path):
        print(f"joint study done earlier ({final_path}); class parameters in {cp_path}", flush=True)
        return
    if args.init:
        start = load_class_params(args.init)
    elif os.path.exists(cp_path):
        start = load_class_params(cp_path)
    else:
        start = load_class_params_default()
    space = joint_space(args.joint_s0_max)
    x0 = joint_flatten(start, space)
    clipped = {n: (start[int(n.split('.')[0][1:])][n.split('.', 1)[1]], v) for n, v in x0.items()
               if abs(start[int(n.split('.')[0][1:])][n.split('.', 1)[1]] - v) > 1e-12}
    if clipped:
        print("start values clipped to the joint bounds: " +
              ", ".join(f"{n} {a:.3g}->{b:.3g}" for n, (a, b) in clipped.items()), flush=True)
    json.dump({str(k): v for k, v in joint_split(x0).items()},
              open(os.path.join(args.output_dir, "class_params_start.json"), "w"), indent=1)
    print(f"=== joint: {len(space)} parameters ({len(set(n.split('.')[0] for n in space))} classes), "
          f"{args.trials} trials, batch {len(batch)}, sigma0 {args.sigma0}, popsize {args.popsize or 'default'}, "
          f"class weight {args.class_weight}, count weight {args.count_weight}, gap p25 weight "
          f"{args.gap_p25_weight}, s0 <= {args.joint_s0_max} m", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)   # its per-trial line lists all 84 parameters
    sampler = optuna.samplers.CmaEsSampler(x0=x0, sigma0=args.sigma0, seed=args.seed, n_startup_trials=1,
                                           popsize=args.popsize)
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name="sumo_idm_lc_joint",
                                storage=f"sqlite:///{os.path.join(args.output_dir, 'study_joint.db')}",
                                load_if_exists=True)
    if len(study.trials) == 0:
        study.enqueue_trial(x0)
    log = open(os.path.join(args.output_dir, "trials_joint.jsonl"), "a")
    lock = threading.Lock()
    best = {"value": min([t.value for t in study.trials if t.value is not None], default=float("inf"))}

    def run_score(cps, samples):
        res = score(pool, samples, None, metanet, weights, class_params=cps, gap_p25_weight=args.gap_p25_weight)
        res.update(joint_objective(res, args.class_weight, args.count_weight))
        return res

    def objective(trial):
        flat = {n: trial.suggest_float(n, lo, hi, log=lg) for n, (lo, hi, _, lg) in space.items()}
        cps = joint_split(flat)
        t = time.time()
        # res = run_score(cps, batch)
        tbatch, gen = trial_batch(trial, args, batch)
        res = run_score(cps, tbatch)
        for n in ("aggregate_objective", "count_ratio", "class_sum"):
            trial.set_user_attr(n, res[n])
        with lock:
            # log.write(json.dumps({"trial": trial.number, "params": {str(k): v for k, v in cps.items()},
            # (joint_best_batch.json below: with --resample-per-generation the best on ITS generation's batch)
            log.write(json.dumps({"trial": trial.number, "generation": gen,
                                  "params": {str(k): v for k, v in cps.items()},
                                  **{n: res.get(n) for n in ("objective", "aggregate_objective", "count_ratio",
                                                             "count_term", "class_sum", "class_weights", "parts",
                                                             "class_terms", "diag", "errors", "skipped",
                                                             "seconds")},
                                  "wall": time.time() - t}) + "\n")
            log.flush()
            if res["objective"] < best["value"]:
                best["value"] = res["objective"]
                json.dump({"trial": trial.number, "batch_objective": res["objective"],
                           **{str(k): v for k, v in cps.items()}},
                          open(os.path.join(args.output_dir, "joint_best_batch.json"), "w"), indent=1)
        parts_txt = " ".join(f"{n} {v:.3f}" for n, v in res["parts"].items() if v is not None)
        cls_txt = " ".join(f"{CLASS_NAMES[c][:4]} {ct['total']:.2f}" if ct else f"{CLASS_NAMES[c][:4]} -"
                           for c, ct in sorted((res.get("class_terms") or {}).items()))
        # status = f"{len(batch) - len(res['errors']) - len(res['skipped'])}/{len(batch)} scored"
        status = f"{len(tbatch) - len(res['errors']) - len(res['skipped'])}/{len(tbatch)} scored"
        if gen is not None:
            status += f", gen {gen} batch"
        if res["errors"]:
            status += f", {len(res['errors'])} FAILED"
        print(f"joint trial {trial.number}: {res['objective']:.4f} [agg {res['aggregate_objective']:.3f}: {parts_txt} | "
              f"count {res['count_ratio']:.3f} ({res['count_term']:.2f}) | classes {res['class_sum']:.2f}: {cls_txt}] "
              f"({status}, {time.time() - t:.0f} s); best so far {best['value']:.4f}", flush=True)
        return res["objective"]

    remaining = max(0, args.trials - len([t for t in study.trials if t.state.is_finished()]))
    study.optimize(objective, n_trials=remaining, n_jobs=args.parallel_trials)

    # the best few batch trials re-scored on every sample; the best becomes class_params.json
    # done = sorted([t for t in study.trials if t.value is not None], key=lambda t: t.value)[:args.top]
    done = final_candidates(study.trials, args.top, args.resample_per_generation)
    finals = []
    for t in done:
        cps = {c: _clip_to_space(p) for c, p in joint_split(t.params).items()}
        res = run_score(cps, all_samples)
        finals.append({"trial": t.number, "batch_objective": t.value, "full_objective": res["objective"],
                       **{n: res.get(n) for n in ("aggregate_objective", "count_ratio", "count_term", "class_sum",
                                                  "class_weights", "parts", "class_terms", "diag")},
                       "params": {str(k): v for k, v in cps.items()}, "errors": len(res["errors"])})
        print(f"joint trial {t.number}: batch {t.value:.4f} -> all {len(all_samples)} samples {res['objective']:.4f} "
              f"(aggregate {res['aggregate_objective']:.4f}, count {res['count_ratio']:.3f}, "
              f"classes {res['class_sum']:.3f})", flush=True)
    json.dump(finals, open(final_path, "w"), indent=1)
    if finals:
        win = min(finals, key=lambda f: f["full_objective"])
        json.dump(win["params"], open(cp_path, "w"), indent=1)
        print(f"joint: trial {win['trial']} -> {cp_path}", flush=True)
    log.close()


def load_class_params_default() -> Dict[int, Dict[str, float]]:
    from vehicle_classes import CLASSES
    # return {c: sic.default_params() for c in CLASSES}
    return {c: sic.default_class_params() for c in CLASSES}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=TRAIN_DAYS)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--batch", type=int, default=32, help="samples per trial (fixed, stratified)")
    p.add_argument("--trials", type=int, default=300)
    p.add_argument("--top", type=int, default=3, help="best trials re-scored on every sample at the end")
    p.add_argument("--weights", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0], metavar=("DS", "TP", "LC", "SV"))
    p.add_argument("--sampler", choices=["tpe", "cmaes"], default="tpe",
                   help="tpe: multivariate TPE; cmaes needs the 'cmaes' package")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--metanet-road2", default=METANET_RESULTS["2"],
                   help="per-lane METANET result giving the bubble's receiving capacity")
    p.add_argument("--metanet-road2-per-day", default=None,
                   help="instead of --metanet-road2: each day's own per-lane result, a glob pattern with {day} "
                        "and/or {mmdd}, e.g. 'run_data/lanes_eq5_{mmdd}_opt_curr3/lanes_joint_{day}_road2_*.json'")
    p.add_argument("--metanet-road2-from-dataset", action="store_true",
                   help="instead of --metanet-road2: each day's own stage-11 result in its _dc dataset "
                        "(metanet_lanes_core.day_metanet_result; ./metanet_calibration.sh makes them)")
    p.add_argument("--evaluate", default=None, help="score this parameter JSON on every sample and exit")
    p.add_argument("--output-dir", default=os.path.join(HERE, "run_data", "sumo_idm_lc_calibration"))
    p.add_argument("--classes", action="store_true",
                   help="per-class mode: each I-24 class its own parameter set, calibrated class by class (CMA-ES)")
    p.add_argument("--class-order", type=int, nargs="+", default=CLASS_ORDER)
    p.add_argument("--class-weight", type=float, default=1.0, help="weight of the stage class's own terms")
    p.add_argument("--init", default=None, help="per-class mode: starting parameters (flat or per-class JSON)")
    p.add_argument("--parallel-trials", type=int, default=1,
                   help="trials evaluated at once (each takes --batch workers' worth of samples)")
    p.add_argument("--parallel-classes", type=int, default=1,
                   help="per-class mode: class stages run at once, sharing --workers; each holds the other "
                        "classes at the first launch's values (class_params_base.json)")
    p.add_argument("--max-tasks-per-child", type=int, default=MAX_TASKS_PER_CHILD)
    p.add_argument("--joint", action="store_true",
                   help="joint mode: ONE CMA-ES over every class's parameters at once (warm start: --init)")
    p.add_argument("--joint-s0-max", type=float, default=5.0, help="joint mode: upper bound of every class's s0 (m)")
    # default 0 (2026-12-09 baseline): clipping every s0 to 5 m shortened the car gaps past the data's
    # (sedan median 1.89 -> 1.38 s vs 1.66) yet moved the bubble's vehicle-step ratio only 0.784 -> 0.798 --
    # the shortfall is supply (METANET / face spawning), which no driver parameter fixes; weighting it
    # would push the drivers to distort their gaps chasing it. Logged as a diagnostic either way.
    # p.add_argument("--count-weight", type=float, default=1.0,
    p.add_argument("--count-weight", type=float, default=0.0,
                   help="joint mode: weight of the bubble vehicle-step ratio term ((sim/data - 1) / COUNT_SCALE)^2")
    # p.add_argument("--gap-p25-weight", type=float, default=1.0,
    #                help="joint mode: weight of the class follower time-gap 25th percentile in the class terms")
    p.add_argument("--gap-p25-weight", type=float, default=1.0,
                   help="joint mode (and per-class mode with --stage-gap-p25): weight of the class follower "
                        "time-gap 25th percentile in the class terms")
    p.add_argument("--stage-gap-p25", action="store_true",
                   help="per-class mode: score the gap 25th percentile (at --gap-p25-weight) in the stages too")
    p.add_argument("--face-flux", choices=("metanet", "data", "metanet_diag"), default="metanet",
                   help="bubble face fluxes: METANET's (as before), the recorded vehicles' crossings of the "
                        "moving faces with no supply (data), or METANET's with the data's only logged "
                        "(metanet_diag)")
    p.add_argument("--seed-spacing", choices=("fd", "s0"), default="fd",
                   help="gap the bubble's initial seed requires between data vehicles: the canonical "
                        "triangular FD's jam gap (fd, 19.71 m, as before) or the candidate's s0 (s0)")
    p.add_argument("--coupling", choices=("legacy", "metanet"), default="legacy",
                   help="coupler coupling mode (coupling_modes.py): legacy (as before) or metanet -- per-class "
                        "seed/spawn gaps from the candidate's s0, local transition region, uncapped merge "
                        "ports; implies the s0 seed")
    p.add_argument("--sigma0", type=float, default=0.1,
                   help="joint mode: CMA-ES initial step size, as a fraction of each parameter's range")
    p.add_argument("--popsize", type=int, default=None, help="joint mode: CMA-ES population (default 4 + 3 ln n)")
    p.add_argument("--period-offsets", type=float, nargs="+", default=None,
                   help="sample period starts, seconds after each day's time_origin (10-minute periods). Default "
                        "1200 + 600 k, k = 0..20 (06:20-09:40 starts on the 2022 days, whose time_origin is 06:00). "
                        "The live days' time_origin is 05:30 and their data is alive from ~06:10-06:25: e.g. "
                        "3300 + 600 k for 06:25 starts")
    p.add_argument("--resample-per-generation", action="store_true",
                   help="per-class / joint mode: a fresh stratified --batch every CMA-ES generation (shared by "
                        "the generation's trials) instead of one fixed batch; the end re-scores the best trial "
                        "of each of the last --top generations")
    args = p.parse_args()
    # global FACE_FLUX, SEED_SPACING, COUPLING
    global FACE_FLUX, SEED_SPACING, COUPLING, PERIOD_OFFSETS
    if args.period_offsets is not None:            # else the module default (2022 days)
        PERIOD_OFFSETS = [float(o) for o in args.period_offsets]
    FACE_FLUX = args.face_flux
    SEED_SPACING = args.seed_spacing
    COUPLING = args.coupling
    os.makedirs(args.output_dir, exist_ok=True)
    weights = dict(zip(("ds", "tp", "lc", "sv"), args.weights))
    # metanet = {"2": args.metanet_road2}
    # metanet = (per_day_metanet(args.metanet_road2_per_day, args.days) if args.metanet_road2_per_day
    #            else {"2": args.metanet_road2})
    if args.metanet_road2_per_day and args.metanet_road2_from_dataset:
        raise SystemExit("--metanet-road2-per-day and --metanet-road2-from-dataset are alternatives")
    if args.metanet_road2_from_dataset:
        import metanet_lanes_core
        metanet = {d: {"2": os.path.relpath(metanet_lanes_core.day_metanet_result(d, "2"), HERE)} for d in args.days}
    elif args.metanet_road2_per_day:
        metanet = per_day_metanet(args.metanet_road2_per_day, args.days)
    else:
        metanet = {"2": args.metanet_road2}
    print("METANET per-lane results (bubble receiving capacity): " + json.dumps(metanet), flush=True)
    all_samples = [(d, o) for d in args.days for o in PERIOD_OFFSETS]
    # ctx = mp.get_context("spawn")
    # with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
    # with ProcessPoolExecutor(args.workers, mp_context=ctx, max_tasks_per_child=args.max_tasks_per_child) as pool:
    #   (deadlocks on Python 3.12.9 -- RecyclingPool replaces the pool between batches instead)
    with RecyclingPool(args.workers, args.max_tasks_per_child) as pool:
        if args.evaluate:
            raw = json.load(open(args.evaluate))
            if all(str(k).isdigit() for k in raw):          # per-class parameters
                cps = load_class_params(args.evaluate)
                t = time.time()
                # res = score(pool, all_samples, None, metanet, weights, class_params=cps)
                # --joint with --evaluate: also the joint mode's objective (p25 gap term, count term)
                res = score(pool, all_samples, None, metanet, weights, class_params=cps,
                            gap_p25_weight=args.gap_p25_weight if args.joint else 0.0)
                if args.joint:
                    res.update(joint_objective(res, args.class_weight, args.count_weight))
                    print(f"joint objective {res['objective']:.4f} (aggregate {res['aggregate_objective']:.4f}, "
                          f"count ratio {res['count_ratio']:.3f} -> {res['count_term']:.3f}, classes "
                          f"{res['class_sum']:.3f}, weights {res['class_weights']})", flush=True)
                res["params"] = {str(k): v for k, v in cps.items()}
                out = os.path.join(args.output_dir, "evaluation_" + "_".join(args.days) + "_"
                                   + os.path.basename(args.evaluate))
                json.dump(res, open(out, "w"), indent=1)
                # print(f"aggregate objective {res['objective']:.4f} on {len(all_samples)} samples, parts {res['parts']}, "
                print(f"aggregate objective {res.get('aggregate_objective', res['objective']):.4f} on "
                      f"{len(all_samples)} samples, parts {res['parts']}, "
                      f"{len(res['skipped'])} skipped, {len(res['errors'])} failed, {time.time() - t:.0f} s -> {out}")
                from vehicle_classes import CLASS_NAMES
                for c, ct in sorted((res.get("class_terms") or {}).items()):
                    print(f"   {CLASS_NAMES[c]:8s} {_fmt_class_term(ct)}")
                return
            params = dict(sic.default_params(), **raw)
            t = time.time()
            res = score(pool, all_samples, params, metanet, weights)
            res["params"] = params
            out = os.path.join(args.output_dir, "evaluation_" + os.path.basename(args.evaluate))
            json.dump(res, open(out, "w"), indent=1)
            print(f"objective {res['objective']:.4f} on {len(all_samples)} samples, parts {res['parts']}, "
                  f"{len(res['skipped'])} skipped (no vehicle to ride), {len(res['errors'])} failed, "
                  f"{time.time() - t:.0f} s -> {out}")
            return

        import optuna
        batch = stratified_batch(args.days, PERIOD_OFFSETS, args.batch, args.seed)
        # json.dump({"batch": batch, "weights": weights, "days": args.days, "metanet": metanet,
        #            "classes": args.classes, "class_order": args.class_order, "class_weight": args.class_weight,
        #            "init": args.init, "parallel_classes": args.parallel_classes},
        #           open(os.path.join(args.output_dir, "setup.json"), "w"), indent=1)
        json.dump({"batch": batch, "weights": weights, "days": args.days, "metanet": metanet,
                   "classes": args.classes, "class_order": args.class_order, "class_weight": args.class_weight,
                   "init": args.init, "parallel_classes": args.parallel_classes,
                   # (batch above: the fixed batch, unused by CMA trials with resample_per_generation)
                   "resample_per_generation": args.resample_per_generation, "gen_seed_stride": GEN_SEED_STRIDE,
                   "stage_gap_p25": args.stage_gap_p25, "face_flux": args.face_flux,
                   "seed_spacing": args.seed_spacing, "coupling": args.coupling,
                   "data_face_lag": sic.DATA_FACE_LAG, "period_offsets": PERIOD_OFFSETS,
                   "gap_p25_weight_stages": args.gap_p25_weight if (args.stage_gap_p25 and not args.joint) else 0.0,
                   **({"joint": True, "joint_s0_max": args.joint_s0_max, "count_weight": args.count_weight,
                       "count_scale": COUNT_SCALE, "gap_p25_weight": args.gap_p25_weight, "sigma0": args.sigma0,
                       "popsize": args.popsize, "trials": args.trials} if args.joint else {})},
                  open(os.path.join(args.output_dir, "setup.json"), "w"), indent=1)
        if args.joint:
            run_joint(args, pool, batch, all_samples, metanet, weights)
            return
        if args.classes:
            run_class_stages(args, pool, batch, all_samples, metanet, weights)
            return
        if args.sampler == "cmaes":
            sampler = optuna.samplers.CmaEsSampler(seed=args.seed, n_startup_trials=10)
        else:
            sampler = optuna.samplers.TPESampler(multivariate=True, seed=args.seed, n_startup_trials=20)
        study = optuna.create_study(direction="minimize", sampler=sampler, study_name="sumo_idm_lc",
                                    storage=f"sqlite:///{os.path.join(args.output_dir, 'study.db')}",
                                    load_if_exists=True)
        if len(study.trials) == 0:
            study.enqueue_trial(sic.default_params())
        log = open(os.path.join(args.output_dir, "trials.jsonl"), "a")

        def objective(trial):
            params = suggest(trial)
            t = time.time()
            res = score(pool, batch, params, metanet, weights)
            for k, v in res["parts"].items():
                trial.set_user_attr(k, v)
            log.write(json.dumps({"trial": trial.number, "params": params, **{k: res[k] for k in
                                  ("objective", "parts", "diag", "errors", "skipped", "seconds")},
                                  "wall": time.time() - t}) + "\n")
            log.flush()
            try:
                best_so_far = min(res["objective"], study.best_value)
            except ValueError:          # no finished trial yet
                best_so_far = res["objective"]
            parts_txt = " ".join(f"{k} {v:.3f}" for k, v in res["parts"].items() if v is not None)
            # print(f"trial {trial.number}: {res['objective']:.4f} [{parts_txt}] ({len(res['errors'])} failed, "
            #       f"{time.time() - t:.0f} s); best so far {best_so_far:.4f}", flush=True)
            status = f"{len(batch) - len(res['errors']) - len(res['skipped'])}/{len(batch)} samples scored"
            if res["skipped"]:
                status += f", {len(res['skipped'])} skipped (no recorded vehicle to ride)"
            if res["errors"]:
                status += f", {len(res['errors'])} FAILED (see trials.jsonl)"
            print(f"trial {trial.number}: {res['objective']:.4f} [{parts_txt}] ({status}, {time.time() - t:.0f} s); "
                  f"best so far {best_so_far:.4f}", flush=True)
            return res["objective"]

        remaining = max(0, args.trials - len([t for t in study.trials if t.state.is_finished()]))
        study.optimize(objective, n_trials=remaining)

        # re-score the best few on every sample
        done = sorted([t for t in study.trials if t.value is not None], key=lambda t: t.value)[:args.top]
        if not done:
            return
        finals = []
        for t in done:
            res = score(pool, all_samples, t.params, metanet, weights)
            finals.append({"trial": t.number, "batch_objective": t.value, "full_objective": res["objective"],
                           "parts": res["parts"], "diag": res["diag"], "params": t.params, "errors": len(res["errors"])})
            print(f"trial {t.number}: batch {t.value:.4f} -> all {len(all_samples)} samples {res['objective']:.4f} "
                  f"{res['parts']}", flush=True)
        json.dump(finals, open(os.path.join(args.output_dir, "final_rescoring.json"), "w"), indent=1)
        best = min(finals, key=lambda f: f["full_objective"])
        json.dump(best["params"], open(os.path.join(args.output_dir, "best_params.json"), "w"), indent=1)
        print(f"best: trial {best['trial']} -> {os.path.join(args.output_dir, 'best_params.json')}")


if __name__ == "__main__":
    main()
