"""Per-lane network METANET calibration with IPOPT over multiple shooting (2026-12-15).

The same model, data, parameters, bounds, start values and result format as
sim_calibration_metanet_lanes_full_forward.py (imported, not copied), with a different
optimiser: instead of Adam on a single-shooting rollout with truncated backpropagation,
IPOPT (interior point, through cyipopt) on a multiple-shooting formulation.

* Each window (default: the whole 210-min morning) is cut into N segments of
  ``--shooting-minutes`` (default 5 min = 150 steps of 2 s). Segment 0 starts from the
  observed state; segments 1..N-1 start from free shooting states (per-cell density and
  speed, origin queues). All segments are simulated as one batch by
  metanet_lanes_jax.make_loss(shoot_steps=...), so the sequential depth of a gradient is
  one segment: no gradient ever crosses 6300 steps (the 1e34 gradient norms), and nothing
  is truncated (the 5-min BPTT bias): within a segment the gradient is exact, and the
  segments are tied together by the continuity term instead of by detaching.
* IPOPT variables: every parameter as its fraction of its bound interval (true bounds,
  handled by the interior point; the forward fit's sigmoid flattens the gradient near a
  bound instead), the merge delta, the lane-change rates, and the shooting states.
  Hessian: limited-memory BFGS (``--lbfgs-history``). No learning rate.
* Continuity is a quadratic penalty mu * mean squared gap (make_loss's continuity, each
  state in eq. 5's / the queue unit), with mu stepped through ``--continuity-weights``:
  one IPOPT solve per value, each warm-started from the last (penalty continuation).
  Exact equality constraints (the paper's simultaneous approach) would need the
  segments' Jacobian w.r.t. ~2,000 parameters and ~600 start states per segment -- tens
  of millions of non-zeros -- every iteration; the penalty needs only one gradient.
* Parameters are judged by the TRUE eq. (5) of a single-shooting run over the whole
  window (as the forward fit's best / checkpoints), every ``--eval-every`` IPOPT
  iterations; the best is kept and written. The free-running report at the end is the
  forward fit's report_day, so the logs compare line for line.

IPOPT 3.11.9 (Ubuntu coinor-libipopt-dev, MUMPS) through cyipopt 1.8.0, installed in the
container 2026-12-15. Outputs as the forward fit: checkpoints/road<R>/best.json,
latest.json, <stage>/iter_<N>/checkpoint_road<R>.json, and
lanes_joint_<days>_road<R>_<tag>.json (sim_demo / the IDM calibration's
--metanet-road2-per-day pattern lanes_joint_{day}_road2_*.json finds it).

Usage (in the container, from /workspaces/i24motion_macro_micro)::

    python3.12 -u sim_calibration_metanet_network_full_ipopt.py --days 2022-12-02 --roads 2 \\
        --offset 1200 --hours 3.5 --origin-queue --rho-max-min 60 --output-dir run_data/<name>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import cyipopt
import numpy as np

import metanet_lanes_jax as mlj  # noqa: E402  (sets XLA's one-thread flags and x64 before jax is used)
import sim_calibration_metanet_lanes_full_forward as lf
import torch

net = lf.net
HERE = os.path.dirname(os.path.abspath(__file__))
FRAC_EPS = 1e-6           # parameter fractions kept in [eps, 1 - eps] (as LaneParams.raw_from)
# Shooting states are left unbounded (make_loss floors them at 0 inside the rollout): with a
# box on them the interior point's barrier pulled every state to its box's middle (smoke test
# 2026-12-15: rms gaps 78 veh/km and 96 km/h after 25 iterations, from the observed states).
INF = 1.0e20              # IPOPT's "no bound" (nlp_lower/upper_bound_inf default 1e19)
# IPOPT ends that --restarts restarts from the stage's best point: search direction too small (3),
# restoration phase failed (-2), error in step computation (-3)
RESTARTABLE = {3, -2, -3}
# --optimizer lbfgsb (scipy L-BFGS-B: projected bounds, no barrier; Wolfe line search): restart on
# converged (0: often a false "relative reduction" stop on this loss) and abnormal line search (2)
LBFGSB_RESTARTABLE = {0, 2}
LBFGSB_BAD_VALUE = 1.0e6  # L-BFGS-B's line search cannot take a nan: a blown-up rollout returns this


def solve_lbfgsb(prob_obj, x0, lb, ub, max_iter, args, attempt=0):
    """One scipy L-BFGS-B solve of prob_obj (the IPOPT problem's objective / gradient / on_iterate),
    from x0, within bounds lb/ub (IPOPT's +-INF = unbounded), up to max_iter iterations.
    Returns (x, status, message); status 99 = stopped by on_iterate (--max-hours)."""
    from scipy.optimize import Bounds, minimize

    # Objective scaling: L-BFGS-B's first step is a unit step along -gradient (its initial Hessian is
    # the identity), and the exact 210-min gradient at the Adam fit is ~6e9 (2026-12-16 trace: the first
    # trial put 2023 of 2111 parameters on a bound, eq5 4e37, and the line search gave up). Scale f and
    # its gradient so the first step moves no variable by more than --lbfgsb-init-step; later steps
    # take their scale from the curvature pairs, and the stopping tests are relative.
    prob_obj.objective(x0)
    g0 = np.abs(prob_obj.gradient(x0)).max()
    # restarts cycle the first step through init_step x 1, 0.1, 0.01, 1e-3: everything is deterministic,
    # so a restart from the same point with the same first step repeats the same failure exactly
    init_step = float(args.lbfgsb_init_step) * 0.1 ** (attempt % 4)
    s = init_step / g0 if np.isfinite(g0) and g0 > 0 else 1.0
    print(f"  lbfgsb: start |gradient|_inf {g0:.3g}, first step {init_step:.3g}, objective scaled by {s:.3g}",
          flush=True)

    # the best point EVALUATED (line-search trial points included): near the Adam fit eq. 5 varies by
    # ~5% between points 1e-9 apart (round-off chaos), so the best trial is often not an accepted iterate
    seen_best = {"val": float("inf"), "x": None}

    def fun(x):
        val = prob_obj.objective(x)
        grad = prob_obj.gradient(x)
        if not math.isfinite(val):
            return LBFGSB_BAD_VALUE * s, np.zeros_like(x)
        if val < seen_best["val"]:
            seen_best.update(val=val, x=x.copy())
        return val * s, grad * s

    k = {"it": 0}

    def callback(intermediate_result):
        k["it"] += 1
        if not prob_obj.on_iterate(k["it"], float(intermediate_result.fun) / s, np.array(intermediate_result.x)):
            raise StopIteration

    bounds = Bounds(np.where(lb <= -INF, -np.inf, lb), np.where(ub >= INF, np.inf, ub))
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds, callback=callback,
                   options={"maxiter": int(max_iter), "maxfun": 50 * int(max_iter), "maxcor": int(args.lbfgs_history),
                            "ftol": float(args.lbfgsb_ftol), "gtol": 0.0, "maxls": int(args.lbfgsb_maxls)})
    x_out = res.x
    if seen_best["x"] is not None and seen_best["val"] < float(prob_obj.objective(res.x)):
        x_out = seen_best["x"]
        print(f"  lbfgsb: returning the best evaluated point {seen_best['val']:.4g} (a line-search trial)", flush=True)
    return x_out, int(res.status), str(res.message)


def logit(f):
    return np.log(f / (1.0 - f))


def sigmoid(r):
    return 1.0 / (1.0 + np.exp(-r))


class Layout:
    """IPOPT's flat x <-> (parameter fractions, shooting states)."""

    def __init__(self, C: int, n_rate: int, B0: int, N: int, n_src: int, n_on: int):
        self.shapes = [("fp", (C, 7)), ("fmd", ()), ("frate", (n_rate,)), ("sr", (B0, N - 1, C)),
                       ("sv", (B0, N - 1, C)), ("swu", (B0, N - 1, n_src)), ("swo", (B0, N - 1, n_on))]
        self.sizes = [int(np.prod(s)) for _, s in self.shapes]
        self.n = sum(self.sizes)
        self.n_frac = self.sizes[0] + self.sizes[1] + self.sizes[2]

    def unpack(self, x):
        out, i = {}, 0
        for (name, shape), k in zip(self.shapes, self.sizes):
            out[name] = x[i:i + k].reshape(shape)
            i += k
        return out

    def pack(self, d):
        return np.concatenate([np.asarray(d[name], dtype=np.float64).reshape(-1) for name, _ in self.shapes])


class ShootingProblem:
    """cyipopt problem: bound-constrained, objective eq. 5 (+ terms) + mu * continuity."""

    def __init__(self, ms_vg, layout: Layout, mu: float, on_iterate, bad_gradient: str = "zero"):
        self.vg, self.L, self.mu, self.on_iterate = ms_vg, layout, float(mu), on_iterate
        self.bad_gradient = bad_gradient
        self._key, self._val, self._grad = None, None, None
        self.last_grad_x = None
        self.evals = 0
        self.bad_gradients = 0

    def _eval(self, x):
        key = x.tobytes()
        if key == self._key:
            return
        d = self.L.unpack(x)
        fp, fmd, fr = d["fp"], d["fmd"], d["frate"]
        val, g = self.vg(logit(fp), logit(fmd), logit(fr), d["sr"], d["sv"], d["swu"], d["swo"], self.mu)
        self.evals += 1
        val = float(val)
        g = [np.asarray(a, dtype=np.float64) for a in g]
        finite_grad = all(bool(np.all(np.isfinite(a))) for a in g)
        if not finite_grad:
            self.bad_gradients += 1
        # --bad-gradient zero (the first runs): non-finite gradient entries set to 0, the point kept --
        # the exact 6300-step gradient's overflowed entries then vanish and L-BFGS learns a wrong
        # curvature pair. --bad-gradient error: the point is an evaluation error (objective nan), so
        # the line search cuts back instead of accepting a point whose gradient it cannot use.
        g = [np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) for a in g]
        if not finite_grad and self.bad_gradient == "error":
            val = float("nan")
        # d raw / d f = 1 / (f (1 - f)): chain the raw-parameter gradient to the fractions
        g[0] = g[0] / (fp * (1.0 - fp))
        g[1] = g[1] / (fmd * (1.0 - fmd))
        g[2] = g[2] / (fr * (1.0 - fr))
        self._key = key
        # a blown-up rollout: IPOPT treats a non-finite objective as an evaluation error and
        # cuts the line-search step back
        self._val = val if math.isfinite(val) else float("nan")
        self._grad = self.L.pack(dict(zip([n for n, _ in self.L.shapes], g)))

    def objective(self, x):
        self._eval(x)
        return self._val

    def gradient(self, x):
        self._eval(x)
        # IPOPT asks for the gradient at accepted iterates only: this is the current iterate
        # (IPOPT 3.11 has no get_current_iterate)
        self.last_grad_x = x.copy()
        return self._grad

    def constraints(self, x):
        return np.zeros(0)

    def jacobian(self, x):
        return np.zeros(0)

    def jacobianstructure(self):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    def intermediate(self, alg_mod, iter_count, obj_value, *rest):
        return self.on_iterate(iter_count, obj_value, self.last_grad_x)


def calibrate_road(args, road: str) -> dict:
    configs = [json.load(open(os.path.join(net.CONFIG_DIR, f"{d}.json"))) for d in args.days]
    d_s = float(configs[0]["road_data"][road]["time_step"])
    topo = lf.LaneTopology(configs[0], road, d_s)
    topo.origin_queue = args.origin_queue
    lp = lf.LaneParams(topo, rho_max_min=args.rho_max_min, tau_max=args.tau_max)
    days = [lf.LaneDay(c, topo, args.offset, args.hours) for c in configs]
    print(f"road {road}: {topo.C} lane cells ({len(topo.loss_idx)} interior mainline), {len(topo.pa)} lane pairs, "
          f"{len(topo.stations)} stations, on-ramps {topo.onramps}; {len(days)} days x {days[0].K} steps of {d_s:g} s",
          flush=True)
    warm = net.pick_warm_start([args.init_from_lanes], road) if args.init_from_lanes else None
    if warm:
        raw0, md0, rate0 = lf.initial_from_lane_result(lp, topo, warm)
    else:
        merged = net.pick_warm_start([args.init_from], road) if args.init_from else None
        raw0, md0, rate0 = lf.initial_from_lane_merged(topo, lp, merged, args.rate_init, args.rho_max_init)

    # Window curriculum (--window-minutes 30 70 210, as the forward fit's stages; one value = the
    # first runs' single window): each window length is one stage, started from the previous
    # stage's best parameters, with its own windows batch, shooting states and losses. A stage's
    # best is judged by the true eq. 5 on that stage's windows; the result is the LAST stage's best
    # (the whole-morning window when the list ends in 210).
    li = topo.loss_idx
    scale = (max(float(d.v[1:, li].max()) for d in days), max(float(d.rho[1:, li].max()) for d in days),
             max(float((d.rho * d.v)[1:, li].max()) for d in days))
    multi_window = len(args.window_minutes) > 1
    qs = mlj.SHOOT_QUEUE_SCALE
    clipf = lambda f: np.clip(f, 2 * FRAC_EPS, 1 - 2 * FRAC_EPS)  # noqa: E731

    # checkpoints, in the forward fit's format (best.json / latest.json / <stage>/iter_<N>/)
    ck_root = os.path.join(args.output_dir, "checkpoints", f"road{road}")
    os.makedirs(ck_root, exist_ok=True)

    def write(path, doc):
        tmp = path + ".tmp"
        with open(tmp, "w") as h:
            json.dump(doc, h, indent=1)
        os.replace(tmp, path)

    t_start = time.time()
    history = []
    k_stage = 0
    start_eq5 = None
    timed_out = False
    for wi, wm in enumerate(args.window_minutes):
        wins, W = lf.windows_of(days, wm)
        # --shooting-minutes 0 (or >= the window's length): single shooting, IPOPT on the forward
        # fit's own objective -- the gradient through the whole window (--bptt-minutes 0, exact)
        # or truncated as the forward fit (then not the objective's gradient: the line search can
        # stall). The control for "IPOPT vs Adam" apart from "multiple vs single shooting".
        S = int(round(args.shooting_minutes * 60.0 / d_s)) if 0 < args.shooting_minutes < wm else W
        if W % S:
            raise SystemExit(f"shooting segment {args.shooting_minutes:g} min does not divide the "
                             f"{wm:g}-min window")
        single = S == W
        wb_np = {k: np.stack([w[k] for w in wins]) for k in ("rho", "v", "ramp_q", "ramp_v")}
        common = (topo, lp, wb_np, scale, net.FLOW_EPS, net.DENSITY_EPS, net.WEIGHTS, lf.RATE_BOUNDS, lf.MD_BOUNDS)
        jval, _, _, jstates = mlj.make_loss(*common, return_parts=True, return_states=True)
        if single:
            bptt = int(round(args.bptt_minutes * 60.0 / d_s)) if args.bptt_minutes > 0 else None
            jvg_ss = mlj.make_loss(*common, bptt_steps=bptt)[1]

            def vg_single(raw, md, rate, sr, sv, swu, swo, mu, jvg_ss=jvg_ss):
                val, g = jvg_ss(raw, md, rate)
                return val, (*g, sr * 0.0, sv * 0.0, swu * 0.0, swo * 0.0)
            ms = {"vg": vg_single, "N": 1}
        else:
            ms = mlj.make_loss(*common, shoot_steps=S)
        N, B0 = ms["N"], len(wins)
        n_src, n_on = len(topo.sources), len(topo.onramps)
        L = Layout(topo.C, lp.n_rate, B0, N, n_src, n_on)

        # start: parameter fractions from the start values (stage 1) or the last stage's best,
        # shooting states as the forward fit's --shooting-init (data: the observed state; sim: the
        # start parameters' free run; queues always from the free run)
        r0n, m0n, q0n = (np.asarray(x.numpy() if hasattr(x, "numpy") else x) for x in (raw0, md0, rate0))
        rr, vv, wu, wo = (np.asarray(a) for a in jstates(r0n, m0n, q0n))
        idx = np.arange(1, N) * S
        if args.shooting_init == "sim":
            sr0, sv0 = rr[:, idx - 1], vv[:, idx - 1]
        else:
            sr0, sv0 = wb_np["rho"][:, idx], wb_np["v"][:, idx]
        x = L.pack({"fp": clipf(sigmoid(r0n)), "fmd": clipf(sigmoid(m0n)), "frate": clipf(sigmoid(q0n)),
                    "sr": sr0 / scale[1], "sv": sv0 / scale[0], "swu": wu[:, idx - 1] / qs,
                    "swo": wo[:, idx - 1] / qs})
        lb = np.concatenate([np.full(L.n_frac, FRAC_EPS), np.full(L.n - L.n_frac, -INF)])
        ub = np.concatenate([np.full(L.n_frac, 1 - FRAC_EPS), np.full(L.n - L.n_frac, INF)])

        def raw_of(xv, L=L):
            d = L.unpack(xv)
            return logit(d["fp"]), logit(np.asarray(d["fmd"])), logit(d["frate"])

        def true_eq5(xv, jval=jval, raw_of=raw_of):
            val = float(jval(*raw_of(xv)))
            return val if math.isfinite(val) else float("inf")

        def ms_status(xv, mu, single=single, ms=ms, L=L, raw_of=raw_of, true_eq5=true_eq5):
            if single:          # no segments: the whole-window eq. 5, no gaps
                return [true_eq5(xv), 0.0, 0.0, 0.0, 0.0]
            d = L.unpack(xv)
            return [float(a) for a in ms["parts"](*raw_of(xv), d["sr"], d["sv"], d["swu"], d["swo"])]

        def result_of(xv, raw_of=raw_of):
            return lf.to_result(topo, lp, *(torch.tensor(a) for a in raw_of(xv)))

        stage_eq5 = true_eq5(x)
        if start_eq5 is None:
            start_eq5 = stage_eq5
        best = {"loss": stage_eq5, "x": x.copy(), "stage": k_stage, "it": 0}
        print(f"road {road}: window stage {wi + 1}/{len(args.window_minutes)} ({wm:g} min): {B0} window(s) of {W} "
              f"steps, {N} shooting segments of {S} steps; {L.n} IPOPT variables ({L.n_frac} parameter fractions, "
              f"{L.n - L.n_frac} shooting states); start true eq5 {stage_eq5:.4g}", flush=True)

        # single shooting has no continuity term: one solve (the first weight)
        weights = args.continuity_weights[:1] if single else args.continuity_weights
        for mu in weights:
            k_stage += 1
            si = k_stage - 1
            stage = f"{k_stage:02d}" + (f"_w{wm:g}" if multi_window else "") + f"_mu{mu:g}"
            t_stage = time.time()
            seen = {"it": 0, "base": 0, "since_best": 0, "stage_best": float("inf")}

            def on_iterate(it, obj, xv, mu=mu, si=si, stage=stage, seen=seen, wm=wm, true_eq5=true_eq5,
                           ms_status=ms_status, result_of=result_of, best=best):
                seen["it"] = it
                itg = seen["base"] + it        # iterations over this weight's restarts
                if xv is None or it == 0 or it % args.eval_every:
                    return True
                e5 = true_eq5(xv)
                seen["stage_best"] = min(seen["stage_best"], e5)
                if e5 < best["loss"]:
                    best.update(loss=e5, x=xv.copy(), stage=si + 1, it=itg)
                    write(os.path.join(ck_root, "best.json"),
                          {"road_id": road, "days": args.days, **result_of(xv),
                           "checkpoint": {"stage": si + 1, "window_minutes": wm, "mu": mu,
                                          "best_loss": e5, "as_of_iteration": itg}})
                doc = {"road_id": road, "days": args.days, **result_of(xv),
                       "checkpoint": {"stage": si + 1, "window_minutes": wm, "mu": mu, "iteration": itg,
                                      "loss_at_iteration": e5, "best_loss_in_stage": best["loss"],
                                      "shooting_objective": float(obj),
                                      "written": time.strftime("%Y-%m-%d %H:%M:%S")}}
                folder = os.path.join(ck_root, stage, f"iter_{itg:05d}")
                os.makedirs(folder, exist_ok=True)
                write(os.path.join(folder, f"checkpoint_road{road}.json"), doc)
                write(os.path.join(ck_root, "latest.json"), doc)
                if it % (5 * args.eval_every) == 0:
                    st = ms_status(xv, mu)
                    print(f"road {road} w{wm:g} mu {mu:g} it {itg}: true eq5 {e5:.4g} (best {best['loss']:.4g}) | "
                          f"shooting objective {obj:.4g}: segments eq5 {st[0]:.4g}, continuity {st[1]:.3g}, rms gap "
                          f"{st[2]:.2f} veh/km {st[3]:.2f} km/h {st[4]:.2f} veh | {time.time() - t_start:.0f} s",
                          flush=True)
                if args.max_hours and time.time() - t_start > args.max_hours * 3600.0:
                    print(f"road {road}: --max-hours {args.max_hours:g} reached, stopping", flush=True)
                    return False
                return True

            ms_start = ms_status(x, mu)
            evals = bad = 0
            # --restarts: IPOPT stopped by a failed line search / restoration (the exact long-horizon
            # gradient's usual end) is restarted from this stage's best point with a fresh L-BFGS
            # memory and barrier, on the weight's remaining iteration budget
            for attempt in range(1 + args.restarts):
                prob_obj = ShootingProblem(ms["vg"], L, mu, on_iterate, bad_gradient=args.bad_gradient)
                budget = max(1, int(args.iters_per_weight) - seen["base"])
                seen["it"] = 0
                if args.optimizer == "lbfgsb":
                    x_end, status, msg = solve_lbfgsb(prob_obj, x, lb, ub, budget, args, attempt=attempt)
                    restartable = status in LBFGSB_RESTARTABLE
                else:
                    prob = cyipopt.Problem(n=L.n, m=0, problem_obj=prob_obj, lb=lb, ub=ub, cl=[], cu=[])
                    prob.add_option("hessian_approximation", "limited-memory")
                    prob.add_option("limited_memory_max_history", int(args.lbfgs_history))
                    prob.add_option("limited_memory_update_type", args.lbfgs_update)
                    prob.add_option("max_iter", budget)
                    prob.add_option("tol", float(args.tol))
                    prob.add_option("print_level", int(args.print_level))
                    prob.add_option("print_frequency_iter", int(args.eval_every))
                    prob.add_option("mu_strategy", args.barrier_strategy)
                    # a small initial barrier: the default 0.1 drags every parameter fraction toward 0.5
                    prob.add_option("mu_init", float(args.barrier_init))
                    if args.bound_push is not None:
                        # IPOPT moves the start point bound_push (default 0.01) inside its bounds: a warm
                        # start's pinned parameters move with it (2026-12-15: Adam fit 0.0894 -> 0.110)
                        prob.add_option("bound_push", float(args.bound_push))
                        prob.add_option("bound_frac", float(args.bound_push))
                    if args.no_watchdog:
                        # the watchdog accepts a trial point unchecked after 10 shortened steps in a row
                        # (warm _b9 run 2026-12-15: 0.0873 -> 0.094 and never back)
                        prob.add_option("watchdog_shortened_iter_trigger", 0)
                    prob.add_option("sb", "yes")
                    x_end, info = prob.solve(x)
                    status = int(info["status"])
                    msg = info["status_msg"].decode() if isinstance(info["status_msg"], bytes) else str(info["status_msg"])
                    restartable = status in RESTARTABLE
                evals += prob_obj.evals
                bad += prob_obj.bad_gradients
                seen["base"] += seen["it"]
                timed_out = bool(args.max_hours and time.time() - t_start > args.max_hours * 3600.0)
                if np.all(np.isfinite(x_end)):
                    x = np.clip(x_end, lb, ub)
                if (timed_out or not restartable or attempt == args.restarts
                        or seen["base"] >= args.iters_per_weight):
                    break
                e5_here = true_eq5(x)
                if best["loss"] < e5_here:
                    x = best["x"].copy()
                print(f"road {road} w{wm:g} mu {mu:g}: {args.optimizer} {msg!r} at iteration {seen['base']} (true eq5 "
                      f"{e5_here:.4g}); restart {attempt + 1}/{args.restarts} from the stage's best "
                      f"{min(best['loss'], e5_here):.4g}", flush=True)
            e5_end = true_eq5(x)
            if e5_end < best["loss"]:
                best.update(loss=e5_end, x=x.copy(), stage=si + 1, it=seen["base"])
                write(os.path.join(ck_root, "best.json"),
                      {"road_id": road, "days": args.days, **result_of(x),
                       "checkpoint": {"stage": si + 1, "window_minutes": wm, "mu": mu,
                                      "best_loss": e5_end, "as_of_iteration": seen["base"]}})
            ms_end = ms_status(x, mu)
            names = ["segments_eq5", "continuity", "rms_gap_rho_veh_km", "rms_gap_v_kmh", "rms_gap_queue_veh"]
            history.append({"window_minutes": wm, "continuity_weight": mu, "iterations": seen["base"],
                            "objective_evaluations": evals, "non_finite_gradients": bad, "restarts": attempt,
                            "ipopt_status": status, "ipopt_message": msg, "true_eq5_end": e5_end,
                            "best_true_eq5": best["loss"], "shooting_start": dict(zip(names, ms_start)),
                            "shooting_end": dict(zip(names, ms_end)), "seconds": round(time.time() - t_stage, 1)})
            print(f"road {road} stage w{wm:g} mu {mu:g}: {args.optimizer} {msg!r} after {seen['base']} iterations ({evals} "
                  f"evaluations, {bad} non-finite gradients, {attempt} restarts); true eq5 {e5_end:.4g} (best "
                  f"{best['loss']:.4g}); rms gap {ms_end[2]:.2f} veh/km {ms_end[3]:.2f} km/h {ms_end[4]:.2f} veh; "
                  f"{time.time() - t_stage:.0f} s", flush=True)
            if timed_out:
                break
        # the next window stage starts from this stage's best parameters
        raw0, md0, rate0 = raw_of(best["x"])
        if timed_out:
            break

    xb = tuple(torch.tensor(a) for a in raw_of(best["x"]))
    res = {"road_id": road, "days": args.days, "model": "per-lane network METANET (IPOPT, multiple shooting)",
           "window": {"offset_s": args.offset, "hours": args.hours}, "origin_queue": args.origin_queue,
           "grid": {"cell_length_m": "network.json", "time_step_s": d_s, "cells": topo.ids},
           "optimiser": {"method": "IPOPT (cyipopt, limited-memory BFGS) over multiple shooting, penalty continuation",
                         "window_minutes": args.window_minutes, "shooting_minutes": args.shooting_minutes,
                         "optimizer": args.optimizer, "lbfgs_update": args.lbfgs_update,
                         "no_watchdog": args.no_watchdog, "lbfgsb_maxls": args.lbfgsb_maxls,
                         "lbfgsb_ftol": args.lbfgsb_ftol,
                         "bptt_minutes": args.bptt_minutes, "bad_gradient": args.bad_gradient,
                         "restarts": args.restarts, "segments": N, "shooting_init": args.shooting_init,
                         "continuity_weights": args.continuity_weights, "iters_per_weight": args.iters_per_weight,
                         "lbfgs_history": args.lbfgs_history, "tol": args.tol, "eval_every": args.eval_every,
                         "init_from": args.init_from, "init_from_lanes": args.init_from_lanes,
                         "rho_max_min": args.rho_max_min, "tau_max": args.tau_max,
                         "start_true_eq5": start_eq5, "best_true_eq5": best["loss"],
                         "best_at": {"stage": best["stage"], "iteration": best["it"]}, "stages": history,
                         "seconds": round(time.time() - t_start, 1)},
           **lf.to_result(topo, lp, *xb), "report": {}}
    for day, cfg_day in zip(days, args.days):
        res["report"][cfg_day] = lf.report_day(topo, lp, day, xb, f"{cfg_day} road {road}")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=["2022-12-02"])
    p.add_argument("--roads", nargs="+", default=["2"])
    p.add_argument("--offset", type=float, default=1200.0)
    p.add_argument("--hours", type=float, default=3.5)
    p.add_argument("--origin-queue", action="store_true")
    p.add_argument("--init-from", default=None, help="lane-merged result to project start values from")
    p.add_argument("--init-from-lanes", default=None, help="per-lane result to start from")
    p.add_argument("--rate-init", type=float, default=0.2, help="start lane-change rate (1/s)")
    p.add_argument("--rho-max-init", type=float, default=120.0)
    p.add_argument("--rho-max-min", type=float, default=40.0, help="lower bound on rho_max (veh/km/lane)")
    p.add_argument("--tau-max", type=float, default=None, help="upper bound on tau (s)")
    # p.add_argument("--window-minutes", type=float, default=210.0, help="window length (the whole morning: 210)")
    p.add_argument("--window-minutes", type=float, nargs="+", default=[210.0],
                   help="window length(s) in minutes; several = a curriculum of stages (e.g. 30 70 210), "
                        "each started from the last one's best (the whole morning: 210)")
    p.add_argument("--shooting-minutes", type=float, default=5.0,
                   help="shooting segment length (minutes); 0 = single shooting (IPOPT on the whole-window rollout)")
    p.add_argument("--bptt-minutes", type=float, default=0.0,
                   help="single shooting only: truncate the gradient every N minutes (0 = exact gradient)")
    p.add_argument("--shooting-init", choices=["data", "sim"], default="data",
                   help="segment start states: the observed state, or the start parameters' free run")
    p.add_argument("--continuity-weights", type=float, nargs="+", default=[1.0, 10.0, 100.0, 1000.0],
                   help="continuity penalty weights, one IPOPT solve each, in order (penalty continuation)")
    p.add_argument("--iters-per-weight", type=int, default=1000,
                   help="IPOPT max_iter per continuity weight (per window stage; shared by its restarts)")
    p.add_argument("--optimizer", choices=["ipopt", "lbfgsb"], default="ipopt",
                   help="ipopt (interior point, barrier on the bounds) or lbfgsb (scipy L-BFGS-B: bounds by "
                        "projection, no barrier, Wolfe line search); same objective, stages, checkpoints, restarts")
    p.add_argument("--lbfgsb-maxls", type=int, default=20, help="lbfgsb: max line-search steps per iteration")
    p.add_argument("--lbfgsb-init-step", type=float, default=1e-3,
                   help="lbfgsb: objective scaled so the first step moves no variable (a bound fraction) "
                        "by more than this")
    p.add_argument("--lbfgsb-ftol", type=float, default=1e-12,
                   help="lbfgsb: stop when the relative reduction of f falls below this (then --restarts)")
    p.add_argument("--lbfgs-update", choices=["bfgs", "sr1"], default="bfgs",
                   help="ipopt: limited_memory_update_type (sr1 allows negative curvature)")
    p.add_argument("--no-watchdog", action="store_true",
                   help="ipopt: watchdog_shortened_iter_trigger 0 (never accept a trial point unchecked)")
    p.add_argument("--bad-gradient", choices=["zero", "error"], default="zero",
                   help="a non-finite gradient: zero its entries and keep the point (the first runs), or "
                        "treat the point as an evaluation error so the line search cuts back")
    p.add_argument("--restarts", type=int, default=0,
                   help="restart IPOPT from the stage's best point after a failed line search / restoration, "
                        "up to N times per weight (fresh L-BFGS memory and barrier)")
    p.add_argument("--lbfgs-history", type=int, default=20, help="IPOPT limited_memory_max_history")
    p.add_argument("--tol", type=float, default=1e-6, help="IPOPT tol")
    # 1e-4 is NOT small for these fits (2026-12-15): the barrier -mu * sum(log slack) over 2111 bounded
    # fractions, many pinned at a bound, is O(1) -- ten times eq. 5 -- and the monotone strategy only
    # lowers mu when the barrier problem converges, which this nonsmooth loss never does. IPOPT then
    # minimised eq5 + barrier: a warm start from the Adam fit went 0.110 -> 0.935 in one accepted
    # step, as the barrier pulled the pinned parameters off their bounds. Use ~1e-9.
    p.add_argument("--barrier-init", type=float, default=1e-4, help="IPOPT mu_init (initial barrier parameter)")
    p.add_argument("--bound-push", type=float, default=None,
                   help="IPOPT bound_push and bound_frac (how far the start point is moved inside its bounds; "
                        "IPOPT default 0.01); ~1e-9 for a warm start")
    # monotone: 30-min smoke test 2026-12-15, best true eq5 0.43 vs 0.64 with adaptive (which raised
    # the barrier back to ~0.2 after the continuity weight changed)
    p.add_argument("--barrier-strategy", choices=["monotone", "adaptive"], default="monotone",
                   help="IPOPT mu_strategy")
    p.add_argument("--print-level", type=int, default=5, help="IPOPT print_level (0 = silent)")
    p.add_argument("--eval-every", type=int, default=10,
                   help="true single-shooting eq. 5 (best / checkpoints) every N IPOPT iterations")
    p.add_argument("--max-hours", type=float, default=0.0, help="stop after this many hours (0 = no limit)")
    p.add_argument("--output-dir", default=os.path.join(HERE, "run_data", "calibration_metanet_lanes_ipopt"))
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    tag = (f"L100_dt2_lanes_{args.optimizer}_{'-'.join(f'{w:g}' for w in args.window_minutes)}min"
           + (f"_ms{args.shooting_minutes:g}" if 0 < args.shooting_minutes < args.window_minutes[-1] else "_ss")
           + (f"_bptt{args.bptt_minutes:g}" if args.bptt_minutes > 0 else "")
           + ("_queue" if args.origin_queue else "")
           + (f"_rhomax{args.rho_max_min:g}" if args.rho_max_min != 40.0 else "")
           + (f"_taumax{args.tau_max:g}" if args.tau_max is not None else ""))
    for road in args.roads:
        res = calibrate_road(args, road)
        out = os.path.join(args.output_dir, f"lanes_joint_{'+'.join(args.days)}_road{road}_{tag}.json")
        with open(out, "w") as h:
            json.dump(res, h, indent=1)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
