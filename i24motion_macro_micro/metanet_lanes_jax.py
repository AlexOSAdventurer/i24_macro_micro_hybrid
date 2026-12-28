"""JAX backend of sim_calibration_metanet_lanes_full_forward.py: the per-lane
simulator (simulate) and eq. (5), one jit-compiled lax.scan over the steps, the same
arithmetic as the PyTorch reference (which is itself checked against simulation.py).
One core per job (XLA threading is slower on these small arrays).
"""
from __future__ import annotations

import os

# os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
# METANET_LANES_JAX_DEVICES=N (set by the calibrator's --day-parallel N before the first jax import) splits
# the CPU into N XLA devices, so make_loss_parallel can run N window shards at once, one core each.
_XLA_FLAGS = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
_N_DEVICES = int(os.environ.get("METANET_LANES_JAX_DEVICES", "0") or 0)
if _N_DEVICES > 1:
    # _XLA_FLAGS += f" --xla_force_host_platform_device_count={_N_DEVICES}"
    # first: XLA stops parsing at the bare "intra_op_parallelism_threads=1" token, so a flag after it is ignored
    _XLA_FLAGS = f"--xla_force_host_platform_device_count={_N_DEVICES} " + _XLA_FLAGS
os.environ.setdefault("XLA_FLAGS", _XLA_FLAGS)

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def lane_terms(topo, lp, weights: dict, emp: dict, d_s: float) -> dict:
    """The optional terms' constants for make_loss(terms=...): ``weights`` wave, speed,
    dist, smooth; ``emp`` the data side from the PyTorch script's wave_terms_data (torch
    tensors or None per term)."""
    import sim_calibration_metanet_lanes_full_forward as lf
    import sim_calibration_metanet_network_full_forward as fw
    cv = lambda x: None if x is None else tuple(np.asarray(a.detach().numpy() if hasattr(a, "detach") else a)  # noqa: E731
                                                for a in x)
    return {"weights": dict(weights), "emp": {k: cv(emp[k]) for k in ("wave", "speed", "dist", "rough", "free")
                                              if k in emp},
            "gap": emp["gap"], "lowpass_k": emp.get("lowpass_k", 0), "tri": topo.tri, "rough_cells": topo.rough_cells,
            "fw": fw, "xsec_M": topo.xsec_M, "xsec_eps": lf.XSEC_EPS, "sm_a": topo.sm_a, "sm_b": topo.sm_b,
            "rate_bounds": lf.RATE_BOUNDS, "smooth_scale": fw.SMOOTH_REF_M / topo.xsec_m, "d_s": d_s,
            "entry_scale": lf.ENTRY_SCALE_VEH_H}


SHOOT_QUEUE_SCALE = 100.0     # veh: the origin-queue shooting states' unit (rho, v use eq. 5's maxima)
# The data term make_loss builds (read when make_loss is called; the calibrator's --loss sets it):
#   "original"    eq. 5, W_v ((v-v_o)/vmax)^2 + W_rho ((rho-rho_o)/rhomax)^2 + W_q ((q-q_o)/qmax)^2, mean
#                 over windows, steps and scored cells
#   "wasserstein" W_v W1(v, v_o)/vmax + W_rho W1(rho, rho_o)/rhomax + W_q W1(q, q_o)/qmax, with W1 the 1-D
#                 Wasserstein distance between the simulated and observed values of one scored cell over one
#                 window's steps (equal sample counts: mean |sorted - sorted|), mean over windows and cells.
#                 Same weights and scales as eq. 5; unsquared (W1 is a distance in the variable's units).
LOSS = "original"


# def wasserstein_1d(a, b):
#     """W1 between the empirical distributions of a and b over axis 1 (steps), per window and cell: [B, C]."""
#     return jnp.abs(jnp.sort(a, axis=1) - jnp.sort(b, axis=1)).mean(1)
def wasserstein_1d(a, b_sorted):
    """W1 between the empirical distributions of a and b over axis 1 (steps), per window and cell: [B, C].
    ``b_sorted`` (the observations) comes pre-sorted along axis 1 -- sorted once in numpy, as XLA would
    otherwise constant-fold that sort at every compile (~10 s each)."""
    return jnp.abs(jnp.sort(a, axis=1) - b_sorted).mean(1)


def make_loss(topo, lp, wb_np: dict, scale, flow_eps: float, density_eps: float, weights: dict,
              rate_bounds, md_bounds, bptt_steps=None, terms=None, return_parts=False,
              return_states=False, shoot_steps=None):
    """Jitted (value, value_and_grad) of eq. (5) in raw parameters (raw [C, 7], md_raw,
    rate_raw [stations]) for one stage's window batch (numpy arrays rho, v [B, T+1, C],
    ramp_q, ramp_v [B, T+1, R]).

    ``terms`` (lane_terms) adds the cross-section wave terms and the per-lane smoothness,
    as total_loss in the PyTorch script; ``return_parts`` also returns a jitted
    parts(raw, md_raw, rate_raw) -> [eq5, wave, wave speed, speed dist, smooth].
    ``return_states`` appends a jitted states(raw, md_raw, rate_raw) -> (rho, v, w_up, w_on)
    [B, T, .] after every step (index k = time k+1), for multiple-shooting start values.

    Multiple shooting (``shoot_steps`` = S, dividing T): each window is cut into N = T/S
    segments simulated as one batch of B*N independent rollouts. Segment 0 starts from the
    window's observed state (as now); segments 1..N-1 start from free shooting states
    sr, sv [B, N-1, C] (rho / rho_max, v / v_max, eq. 5's scale) and swu [B, N-1, sources],
    swo [B, N-1, on-ramps] (origin queues / SHOOT_QUEUE_SCALE). Continuity: equally weighted
    mean squared gaps (rho, v, queues, each in its unit) between each segment's end state and
    the next segment's start. Gradients only ever cross S steps (bptt_steps is ignored). At zero gap the
    segments are one trajectory and the eq. 5 part equals the single-shooting eq. 5.
    Returns {"vg": value_and_grad(raw, md_raw, rate_raw, sr, sv, swu, swo, mu) of
    loss + mu * continuity (argnums 0-6), "parts": (...) -> [eq5, continuity, rms rho gap
    veh/km, rms v gap km/h, rms queue gap veh], "N": N} instead of the tuple."""
    if shoot_steps:
        S = int(shoot_steps)
        B0, T1_0 = wb_np["rho"].shape[:2]
        if (T1_0 - 1) % S:
            raise ValueError(f"shooting segment of {S} steps does not divide the {T1_0 - 1}-step window")
        N = (T1_0 - 1) // S
        seg = lambda x: np.stack([np.asarray(x)[:, j * S:(j + 1) * S + 1] for j in range(N)], 1).reshape(  # noqa: E731
            (B0 * N, S + 1) + np.asarray(x).shape[2:])
        wb_np = {k: seg(x) for k, x in wb_np.items()}
        bptt_steps = None
    t = topo
    d_s = t.d_s
    dh = d_s / 3600.0
    C = t.C
    a = jnp.asarray
    L = a(t.L)
    lo, hi = a(lp.lo.numpy()), a(lp.hi.numpy())
    e_src, e_dst, e_sh = a(t.e_src), a(t.e_dst), a(t.e_share)
    bnd = a(np.array(t.boundary, dtype=int))
    srcs = a(np.array(t.sources, dtype=int))
    succ_of_src = a(np.array([t.e_dst[t.e_src == s][0] for s in t.sources], dtype=int))
    on = a(t.on_idx)
    no_succ = a(t.no_succ)
    single_up, multi_up = a(t.up_mode == 1), a(t.up_mode == 2)
    single_dn, multi_dn = a(t.dn_mode == 1), a(t.dn_mode == 2)
    up_single, dn_single = a(t.up_single), a(t.dn_single)
    dx_up, dx_dn = a(t.dx_up), a(t.dx_dn)
    pm_s, pm_d = a(t.pm[0]), a(t.pm[1])
    pr_s, pr_d = a(t.pr[0]), a(t.pr[1])
    sm_s, sm_d = a(t.sm[0]), a(t.sm[1])
    has_rp = a(t.has_ramp_pred)
    pa, pb, pov = a(t.pa), a(t.pb), a(t.pov)
    prate_a, prate_b, lam_def = a(t.prate_a), a(t.prate_b), a(t.lam_default)
    ma, mb = a(t.pmand_a), a(t.pmand_b)
    me, mo, md_d, mkind, mbeta, mov = a(t.m_e), a(t.m_o), a(t.m_d), a(t.m_kind), a(t.m_beta), a(t.m_ov)
    mx = a(t.m_xsec)
    has_m = len(t.m_e) > 0
    div = [{"beta": float(g["beta"]), "x": a(g["x_idx"]), "ded": a(g["dedicated"]), "n_ded": len(g["dedicated"]),
            "us": a(np.array([u for u, _, _ in g["splitting"]], dtype=int)),
            "edges": [(a(np.array(tr, dtype=int)), a(np.array(ot, dtype=int))) for _, tr, ot in g["splitting"]]}
           for g in getattr(t, "diverges", [])]
    queue = bool(t.origin_queue)
    li = a(t.loss_idx)
    w = {k: a(v) for k, v in wb_np.items()}
    B, T1, _ = wb_np["rho"].shape
    T = T1 - 1
    vmax, rmax_s, qmax = scale
    W = weights
    loss_kind = LOSS
    if loss_kind not in ("original", "wasserstein"):
        raise ValueError(f"metanet_lanes_jax.LOSS: unknown loss {loss_kind!r}")
    if loss_kind == "wasserstein":                 # observed distributions, sorted over the steps once
        _li = np.asarray(t.loss_idx)
        _ro, _vo = np.asarray(wb_np["rho"])[:, 1:, _li], np.asarray(wb_np["v"])[:, 1:, _li]
        ws_r, ws_v, ws_q = (a(np.sort(x, axis=1)) for x in (_ro, _vo, _ro * _vo))

    def scat(idx, vals):
        return jnp.zeros((B, C)).at[:, idx].add(vals)

    # def simulate(p, md, rate):
    def simulate(p, md, rate, init=None):
        tau, eta, kap, vf, rc, alpha, rmx = (p[:, j] for j in range(7))
        cap = rc * vf * jnp.exp(-1.0 / alpha)
        gap_c = jnp.maximum(rmx - rc, 1e-6)
        ra = jnp.where(prate_a >= 0, rate[jnp.maximum(prate_a, 0)], lam_def)
        rb = jnp.where(prate_b >= 0, rate[jnp.maximum(prate_b, 0)], lam_def)
        prate = 0.5 * (ra + rb)

        def step(carry, xs):
            rho, v, w_up, w_on = carry
            k, rho_k, v_k, rho_k1, v_k1, rq, rv = xs
            if bptt_steps:
                cut = (k > 0) & (k % bptt_steps == 0)
                sg = jax.lax.stop_gradient
                rho, v = jnp.where(cut, sg(rho), rho), jnp.where(cut, sg(v), v)
                w_up, w_on = jnp.where(cut, sg(w_up), w_up), jnp.where(cut, sg(w_on), w_on)
            rho = rho.at[:, bnd].set(rho_k[:, bnd])
            v = v.at[:, bnd].set(v_k[:, bnd])
            S = cap * jnp.clip((rmx - rho) / gap_c, 0.0, 1.0)
            # entry shortfall (lf.simulate(return_shortfall)): this step's new demand minus supply
            # sg_ = jax.lax.stop_gradient
            # off_up = rho[:, srcs] * jnp.maximum(v[:, srcs], 0.1) + (sg_(w_up) / dh if queue else 0.0)
            # off_on = rq + (sg_(w_on) / dh if queue else 0.0)
            off_up = rho[:, srcs] * jnp.maximum(v[:, srcs], 0.1)
            off_on = rq
            sf = jnp.concatenate([jnp.maximum(off_up - S[:, succ_of_src], 0.0),
                                  jnp.maximum(off_on - S[:, on], 0.0)], 1)
            if queue:
                v0 = jnp.maximum(v[:, srcs], 0.1)
                d_up = rho[:, srcs] * v0
                offer = d_up + w_up / dh
                w_up = w_up + dh * (d_up - jnp.minimum(offer, S[:, succ_of_src]))
                rho = rho.at[:, srcs].set(offer / v0)
            q = rho * v
            # F1 = jnp.minimum(q[:, e_src] * e_sh, S[:, e_dst])
            D = q[:, e_src] * e_sh
            for g in div:                       # off-ramp diverges (lf.diverge_demands)
                X = q[:, g["x"]].sum(1)
                ded = q[:, g["ded"]].sum(1) if g["n_ded"] else jnp.zeros_like(X)
                remaining = jnp.maximum(g["beta"] * X - ded, 0.0)
                d_u = q[:, g["us"]]
                split_total = d_u.sum(1, keepdims=True)
                safe = jnp.where(split_total > 3.6e-9, split_total, 1.0)
                alloc = jnp.where(split_total > 3.6e-9, jnp.minimum(d_u, remaining[:, None] * d_u / safe), 0.0)
                for n, (to_ramp, others) in enumerate(g["edges"]):
                    D = D.at[:, to_ramp].set(alloc[:, n:n + 1] / len(to_ramp))
                    D = D.at[:, others].set((d_u[:, n:n + 1] - alloc[:, n:n + 1]) / len(others))
            F1 = jnp.minimum(D, S[:, e_dst])
            tot = scat(e_dst, F1)
            over = tot > S
            scale_ = jnp.where(over, S / jnp.where(over, tot, 1.0), 1.0)
            F = F1 * scale_[:, e_dst]
            inflow = scat(e_dst, F)
            outflow = scat(e_src, F) + jnp.where(no_succ, q, 0.0)
            if queue:
                offer_on = rq + w_on / dh
                ent = jnp.minimum(offer_on, S[:, on])
                w_on = w_on + dh * (rq - ent)
            else:
                ent = jnp.minimum(rq, S[:, on])
            ext = scat(on, ent)
            rho_flow = rho + (dh / L) * (inflow + ext - outflow)
            rho_a, rho_b, v_a, v_b = rho[:, pa], rho[:, pb], v[:, pa], v[:, pb]
            gap_a = jnp.maximum(1.0 - rho_a / rmx[pa], 0.0)
            gap_b = jnp.maximum(1.0 - rho_b / rmx[pb], 0.0)
            a2b = jnp.where(mb, 0.0, prate * jnp.maximum(v_b - v_a, 0.0) / vf[pa] * rho_a * gap_b)
            b2a = jnp.where(ma, 0.0, prate * jnp.maximum(v_a - v_b, 0.0) / vf[pb] * rho_b * gap_a)
            n_ab = jnp.minimum(a2b * pov * d_s, rho_a * pov)
            n_ba = jnp.minimum(b2a * pov * d_s, rho_b * pov)
            lat = scat(pb, n_ab) - scat(pa, n_ab) + scat(pa, n_ba) - scat(pb, n_ba)
            arr = scat(pb, n_ab) + scat(pa, n_ba)
            mom = scat(pb, n_ab * v_a) + scat(pa, n_ba * v_b)
            if has_m:
                rho_e, rho_o, v_e, v_o = rho[:, me], rho[:, mo], v[:, me], v[:, mo]
                q_x = q @ mx.T
                rho_t = jnp.where(mkind == 1, jnp.minimum(mbeta * q_x / vf[me], rc[me]), 0.0)
                exc = rho_e - rho_t
                g_o = jnp.maximum(1.0 - rho_o / rmx[mo], 0.0)
                g_e = jnp.maximum(1.0 - rho_e / rmx[me], 0.0)
                out_n = jnp.where(exc > 0, jnp.minimum(jnp.maximum(exc, 0.0) * v_e / md_d * g_o * mov * dh, rho_e * mov), 0.0)
                in_n = jnp.where(exc < 0, jnp.minimum(jnp.maximum(-exc, 0.0) * v_o / md_d * g_e * mov * dh, rho_o * mov), 0.0)
                lat = lat - scat(me, out_n) + scat(mo, out_n) + scat(me, in_n) - scat(mo, in_n)
                arr = arr + scat(mo, out_n) + scat(me, in_n)
                mom = mom + scat(mo, out_n * v_e) + scat(me, in_n * v_o)
            mass_new = rho_flow * L + lat
            V = vf * jnp.exp(-(1.0 / alpha) * (jnp.maximum(rho, 1e-12) / rc) ** alpha)
            num = scat(pm_d, (q * v)[:, pm_s])
            den = scat(pm_d, q[:, pm_s])
            v_multi = (num + flow_eps * v) / (den + flow_eps)
            v_up = jnp.where(multi_up, v_multi, jnp.where(single_up, v[:, up_single], v))
            v_up = v_up.at[:, on].set(rv)
            dn_multi = scat(sm_d, (rho * rho)[:, sm_s]) / (scat(sm_d, rho[:, sm_s]) + density_eps)
            rho_dn = jnp.where(multi_dn, dn_multi, jnp.where(single_dn, rho[:, dn_single], rho))
            ramp_in = scat(pr_d, q[:, pr_s])
            merge = jnp.where(has_rp, md * dh * ramp_in * v / (L * (rho + kap)), 0.0)
            v_new = (v + (d_s / tau) * (V - v) + (dh * v / dx_up) * (v_up - v)
                     - (eta * d_s / (tau * dx_dn)) * (rho_dn - rho) / (rho + kap) - merge)
            stay = jnp.maximum(mass_new - arr, 0.0)
            tot_m = stay + arr
            v_new = jnp.where(arr > 0, (stay * v_new + mom) / jnp.where(tot_m > 1e-12, tot_m, 1.0), v_new)
            rho = jnp.maximum(mass_new / L, 0.0)
            v = jnp.maximum(v_new, 0.0)
            rho = rho.at[:, bnd].set(rho_k1[:, bnd])
            v = v.at[:, bnd].set(v_k1[:, bnd])
            # return (rho, v, w_up, w_on), (rho, v)
            # return (rho, v, w_up, w_on), (rho, v, sf)
            if return_states:
                return (rho, v, w_up, w_on), (rho, v, sf, w_up, w_on)
            return (rho, v, w_up, w_on), (rho, v, sf)

        mv = lambda x: jnp.moveaxis(x, 1, 0)  # noqa: E731
        xs = (jnp.arange(T), mv(w["rho"][:, :-1]), mv(w["v"][:, :-1]), mv(w["rho"][:, 1:]), mv(w["v"][:, 1:]),
              mv(w["ramp_q"][:, :-1]), mv(w["ramp_v"][:, :-1]))
        # init = (w["rho"][:, 0], w["v"][:, 0], jnp.zeros((B, len(t.sources))), jnp.zeros((B, len(t.onramps))))
        if init is None:
            init = (w["rho"][:, 0], w["v"][:, 0], jnp.zeros((B, len(t.sources))), jnp.zeros((B, len(t.onramps))))
        # _, (rhos, vs) = jax.lax.scan(step, init, xs)
        # return mv(rhos), mv(vs)                     # [B, T, C] for steps 1..T
        # _, (rhos, vs, sfs) = jax.lax.scan(step, init, xs)
        # return mv(rhos), mv(vs), mv(sfs)            # [B, T, C] for steps 1..T; shortfall [B, T, entrances]
        carry, ys = jax.lax.scan(step, init, xs)
        if return_states:
            return tuple(mv(y) for y in ys) + (carry,)  # rho, v, shortfall, w_up, w_on [B, T, .]; final state
        return mv(ys[0]), mv(ys[1]), mv(ys[2]), carry  # [B, T, C] for steps 1..T; shortfall [B, T, entrances]

    # --- optional terms (as total_loss in the PyTorch script) ---
    tw = dict(terms["weights"]) if terms else {"wave": 0.0, "speed": 0.0, "dist": 0.0, "smooth": 0.0}
    tw.setdefault("rough", 0.0)
    tw.setdefault("free", 0.0)
    tw.setdefault("entry", 0.0)
    entry_scale = terms.get("entry_scale", 500.0) if terms else 500.0
    if terms:
        import metanet_forward_jax as mfj
        fw = terms["fw"]
        emp = {k: (None if x is None else tuple(a(y) for y in x)) for k, x in terms["emp"].items()}
        emp.setdefault("rough", None)
        emp.setdefault("free", None)
        k_free = int(min(fw.WAVE_TREND_S / d_s, T // 2))     # lf.free_flow_trend_steps
        lp_k = int(terms.get("lowpass_k", 0))
        tri = a(terms["tri"])
        rcells = a(terms["rough_cells"])
        f_wave = (mfj.make_wave_loss(T, d_s, fw.WAVE_TREND_S, fw.WAVE_PERIODS_S, fw.WAVE_BANDS, fw.WAVE_EPS,
                                     fw.WAVE_AMP_SCALE) if emp["wave"] is not None else None)
        f_speed = (mfj.make_wave_speed_loss(T, d_s, fw.WAVE_TREND_S, fw.WAVE_MAX_LAG_S, fw.WAVE_LAG_STEP_S,
                                            terms["gap"]) if emp["speed"] is not None else None)
        f_dist = mfj.make_speed_dist_loss(fw.SPEED_DIST_SCALE, fw._DIST_FILL) if emp["dist"] is not None else None
        XM = a(terms["xsec_M"])
        xn = XM.sum(1)
        xeps = terms["xsec_eps"]
        sm_a, sm_b = a(terms["sm_a"]), a(terms["sm_b"])
        s_eps, s_scale = fw.SMOOTH_EPS, terms["smooth_scale"]
        r_lo, r_hi = terms["rate_bounds"]
    else:
        f_wave = f_speed = f_dist = None

    def bounded(raw, md_raw, rate_raw):
        p = lo + (hi - lo) * jax.nn.sigmoid(raw)
        md = md_bounds[0] + (md_bounds[1] - md_bounds[0]) * jax.nn.sigmoid(md_raw)
        rate = rate_bounds[0] + (rate_bounds[1] - rate_bounds[0]) * jax.nn.sigmoid(rate_raw)
        return p, md, rate

    # def parts(raw, md_raw, rate_raw):
    #     p = lo + (hi - lo) * jax.nn.sigmoid(raw)
    #     md = md_bounds[0] + (md_bounds[1] - md_bounds[0]) * jax.nn.sigmoid(md_raw)
    #     rate = rate_bounds[0] + (rate_bounds[1] - rate_bounds[0]) * jax.nn.sigmoid(rate_raw)
    #     # rho, v = simulate(p, md, rate)
    #     rho, v, sfs = simulate(p, md, rate)
    def parts_and_end(raw, md_raw, rate_raw, init=None):
        """(parts [8], final state) -- init None = every rollout from its observed start."""
        p, md, rate = bounded(raw, md_raw, rate_raw)
        out = simulate(p, md, rate, init)
        rho, v, sfs, carry = out[0], out[1], out[2], out[-1]
        r, vv = rho[:, :, li], v[:, :, li]
        ro, vo = w["rho"][:, 1:, li], w["v"][:, 1:, li]
        if loss_kind == "wasserstein":
            # base = (W["v"] * wasserstein_1d(vv, vo) / vmax + W["rho"] * wasserstein_1d(r, ro) / rmax_s
            #         + W["q"] * wasserstein_1d(r * vv, ro * vo) / qmax).mean()
            base = (W["v"] * wasserstein_1d(vv, ws_v) / vmax + W["rho"] * wasserstein_1d(r, ws_r) / rmax_s
                    + W["q"] * wasserstein_1d(r * vv, ws_q) / qmax).mean()
        else:
            base = (W["v"] * ((vv - vo) / vmax) ** 2 + W["rho"] * ((r - ro) / rmax_s) ** 2
                    + W["q"] * ((r * vv - ro * vo) / qmax) ** 2).mean()
        z = jnp.zeros(())
        use_free = bool(terms) and emp["free"] is not None
        if f_wave or f_speed or f_dist or use_free:
            vx = ((rho * v) @ XM.T + xeps * (v @ XM.T) / xn) / (rho @ XM.T + xeps)
            if lp_k > 1:                                   # fix A: common low-pass (lf.lowpass)
                vx = mfj._detrend(vx, lp_k)[1]
        wv = f_wave(vx, emp["wave"]) if f_wave else z
        ws = f_speed(vx, emp["speed"]) if f_speed else z
        wd = f_dist(vx, emp["dist"]) if f_dist else z
        if tw["smooth"] > 0:
            frac = (p - lo) / (hi - lo)
            d = frac[sm_b] - frac[sm_a]
            cell = (jnp.sqrt(d ** 2 + s_eps ** 2) - s_eps).mean()
            fr = (rate - r_lo) / (r_hi - r_lo)
            dr = fr[1:] - fr[:-1]
            rt = (jnp.sqrt(dr ** 2 + s_eps ** 2) - s_eps).mean()
            sm = (7.0 * cell + rt) / 8.0 * s_scale
        else:
            sm = z
        if terms and emp["rough"] is not None:            # fix B: lf.roughness_penalty
            s2 = v[:, :, tri[:, 1]] - 0.5 * (v[:, :, tri[:, 0]] + v[:, :, tri[:, 2]])
            t2 = v[:, 1:-1, rcells] - 0.5 * (v[:, :-2, rcells] + v[:, 2:, rcells])
            ms, mt = (s2 ** 2).mean((1, 2)), (t2 ** 2).mean((1, 2))
            ds_, dt_ = emp["rough"]
            es = jnp.maximum(0.5 * jnp.log((ms + 1e-12) / (ds_ + 1e-12)), 0.0)
            et = jnp.maximum(0.5 * jnp.log((mt + 1e-12) / (dt_ + 1e-12)), 0.0)
            rg = (es ** 2 + et ** 2).mean()
        else:
            rg = z
        if use_free:                                       # lf.free_flow_loss
            fe_srt, ff_m, ff_share, fe_ms = emp["free"]
            dd, _ = mfj._detrend(vx, k_free)
            s_srt = jnp.sort(jnp.where(ff_m > 0, vx, fw._DIST_FILL), axis=1)
            nn = jnp.maximum(ff_m.sum(1), 1.0)
            fdist = (((s_srt - fe_srt) / fw.SPEED_DIST_SCALE) ** 2).sum(1) / nn
            fms = (ff_m * dd ** 2).sum(1) / nn
            famp = ((jnp.sqrt(fms + 1.0) - jnp.sqrt(fe_ms + 1.0)) / fw.WAVE_AMP_SCALE) ** 2
            ff = (ff_share / ff_share.size * (fdist + famp)).sum()
        else:
            ff = z
        en = ((sfs / entry_scale) ** 2).mean() if tw["entry"] > 0 else z      # lf.entry_penalty
        # return jnp.stack([base, wv, ws, wd, sm])
        # return jnp.stack([base, wv, ws, wd, sm, rg])
        # return jnp.stack([base, wv, ws, wd, sm, rg, ff])
        # return jnp.stack([base, wv, ws, wd, sm, rg, ff, en])
        return jnp.stack([base, wv, ws, wd, sm, rg, ff, en]), carry

    def parts(raw, md_raw, rate_raw):
        return parts_and_end(raw, md_raw, rate_raw)[0]

    def combine(pt):
        return (pt[0] + tw["wave"] * pt[1] + tw["speed"] * pt[2] + tw["dist"] * pt[3] + tw["smooth"] * pt[4]
                + tw["rough"] * pt[5] + tw["free"] * pt[6] + tw["entry"] * pt[7])

    def loss(raw, md_raw, rate_raw):
        # p = lo + (hi - lo) * jax.nn.sigmoid(raw)
        # ... eq. (5) only (now parts()[0])
        # pt = parts(raw, md_raw, rate_raw)
        # return (pt[0] + tw["wave"] * pt[1] + tw["speed"] * pt[2] + tw["dist"] * pt[3] + tw["smooth"] * pt[4]
        #         + tw["rough"] * pt[5] + tw["free"] * pt[6] + tw["entry"] * pt[7])
        return combine(parts(raw, md_raw, rate_raw))

    if shoot_steps:
        n_src, n_on = len(t.sources), len(t.onramps)
        qs = SHOOT_QUEUE_SCALE
        seg4 = lambda x: x.reshape((B0, N) + x.shape[1:])  # noqa: E731   [B0*N, .] -> [B0, N, .]

        def ms_terms(raw, md_raw, rate_raw, sr, sv, swu, swo):
            # segment 0 from the window's observed start, segments 1.. from the shooting states
            r_d, v_d = seg4(w["rho"][:, 0])[:, :1], seg4(w["v"][:, 0])[:, :1]
            r_s, v_s, wu_s, wo_s = sr * rmax_s, sv * vmax, swu * qs, swo * qs
            cat = lambda a0, a1: jnp.concatenate([a0, a1], 1).reshape((B0 * N,) + a0.shape[2:])  # noqa: E731
            init = (cat(r_d, jnp.maximum(r_s, 0.0)), cat(v_d, jnp.maximum(v_s, 0.0)),
                    cat(jnp.zeros((B0, 1, n_src)), jnp.maximum(wu_s, 0.0)),
                    cat(jnp.zeros((B0, 1, n_on)), jnp.maximum(wo_s, 0.0)))
            pt, (r_e, v_e, wu_e, wo_e) = parts_and_end(raw, md_raw, rate_raw, init)
            # gap: each segment's end against the next one's (unclamped) start
            gr = (seg4(r_e)[:, :-1] - r_s) / rmax_s
            gv = (seg4(v_e)[:, :-1] - v_s) / vmax
            gq = jnp.concatenate([seg4(wu_e)[:, :-1] - wu_s, seg4(wo_e)[:, :-1] - wo_s], 2) / qs
            # cont = W["v"] * (gv ** 2).mean() + W["rho"] * (gr ** 2).mean() + (gq ** 2).mean()
            # continuity is a constraint, not a fit: every state equally (each in its eq. 5 / queue unit);
            # the eq. 5 weights (v 20, rho 1) let a 10 veh/km density gap sit unclosed
            cont = (gv ** 2).mean() + (gr ** 2).mean() + (gq ** 2).mean()
            return pt, cont, gr, gv, gq

        def ms_loss(raw, md_raw, rate_raw, sr, sv, swu, swo, mu):
            pt, cont = ms_terms(raw, md_raw, rate_raw, sr, sv, swu, swo)[:2]
            return combine(pt) + mu * cont

        def ms_parts(raw, md_raw, rate_raw, sr, sv, swu, swo):
            pt, cont, gr, gv, gq = ms_terms(raw, md_raw, rate_raw, sr, sv, swu, swo)
            rms = lambda g, s: jnp.sqrt((g ** 2).mean()) * s  # noqa: E731
            return jnp.stack([pt[0], cont, rms(gr, rmax_s), rms(gv, vmax), rms(gq, qs)])

        return {"vg": jax.jit(jax.value_and_grad(ms_loss, argnums=tuple(range(7)))), "parts": jax.jit(ms_parts),
                "N": N}

    # return jax.jit(loss), jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))
    out = (jax.jit(loss), jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2))))
    # return out + (jax.jit(parts),) if return_parts else out
    out = out + (jax.jit(parts),) if return_parts else out
    if return_states:
        def states(raw, md_raw, rate_raw):
            o = simulate(*bounded(raw, md_raw, rate_raw))
            return o[0], o[1], o[3], o[4]
        out = out + (jax.jit(states),)
    return out


# def make_loss_parallel(topo, lp, wb_np: dict, scale, flow_eps: float, density_eps: float, weights: dict,
#                        rate_bounds, md_bounds, n_shards: int, bptt_steps=None, terms=None):
def make_loss_parallel(topo, lp, wb_np: dict, scale, flow_eps: float, density_eps: float, weights: dict,
                       rate_bounds, md_bounds, n_shards: int, bptt_steps=None, terms=None, device_offset: int = 0):
    """make_loss(..., return_parts=True) with the window batch split into ``n_shards`` contiguous
    shards (windows are day-major, so with one shard per day each shard is one day), each
    jit-compiled and run on its own XLA CPU device (METANET_LANES_JAX_DEVICES >= n_shards), all
    dispatched before any is awaited, so the shards run at the same time, one core each.

    The shard losses / gradients / parts are combined with weights (shard windows) / (all windows).
    That is exact: every eq. 5 / entry term is a mean over windows of equal length, and the
    smoothness term depends on the parameters only (identical in every shard, weights sum to 1).
    The window-data terms (wave, speed, dist, free flow, roughness) are not split -> unsupported.
    Returns (value, value_and_grad, parts) like make_loss, taking and returning numpy.

    ``device_offset``: use the XLA devices from this index on, so several of these (e.g. one per road
    in the calibrator's --share-main-lanes joint fit) can run on disjoint devices at the same time."""
    if terms and any(x is not None for x in terms["emp"].values()):
        raise ValueError("make_loss_parallel: the wave / speed-dist / free-flow / roughness terms need the whole "
                         "batch; use make_loss (eq. 5, smooth and entry only can be split)")
    # devs = jax.devices()
    devs = jax.devices()[int(device_offset):]
    B = wb_np["rho"].shape[0]
    n = min(int(n_shards), B)
    if len(devs) < n:
        # raise ValueError(f"make_loss_parallel: {n} shards but {len(devs)} XLA devices "
        #                  f"(set METANET_LANES_JAX_DEVICES >= {n} before importing jax)")
        raise ValueError(f"make_loss_parallel: {n} shards but {len(devs)} XLA devices from offset {device_offset} "
                         f"(set METANET_LANES_JAX_DEVICES >= {int(device_offset) + n} before importing jax)")
    cuts = np.array_split(np.arange(B), n)
    wts = [len(c) / B for c in cuts]
    shards = []
    for d, c in zip(devs[:n], cuts):
        with jax.default_device(d):
            fns = make_loss(topo, lp, {k: np.asarray(x)[c] for k, x in wb_np.items()}, scale, flow_eps, density_eps,
                            weights, rate_bounds, md_bounds, bptt_steps=bptt_steps, terms=terms, return_parts=True)
        shards.append((d, fns))

    def run(which, args):
        outs = []
        for d, fns in shards:                     # dispatch every shard first (asynchronous) ...
            with jax.default_device(d):
                outs.append(fns[which](*(jax.device_put(np.asarray(x), d) for x in args)))
        return outs                               # ... the caller blocks when it reads them

    def val(*args):
        return sum(wt * float(o) for wt, o in zip(wts, run(0, args)))

    def vg(*args):
        outs = run(1, args)
        v = sum(wt * float(o[0]) for wt, o in zip(wts, outs))
        gs = tuple(sum(wt * np.asarray(o[1][j], dtype=np.float64) for wt, o in zip(wts, outs))
                   for j in range(len(args)))
        return v, gs

    def parts(*args):
        return sum(wt * np.asarray(o, dtype=np.float64) for wt, o in zip(wts, run(2, args)))

    return val, vg, parts


def make_loss_parallel_shoot(topo, lp, wb_np: dict, scale, flow_eps: float, density_eps: float, weights: dict,
                             rate_bounds, md_bounds, n_shards: int, shoot_steps: int, terms=None,
                             device_offset: int = 0):
    """make_loss(..., shoot_steps=S) (multiple shooting) with the window batch split into ``n_shards``
    contiguous shards (one per day when it equals the number of days), each jit-compiled and run on its
    own XLA CPU device, all dispatched before any is awaited -- as make_loss_parallel, for shooting.

    Exact: a window's segments and shooting states touch no other window, and every term is a mean over
    equal-sized pieces (eq. 5 and entry over windows, continuity over [window, segment, state]; smooth
    depends on the parameters only), so with shard weights (shard windows) / (all windows):
      loss = sum_k w_k loss_k; parameter gradients = sum_k w_k g_k; a shooting state's gradient = w_k x
      its shard's gradient (only its own shard sees it); parts: eq5 / continuity weighted means, the
      rms gaps sqrt(sum_k w_k rms_k^2).
    Returns {"vg", "parts", "N"} like make_loss(shoot_steps=...), taking and returning numpy; the
    shooting states sr, sv, swu, swo are the full [B, N-1, .] arrays (split here)."""
    if terms and any(x is not None for x in terms["emp"].values()):
        raise ValueError("make_loss_parallel_shoot: multiple shooting supports eq. 5 (+ smooth, entry) only")
    devs = jax.devices()[int(device_offset):]
    B = wb_np["rho"].shape[0]
    n = min(int(n_shards), B)
    if len(devs) < n:
        raise ValueError(f"make_loss_parallel_shoot: {n} shards but {len(devs)} XLA devices from offset "
                         f"{device_offset} (set METANET_LANES_JAX_DEVICES >= {int(device_offset) + n} before "
                         f"importing jax)")
    cuts = np.array_split(np.arange(B), n)
    wts = [len(c) / B for c in cuts]
    shards = []
    for d, c in zip(devs[:n], cuts):
        with jax.default_device(d):
            ms = make_loss(topo, lp, {k: np.asarray(x)[c] for k, x in wb_np.items()}, scale, flow_eps,
                           density_eps, weights, rate_bounds, md_bounds, terms=terms, shoot_steps=shoot_steps)
        shards.append((d, c, ms))

    def run(which, params, states, extra=()):
        outs = []
        for d, c, ms in shards:                   # dispatch every shard first (asynchronous) ...
            put = lambda x: jax.device_put(np.asarray(x), d)  # noqa: E731
            with jax.default_device(d):
                outs.append(ms[which](*(put(x) for x in params), *(put(np.asarray(s)[c]) for s in states),
                                      *extra))
        return outs                               # ... read (blocking) by the caller

    def vg(raw, md_raw, rate_raw, sr, sv, swu, swo, mu):
        states = (sr, sv, swu, swo)
        outs = run("vg", (raw, md_raw, rate_raw), states, (float(mu),))
        v = sum(wt * float(o[0]) for wt, o in zip(wts, outs))
        gp = tuple(sum(wt * np.asarray(o[1][j], dtype=np.float64) for wt, o in zip(wts, outs)) for j in range(3))
        gs = []
        for j, s in enumerate(states):
            g = np.zeros(np.shape(s), dtype=np.float64)
            for wt, (_, c, _), o in zip(wts, shards, outs):
                g[c] = wt * np.asarray(o[1][3 + j], dtype=np.float64)
            gs.append(g)
        return v, gp + tuple(gs)

    def parts(raw, md_raw, rate_raw, sr, sv, swu, swo):
        outs = [np.asarray(o, dtype=np.float64) for o in run("parts", (raw, md_raw, rate_raw), (sr, sv, swu, swo))]
        lin = sum(wt * o[:2] for wt, o in zip(wts, outs))
        rms = np.sqrt(sum(wt * o[2:] ** 2 for wt, o in zip(wts, outs)))
        return np.concatenate([lin, rms])

    return {"vg": vg, "parts": parts, "N": shards[0][2]["N"]}
