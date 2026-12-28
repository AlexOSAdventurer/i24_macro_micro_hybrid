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


# (refactor phase 2, 2026-12-28: lane_terms (the optional loss terms' constants), SHOOT_QUEUE_SCALE (multiple
#  shooting), LOSS and wasserstein_1d (--loss wasserstein) and make_loss_parallel_shoot were removed; the
#  loss is eq. 5)
def make_loss(topo, lp, wb_np: dict, scale, flow_eps: float, density_eps: float, weights: dict,
              rate_bounds, md_bounds, bptt_steps=None):
    """Jitted (value, value_and_grad) of eq. (5) in raw parameters (raw [C, 7], md_raw,
    rate_raw [stations]) for one stage's window batch (numpy arrays rho, v [B, T+1, C],
    ramp_q, ramp_v [B, T+1, R])."""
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

    def scat(idx, vals):
        return jnp.zeros((B, C)).at[:, idx].add(vals)

    def simulate(p, md, rate):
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
            return (rho, v, w_up, w_on), (rho, v)

        mv = lambda x: jnp.moveaxis(x, 1, 0)  # noqa: E731
        xs = (jnp.arange(T), mv(w["rho"][:, :-1]), mv(w["v"][:, :-1]), mv(w["rho"][:, 1:]), mv(w["v"][:, 1:]),
              mv(w["ramp_q"][:, :-1]), mv(w["ramp_v"][:, :-1]))
        init = (w["rho"][:, 0], w["v"][:, 0], jnp.zeros((B, len(t.sources))), jnp.zeros((B, len(t.onramps))))
        _, (rhos, vs) = jax.lax.scan(step, init, xs)
        return mv(rhos), mv(vs)                     # [B, T, C] for steps 1..T

    def bounded(raw, md_raw, rate_raw):
        p = lo + (hi - lo) * jax.nn.sigmoid(raw)
        md = md_bounds[0] + (md_bounds[1] - md_bounds[0]) * jax.nn.sigmoid(md_raw)
        rate = rate_bounds[0] + (rate_bounds[1] - rate_bounds[0]) * jax.nn.sigmoid(rate_raw)
        return p, md, rate

    def loss(raw, md_raw, rate_raw):
        """Eq. (5)."""
        rho, v = simulate(*bounded(raw, md_raw, rate_raw))
        r, vv = rho[:, :, li], v[:, :, li]
        ro, vo = w["rho"][:, 1:, li], w["v"][:, 1:, li]
        return (W["v"] * ((vv - vo) / vmax) ** 2 + W["rho"] * ((r - ro) / rmax_s) ** 2
                + W["q"] * ((r * vv - ro * vo) / qmax) ** 2).mean()

    return jax.jit(loss), jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))


def make_loss_parallel(topo, lp, wb_np: dict, scale, flow_eps: float, density_eps: float, weights: dict,
                       rate_bounds, md_bounds, n_shards: int, bptt_steps=None, device_offset: int = 0):
    """make_loss with the window batch split into ``n_shards`` contiguous
    shards (windows are day-major, so with one shard per day each shard is one day), each
    jit-compiled and run on its own XLA CPU device (METANET_LANES_JAX_DEVICES >= n_shards), all
    dispatched before any is awaited, so the shards run at the same time, one core each.

    The shard losses / gradients are combined with weights (shard windows) / (all windows).
    That is exact: eq. 5 is a mean over windows of equal length.
    Returns (value, value_and_grad) like make_loss, taking and returning numpy.

    ``device_offset``: use the XLA devices from this index on, so several of these (e.g. one per road
    in the calibrator's --share-main-lanes joint fit) can run on disjoint devices at the same time."""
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
                            weights, rate_bounds, md_bounds, bptt_steps=bptt_steps)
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

    return val, vg
