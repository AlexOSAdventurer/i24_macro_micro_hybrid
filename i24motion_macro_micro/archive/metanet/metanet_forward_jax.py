"""JAX backend of sim_calibration_metanet_network_full_forward.py (--backend jax).

The forward fitter's loss evaluation -- the network METANET simulation and every
loss term -- as one jit-compiled function per stage, with the time loop a single
``lax.scan`` and the cell-to-cell flows on link lists instead of dense C x C
matrices. The PyTorch fitter is limited by per-operation overhead (~1-2 ms per
simulated step whatever the thread count); this runs the same arithmetic ~10-20x
faster on ONE core (claude_debug_junk_folder/metanet_jax_prototype.py: values and
gradients equal to PyTorch's to ~1e-10).

Only the evaluation moves here: stages, Adam, checkpoints, reports stay in the
PyTorch script, which passes raw parameters in and gets (loss, parts, gradients)
back as numpy. The data-side features (empirical wave features, masks, sorted
speeds) are computed there with the PyTorch functions and passed in as constants,
so both backends score against identical targets.

Mirrors, line by line:
  simulate (incl. supply, process noise, truncated backprop) -> make_simulate
  loss_fn, wave_loss, wave_speed_loss, speed_dist_loss, smoothness_penalty
"""
from __future__ import annotations

import os

# One core per job: XLA's own threading is slower here (tiny arrays), and single-core
# jobs let both roads / several experiments run side by side.
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def _np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _edges(M) -> tuple:
    """Nonzero entries of a [from, to] matrix as (src, dst, value) arrays."""
    m = _np(M)
    src, dst = np.nonzero(m)
    return jnp.asarray(src), jnp.asarray(dst), jnp.asarray(m[src, dst])


def topo_arrays(topo) -> dict:
    a = lambda t: jnp.asarray(_np(t))  # noqa: E731
    return dict(L=a(topo.L), lam=a(topo.lam), up_mode=a(topo.up_mode), dn_mode=a(topo.dn_mode),
                up_single=a(topo.up_single), dn_single=a(topo.dn_single), dx_up=a(topo.dx_up), dx_dn=a(topo.dx_dn),
                has_ramp_pred=a(topo.has_ramp_pred), main_idx=a(topo.main_idx), on_idx=a(topo.on_idx),
                is_main=a(topo.is_main), first=int(topo.first), n_on=len(topo.onramps), C=len(topo.cells),
                origin_queue=bool(getattr(topo, "origin_queue", False)),
                eS=_edges(topo.S), ePm=_edges(topo.Pm), ePr=_edges(topo.Pr), eSm=_edges(topo.Sm))


def window_arrays(wb) -> dict:
    a = lambda t: jnp.asarray(_np(t))  # noqa: E731
    B, T, C = wb.rho0.shape[0], wb.T, wb.rho0.shape[1]
    d = dict(rho0=a(wb.rho0), v0=a(wb.v0), q_in=a(wb.q_in), v_in=a(wb.v_in), ghost=a(wb.ghost),
             obs_rho=a(wb.obs_rho), obs_v=a(wb.obs_v), obs_q=a(wb.obs_q))
    d["ramp_q"] = a(wb.ramp_q) if hasattr(wb, "ramp_q") else jnp.zeros((B, T, 0))
    d["ramp_v"] = a(wb.ramp_v) if hasattr(wb, "ramp_v") else jnp.zeros((B, T, 0))
    return d


def _matvec(x, e, C):
    """x [B, C] @ M via M's link list (src, dst, value)."""
    src, dst, val = e
    return jnp.zeros((x.shape[0], C), x.dtype).at[:, dst].add(x[:, src] * val)


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
def make_simulate(t: dict, d_s: float, supply: bool, flow_eps: float, density_eps: float):
    """simulate(p, md, w, noise, bptt_steps) -> (rho, v) [B, T+1, C]; ``noise`` [B, T, C]
    km/h added to the speed update (zeros = none); ``bptt_steps`` (static) truncates
    the backpropagation every that many steps (None = full)."""
    dh = d_s / 3600.0
    C = t["C"]
    L, lam = t["L"], t["lam"]
    single_up, multi_up = t["up_mode"] == 1, t["up_mode"] == 2
    single_dn, multi_dn, ghost_dn = t["dn_mode"] == 1, t["dn_mode"] == 2, t["dn_mode"] == 3
    no_succ = (t["dn_mode"] == 3) | (t["dn_mode"] == 0)
    first, on_idx, n_on = t["first"], t["on_idx"], t["n_on"]
    s_src, s_dst, s_val = t["eS"]
    queue = supply and t["origin_queue"]

    def simulate(p, md, w, noise, bptt_steps=None, return_queue=False):
        tau, eta, kap, vf, rc, alpha = (p[:, j] for j in range(6))
        if supply:
            rho_max = p[:, 6]
            cap = lam * rc * vf * jnp.exp(-1.0 / alpha)
            gap = jnp.maximum(rho_max - rc, 1e-6)

        def step(carry, xs):
            rho, v, wq = carry                      # wq [B, 1 + n_on]: origin queues (vehicles)
            k, q_in, v_in, ghost, ramp_q, ramp_v, nz = xs
            if bptt_steps:
                cut = (k > 0) & (k % bptt_steps == 0)
                rho = jnp.where(cut, jax.lax.stop_gradient(rho), rho)
                v = jnp.where(cut, jax.lax.stop_gradient(v), v)
                wq = jnp.where(cut, jax.lax.stop_gradient(wq), wq)   # (see the PyTorch simulate)
            q = rho * v
            if not supply:
                inflow = _matvec(q, t["eS"], C).at[:, first].add(q_in)
                if n_on:
                    inflow = inflow.at[:, on_idx].add(ramp_q)
                rho_new = rho + (dh / L) * (inflow - q)
                short = jnp.zeros_like(wq)
            else:
                Sup = cap * jnp.clip((rho_max - rho / lam) / gap, 0.0, 1.0)
                F1 = jnp.minimum(q[:, s_src] * s_val, Sup[:, s_dst])            # per link
                tot = jnp.zeros_like(q).at[:, s_dst].add(F1)
                over = tot > Sup
                # safe denominator BEFORE dividing: jnp.where differentiates both branches
                scale = jnp.where(over, Sup / jnp.where(over, tot, 1.0), 1.0)
                F = F1 * scale[:, s_dst]
                inflow = jnp.zeros_like(q).at[:, s_dst].add(F)
                outflow = jnp.zeros_like(q).at[:, s_src].add(F) + jnp.where(no_succ, q, 0.0)
                if not queue:
                    ext = jnp.zeros_like(q).at[:, first].add(jnp.minimum(q_in, Sup[:, first]))
                    if n_on:
                        ext = ext.at[:, on_idx].add(jnp.minimum(ramp_q, Sup[:, on_idx]))
                    short = jnp.zeros_like(wq)
                else:
                    # origin queues (as the PyTorch simulate): offer arrivals + queue, admit
                    # up to the receiving supply, keep the rest
                    d_all = jnp.concatenate([q_in[:, None], ramp_q], 1)
                    s_all = jnp.concatenate([Sup[:, first][:, None], Sup[:, on_idx]], 1)
                    ent = jnp.minimum(d_all + wq / dh, s_all)
                    wq = wq + dh * (d_all - ent)
                    short = jnp.maximum(d_all - s_all, 0.0)       # entry shortfall (veh/h)
                    ext = jnp.zeros_like(q).at[:, first].add(ent[:, 0])
                    if n_on:
                        ext = ext.at[:, on_idx].add(ent[:, 1:])
                rho_new = rho + (dh / L) * (inflow + ext - outflow)
            rl = rho / lam
            V = vf * jnp.exp(-(1.0 / alpha) * (jnp.maximum(rho, 1e-12) / (rc * lam)) ** alpha)
            num = _matvec(q * v, t["ePm"], C)
            den = _matvec(q, t["ePm"], C)
            v_multi = (num + flow_eps * v) / (den + flow_eps)
            v_up = jnp.where(multi_up, v_multi, jnp.where(single_up, v[:, t["up_single"]], v))
            v_up = v_up.at[:, first].set(v_in)
            if n_on:
                v_up = v_up.at[:, on_idx].set(ramp_v)
            dn_multi = _matvec(rl * rl, t["eSm"], C) / (_matvec(rl, t["eSm"], C) + density_eps)
            rho_dn = jnp.where(multi_dn, dn_multi, jnp.where(single_dn, rl[:, t["dn_single"]], rl))
            rho_dn = jnp.where(ghost_dn, ghost[:, None], rho_dn)
            ramp_in = _matvec(q, t["ePr"], C)
            merge = jnp.where(t["has_ramp_pred"], md * dh * ramp_in * v / (L * lam * (rl + kap)), 0.0)
            v_new = (v + (d_s / tau) * (V - v) + (dh * v / t["dx_up"]) * (v_up - v)
                     - (eta * d_s / (tau * t["dx_dn"])) * (rho_dn - rl) / (rl + kap) - merge) + nz
            out = (jnp.maximum(rho_new, 0.0), jnp.maximum(v_new, 0.0), wq)
            return out, out + (short,)

        T = w["q_in"].shape[1]
        B = w["rho0"].shape[0]
        xs = (jnp.arange(T), w["q_in"].T, w["v_in"].T, w["ghost"].T,
              jnp.moveaxis(w["ramp_q"], 1, 0), jnp.moveaxis(w["ramp_v"], 1, 0), jnp.moveaxis(noise, 1, 0))
        w0 = jnp.zeros((B, 1 + n_on))
        _, (rhos, vs, wqs, shorts) = jax.lax.scan(step, (w["rho0"], w["v0"], w0), xs)
        rho = jnp.concatenate([w["rho0"][:, None], jnp.moveaxis(rhos, 0, 1)], 1)
        v = jnp.concatenate([w["v0"][:, None], jnp.moveaxis(vs, 0, 1)], 1)
        if return_queue:
            # (rho, v, queues [B, T+1, origins], entry shortfall [B, T, origins] veh/h)
            return rho, v, jnp.concatenate([w0[:, None], jnp.moveaxis(wqs, 0, 1)], 1), jnp.moveaxis(shorts, 0, 1)
        return rho, v

    return simulate


# --------------------------------------------------------------------------- #
# Loss terms (simulation side; data-side features come in as constants)
# --------------------------------------------------------------------------- #
def _detrend(x, k):
    """x [B, T, X] -> (x - moving average over k steps, moving average); edges replicated
    (torch: avg_pool1d over a replicate-padded series)."""
    pad_l, pad_r = k // 2, k - 1 - k // 2
    xp = jnp.concatenate([jnp.repeat(x[:, :1], pad_l, 1), x, jnp.repeat(x[:, -1:], pad_r, 1)], 1)
    cs = jnp.concatenate([jnp.zeros_like(xp[:, :1]), jnp.cumsum(xp, 1)], 1)
    trend = (cs[:, k:] - cs[:, :-k]) / k
    return x - trend, trend


def make_wave_loss(T, d_s, C_trend, periods, bands, eps, amp_scale):
    """wave_loss(sim_v [B, T, X], emp=(e_log, e_amp, e_cong)) as in the PyTorch script."""
    k = int(min(C_trend / d_s, T // 2))
    lo_p, hi_p = periods[0], min(periods[1], T * d_s / 2.0)
    win = jnp.asarray(np.hanning(T))                   # == torch.hann_window(T, periodic=False)
    f = np.fft.rfftfreq(T, d_s)
    edges = np.geomspace(1.0 / hi_p, 1.0 / lo_p, bands + 1)
    masks = [((f >= edges[b]) & (f < edges[b + 1])) for b in range(bands)]
    wsum = float(np.sum(np.hanning(T) ** 2))

    def loss(sim_v, emp):
        e_log, e_amp, e_cong = emp
        d, _ = _detrend(sim_v, k)
        P = jnp.abs(jnp.fft.rfft(d * win[None, :, None], axis=1)) ** 2 / wsum
        bp = [P[:, m, :].sum(1) if m.any() else jnp.zeros_like(P[:, 0, :]) for m in masks]
        s_log = jnp.log(jnp.stack(bp, -1) + eps)
        s_amp = jnp.std(d, axis=1, ddof=1)               # torch .std(): unbiased
        w_ = e_cong / e_cong.size
        return (w_ * (((s_log - e_log) ** 2).mean(-1) + ((s_amp - e_amp) / amp_scale) ** 2)).sum()

    return loss


def make_wave_speed_loss(T, d_s, C_trend, max_lag_s, lag_step_s, gap):
    k = int(min(C_trend / d_s, T // 2))
    max_lag = int(max_lag_s / d_s)
    step = max(1, int(round(lag_step_s / d_s)))

    def loss(sim_v, emp):
        e_curve, m, e_share = emp
        d, _ = _detrend(sim_v, k)
        up = d[:, :, :-gap] * m[:, :, :-gap]
        dn = d[:, :, gap:] * m[:, :, gap:]
        norm = jnp.sqrt((up ** 2).sum(1) * (dn ** 2).sum(1) + 1.0)
        curves = []
        for lag in range(-max_lag, max_lag + 1, step):
            if lag >= 0:
                c = (dn[:, :T - lag] * up[:, lag:]).sum(1)
            else:
                c = (dn[:, -lag:] * up[:, :T + lag]).sum(1)
            curves.append(c / norm)
        s_curve = jnp.stack(curves, -1)
        w_ = e_share / e_share.size
        return (w_ * ((s_curve - e_curve) ** 2).mean(-1)).sum()

    return loss


def make_speed_dist_loss(scale, fill):
    def loss(sim_v, emp):
        e_srt, m, share = emp
        s_srt = jnp.sort(jnp.where(m > 0, sim_v, fill), axis=1)
        n = m.sum(1)
        per = (((s_srt - e_srt) / scale) ** 2).sum(1) / jnp.maximum(n, 1.0)
        w_ = share / share.size
        return (w_ * per).sum()

    return loss


# --------------------------------------------------------------------------- #
# One stage's loss
# --------------------------------------------------------------------------- #
def make_stage(fw, topo, pm, wb, d_s: float, scale, *, weights: dict, emp: dict, gap: int,
               fixed_noise=None, unit_noise=None, learn_noise: bool = False, bptt_steps=None,
               use_smooth: bool = False, cap_floor=None, cap_floor_weight: float = 0.0, det_bptt_steps=None,
               queue_weight: float = 0.0, supply_cons=None, supply_cons_weight: float = 0.0):
    """Jitted (value, value_and_grad) of one stage's loss in raw parameters.

    ``fw``: the PyTorch script's module (for constants); ``emp``: data-side features
    as produced by its *_features functions (None = term off); ``weights``: wave,
    speed, dist, smooth; ``fixed_noise`` [B, T, C] km/h for a fixed sigma (every
    simulation), or with ``learn_noise`` ``unit_noise`` (sigma = 1 draws) for the
    noisy wave-term simulation; ``cap_floor`` [mainline segments] per-lane capacity
    floors (veh/h/lane) for the capacity-floor penalty. Returns f(raw, md_raw, nraw)
    -> (total, parts) where parts = (eq5, wave, wave speed, speed dist, smooth,
    capacity floor, queue), all unweighted, as total() in the PyTorch fit();
    ``queue_weight`` > 0 adds the origin-queue penalty of the main simulation;
    ``supply_cons`` = (positions, rho_obs, q_obs, tol) with ``supply_cons_weight`` the
    supply-consistency penalty (parts gain it as their last entry)."""
    net = fw.net
    t = topo_arrays(topo)
    w = window_arrays(wb)
    sim = make_simulate(t, d_s, pm.supply, net.FLOW_EPS, net.DENSITY_EPS)
    lo, hi = jnp.asarray(_np(pm.lo)), jnp.asarray(_np(pm.hi))
    md_lo, md_hi = float(pm.md_lo), float(pm.md_hi)
    n_lo, n_hi = fw.NOISE_BOUNDS
    vmax, rmax, qmax = scale
    Wt = net.WEIGHTS
    main_idx = t["main_idx"]
    T = wb.T
    B, C = int(wb.rho0.shape[0]), t["C"]
    zero_noise = jnp.zeros((B, T, C))
    fixed = jnp.asarray(_np(fixed_noise)) if fixed_noise is not None else zero_noise
    unit = jnp.asarray(_np(unit_noise)) if unit_noise is not None else None
    use_noisy = learn_noise and unit is not None

    cv = lambda x: None if x is None else tuple(jnp.asarray(_np(a)) for a in x)  # noqa: E731
    e_wave, e_speed, e_dist = cv(emp.get("wave")), cv(emp.get("speed")), cv(emp.get("dist"))
    f_wave = make_wave_loss(T, d_s, fw.WAVE_TREND_S, fw.WAVE_PERIODS_S, fw.WAVE_BANDS, fw.WAVE_EPS,
                            fw.WAVE_AMP_SCALE) if e_wave is not None else None
    f_speed = make_wave_speed_loss(T, d_s, fw.WAVE_TREND_S, fw.WAVE_MAX_LAG_S, fw.WAVE_LAG_STEP_S,
                                   gap) if e_speed is not None else None
    f_dist = make_speed_dist_loss(fw.SPEED_DIST_SCALE, fw._DIST_FILL) if e_dist is not None else None

    cols = 7 if pm.supply else 6
    seg_m = float(_np(topo.L)[_np(topo.main_idx)].mean()) * 1000.0
    floor = jnp.asarray(_np(cap_floor)) if cap_floor is not None else None

    if supply_cons is not None:
        sc_idx = main_idx[jnp.asarray(_np(supply_cons[0]))]
        sc_rho, sc_q = jnp.asarray(_np(supply_cons[1])), jnp.asarray(_np(supply_cons[2]))
        sc_tol = float(supply_cons[3])

    def supply_consistency(p):
        vf, rc, alpha, rmax = p[sc_idx, 3:4], p[sc_idx, 4:5], p[sc_idx, 5:6], p[sc_idx, 6:7]
        cap = rc * vf * jnp.exp(-1.0 / alpha)
        S = cap * jnp.clip((rmax - sc_rho) / jnp.maximum(rmax - rc, 1e-6), 0.0, 1.0)
        return ((jnp.maximum(sc_q - (1.0 + sc_tol) * S, 0.0) / fw.SUPPLY_CONS_SCALE) ** 2).mean()

    def capacity_floor(p):
        cap = p[main_idx, 4] * p[main_idx, 3] * jnp.exp(-1.0 / p[main_idx, 5])
        return ((jnp.maximum(floor - cap, 0.0) / floor) ** 2).mean()

    def smooth(p):
        frac = (p[main_idx, :cols] - lo[main_idx, :cols]) / (hi[main_idx, :cols] - lo[main_idx, :cols])
        d = frac[1:] - frac[:-1]
        return (jnp.sqrt(d ** 2 + fw.SMOOTH_EPS ** 2) - fw.SMOOTH_EPS).mean() * (fw.SMOOTH_REF_M / seg_m)

    def total(raw, md_raw, nraw):
        p = lo + (hi - lo) * jax.nn.sigmoid(raw)
        md = md_lo + (md_hi - md_lo) * jax.nn.sigmoid(md_raw)
        # rho, v = sim(p, md, w, fixed)
        # rho, v = sim(p, md, w, fixed, det_bptt_steps)      # main (eq. 5) simulation, truncated if asked
        if queue_weight > 0:
            rho, v, _, queues = sim(p, md, w, fixed, det_bptt_steps, return_queue=True)   # queues := entry shortfall
        else:
            rho, v = sim(p, md, w, fixed, det_bptt_steps)
            queues = None
        r = rho[:, 1:][:, :, main_idx]
        vv = v[:, 1:][:, :, main_idx]
        base = (Wt["v"] * ((vv - w["obs_v"][:, 1:]) / vmax) ** 2 + Wt["rho"] * ((r - w["obs_rho"][:, 1:]) / rmax) ** 2
                + Wt["q"] * ((r * vv - w["obs_q"][:, 1:]) / qmax) ** 2).mean()
        if use_noisy:
            sigma = n_lo + (n_hi - n_lo) * jax.nn.sigmoid(nraw)
            _, vn = sim(p, md, w, sigma * unit, bptt_steps)
            vm = vn[:, 1:][:, :, main_idx]
        else:
            vm = vv
        z = jnp.zeros(())
        wv = f_wave(vm, e_wave) if f_wave else z
        ws = f_speed(vm, e_speed) if f_speed else z
        wd = f_dist(vm, e_dist) if f_dist else z
        sm = smooth(p) if use_smooth else z
        cf = capacity_floor(p) if floor is not None else z
        # qp = ((queues[:, 1:] / fw.QUEUE_SCALE_VEH) ** 2).mean() if queues is not None else z
        qp = ((queues / fw.ENTRY_SCALE_VEH_H) ** 2).mean() if queues is not None else z   # as queue_penalty
        sc = supply_consistency(p) if supply_cons is not None else z
        tot = (base + weights["wave"] * wv + weights["speed"] * ws + weights["dist"] * wd + weights["smooth"] * sm
               + cap_floor_weight * cf + queue_weight * qp + supply_cons_weight * sc)
        return tot, (base, wv, ws, wd, sm, cf, qp, sc)

    value = jax.jit(total)
    value_and_grad = jax.jit(jax.value_and_grad(total, argnums=(0, 1, 2), has_aux=True))
    return value, value_and_grad
