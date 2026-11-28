"""Calibrate network METANET on the full I-24 corridor by fitting forward simulations.

Forward (single-shooting) counterpart of sim_calibration_metanet_network_full.py.
Same model, grid, data and loss -- the dataset's segment network
(network_metanet_segments.json + macro_metanet_segments.parquet, via its
NetworkGrid), ramps as cells fed by counted flow, off-ramps split by measured exit
share, merge speed drop, the paper's eq. (5) on the mainline interior -- but the
traffic states are not unknowns. Only the parameters are (per mainline segment,
per ramp, one merge delta per road); every evaluation simulates each window
forward from its observed state and scores the simulation.

Why: with the states as unknowns (the IPOPT formulation) instability costs the
optimiser nothing and helps it bend trajectories onto the data, so the longer
the windows the more unstable the parameters it chose (westbound perturbation
growth x1.045 -> x1.106 -> x1.142 per 5 s step), until the result could not be
reproduced by simulating it, even within one window. Here the loss IS the
simulation, so a knife-edge parameter set simply scores badly.

* Simulator: a batched PyTorch copy of simulation.METANETModel's network form
  (density update with diverge shares, relaxation / convection / anticipation,
  flow-weighted merge speed, virtual downstream density at diverges, merge
  speed drop, zero-gradient off-ramp ends, boundary inputs; speed and density
  floored at 0 as the simulation does), float64. ``--check`` compares it with
  sim_calibration_metanet_network_full.forward_simulate (simulation.py) on every
  window and exits.
* Windows: each day's horizon is cut into windows of the current stage's length,
  each starting from the observed state; all windows of all days are simulated
  as one batch and share the parameters. ``--window-minutes 5 10 30`` (default)
  runs three stages, each continuing from the last: short windows first, where
  gradients through the unstable dynamics stay tame, then longer ones, which
  expose slow failures (an eastbound 10-minute fit stalled a segment over an hour).
* Parameters: bounded by a sigmoid map onto the network script's bounds (tau's
  floor raised to the step, as there); initialised from ``--warm-start-from``
  results (one per road) or bound midpoints, plus ``--starts`` - 1 random starts.
  Optimiser: L-BFGS with a strong-Wolfe line search; a stage whose loss turns
  non-finite keeps its best parameters.
* Reported per day, as the network script does: the fit of the windowed
  simulations (last stage), the free-running whole horizon simulated with
  simulation.py, and the growth rate of a small perturbation (twin runs over the
  first 10 minutes). Writes result JSONs (network script's format) and a
  two-road metanet_params_full.json candidate.

Usage::

    python3.12 sim_calibration_metanet_network_full_forward.py --check
    python3.12 sim_calibration_metanet_network_full_forward.py --days 2022-11-29 2022-11-30 \
        --warm-start-from <WB result>.json <EB result>.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import sim_calibration_metanet_network_full as net
import metanet_segments_full as msf  # grid defaults

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = list(net.BOUNDS)  # tau_s, eta_km2_per_h, kappa_veh_per_km_lane, v_free_kmh, rho_crit_veh_per_km_lane, alpha
# Supply constraint (--supply): jam density per lane, a 7th parameter per cell. The
# data's standstill densities are ~60-90 veh/km/lane (up to ~135 at the tight end),
# so the bounds leave room on both sides.
RHO_MAX = "rho_max_veh_per_km_lane"
RHO_MAX_BOUNDS = (40.0, 200.0)
ALL_PARAMS = PARAMS + [RHO_MAX]
DT = torch.float64


# --------------------------------------------------------------------------- #
# Topology and window data as tensors
# --------------------------------------------------------------------------- #
class Topology:
    """The road's cells (grid.cells order) as index arrays and matrices."""

    def __init__(self, g: "net.NetworkGrid"):
        self.cells = list(g.cells)
        C = len(self.cells)
        idx = {c: i for i, c in enumerate(self.cells)}
        self.idx = idx
        self.L = torch.tensor([g.L[c] for c in self.cells], dtype=DT)        # km
        self.lam = torch.tensor([g.lam[c] for c in self.cells], dtype=DT)
        self.is_main = torch.tensor([g.kind[c] == "main" for c in self.cells])
        self.first = idx[f"m{g.interior[0]}"]
        self.last = idx[f"m{g.interior[-1]}"]
        self.onramps = sorted(g.onramps)
        self.on_idx = torch.tensor([idx[r] for r in self.onramps], dtype=torch.long)
        self.ghost_lam = float(g.lam_main[g.n - 1])

        def share(p, c):
            offs = [s for s in g.succs[p] if g.kind[s] == "off"]
            if c in offs:
                return g.exit_share[c]
            return 1.0 - sum(g.exit_share[s] for s in offs)

        S = torch.zeros(C, C, dtype=DT)          # S[p, c]: share of p's outflow into c
        Pm = torch.zeros(C, C, dtype=DT)         # multi-pred indicator  [p, c]
        Pr = torch.zeros(C, C, dtype=DT)         # on-ramp preds of a merge [p, c]
        Sm = torch.zeros(C, C, dtype=DT)         # multi-succ indicator [s, c]
        up_single = torch.zeros(C, dtype=torch.long)
        dn_single = torch.zeros(C, dtype=torch.long)
        up_mode = []   # 0 none-boundary handled separately, 1 single, 2 multi
        dn_mode = []   # 0 zero-gradient, 1 single, 2 multi, 3 ghost
        dx_up = torch.zeros(C, dtype=DT)
        dx_dn = torch.zeros(C, dtype=DT)
        for c in self.cells:
            i = idx[c]
            for p in g.preds[c]:
                S[idx[p], i] = share(p, c)
            ps, ss = g.preds[c], g.succs[c]
            if len(ps) > 1:
                up_mode.append(2)
                for p in ps:
                    Pm[idx[p], i] = 1.0
                    if g.kind[p] == "on":
                        Pr[idx[p], i] = 1.0
                dx_up[i] = g.L[c]
            elif len(ps) == 1:
                up_mode.append(1)
                up_single[i] = idx[ps[0]]
                dx_up[i] = 0.5 * (g.L[ps[0]] + g.L[c])
            else:
                up_mode.append(0)
                dx_up[i] = g.L[c]
            if len(ss) > 1:
                dn_mode.append(2)
                for s in ss:
                    Sm[idx[s], i] = 1.0
                dx_dn[i] = g.L[c]
            elif len(ss) == 1:
                dn_mode.append(1)
                dn_single[i] = idx[ss[0]]
                dx_dn[i] = 0.5 * (g.L[c] + g.L[ss[0]])
            elif c == f"m{g.interior[-1]}":
                dn_mode.append(3)
                dx_dn[i] = g.L[c]
            else:
                dn_mode.append(0)
                dx_dn[i] = g.L[c]
        self.S, self.Pm, self.Pr, self.Sm = S, Pm, Pr, Sm
        self.up_mode = torch.tensor(up_mode)
        self.dn_mode = torch.tensor(dn_mode)
        self.up_single, self.dn_single = up_single, dn_single
        self.dx_up, self.dx_dn = dx_up, dx_dn
        self.has_ramp_pred = (Pr.sum(0) > 0)
        self.main_x = list(g.interior)
        self.main_idx = torch.tensor([idx[f"m{x}"] for x in g.interior], dtype=torch.long)


class WindowBatch:
    """Inputs and observations of a list of windows (same length T), batched."""

    def __init__(self, windows: List["net.NetworkGrid"], topo: Topology):
        T = windows[0].K
        self.T = T
        X = topo.main_x
        stack = lambda f: torch.tensor(np.stack([f(w) for w in windows]), dtype=DT)  # noqa: E731
        self.q_in = stack(lambda w: w.q[:T, 0])
        self.v_in = stack(lambda w: w.v[:T, 0])
        self.ghost = stack(lambda w: w.rho[:T, w.n - 1] / topo.ghost_lam)
        if topo.onramps:
            self.ramp_q = stack(lambda w: np.stack([w.ramp_q[r][:T] for r in topo.onramps], axis=1))
            self.ramp_v = stack(lambda w: np.stack([w.ramp_v[r][:T] for r in topo.onramps], axis=1))
        self.obs_rho = stack(lambda w: w.rho[:, X])
        self.obs_v = stack(lambda w: w.v[:, X])
        self.obs_q = stack(lambda w: w.q[:, X])
        self.noise = None  # [B, T, C] km/h process noise on the speed update (speed_noise_draws), None = off

        def init(w):
            r0, v0 = [], []
            for c in topo.cells:
                if c.startswith("m"):
                    x = int(c[1:])
                    r0.append(max(float(w.rho[0, x]), net.RHO_FLOOR))
                    v0.append(max(float(w.v[0, x]), 0.0))
                else:
                    v = max(float(w.ramp_v[c][0]), 1.0)
                    v0.append(v)
                    r0.append(max(float(w.ramp_q[c][0]) / v, net.RHO_FLOOR))
            return np.array(r0), np.array(v0)

        inits = [init(w) for w in windows]
        self.rho0 = torch.tensor(np.stack([a for a, _ in inits]), dtype=DT)
        self.v0 = torch.tensor(np.stack([b for _, b in inits]), dtype=DT)


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
class ParamMap:
    """Unconstrained raw tensors <-> bounded paper-unit parameters."""

    def __init__(self, g: "net.NetworkGrid", topo: Topology):
        lo, hi = [], []
        for c in topo.cells:
            b = dict(net.BOUNDS if g.kind[c] == "main" else net.RAMP_BOUNDS)
            b[RHO_MAX] = RHO_MAX_BOUNDS
            row_lo, row_hi = [], []
            for k in ALL_PARAMS:
                l, h = b[k]
                if k == "tau_s":
                    l, h = max(l, g.d_s), max(h, g.d_s)
                row_lo.append(l)
                row_hi.append(h)
            lo.append(row_lo)
            hi.append(row_hi)
        self.lo = torch.tensor(lo, dtype=DT)      # [C, 7]; column 6 (rho_max) used only with --supply
        self.hi = torch.tensor(hi, dtype=DT)
        self.md_lo, self.md_hi = net.MERGE_DELTA_BOUNDS
        self.supply = False  # set by the caller (--supply)

    def bounded(self, raw: torch.Tensor, md_raw: torch.Tensor):
        p = self.lo + (self.hi - self.lo) * torch.sigmoid(raw)
        md = self.md_lo + (self.md_hi - self.md_lo) * torch.sigmoid(md_raw)
        return p, md

    def raw_from(self, values: torch.Tensor, md: float):
        frac = ((values - self.lo) / (self.hi - self.lo)).clamp(1e-6, 1 - 1e-6)
        mdf = min(max((md - self.md_lo) / (self.md_hi - self.md_lo), 1e-6), 1 - 1e-6)
        return torch.log(frac / (1 - frac)), torch.tensor(math.log(mdf / (1 - mdf)), dtype=DT)

    def to_dicts(self, topo: Topology, p: torch.Tensor, md: torch.Tensor) -> dict:
        keys = ALL_PARAMS if self.supply else PARAMS
        params = {c: {k: float(p[i, j]) for j, k in enumerate(keys)} for i, c in enumerate(topo.cells)}
        return {"params": params, "merge_delta": float(md)}


# --------------------------------------------------------------------------- #
# Simulator (paper units: veh/km, km/h, veh/h, km, h)
# --------------------------------------------------------------------------- #
def simulate(topo: Topology, wb: WindowBatch, p: torch.Tensor, md: torch.Tensor, d_s: float, supply: bool = False):
    """Batched forward simulation; returns rho, v of shape [B, T+1, C]. With
    ``supply`` the receiving-flow limit of METANETParams.rho_max (column 6 of p)."""
    tau, eta, kap, vf, rc, alpha = (p[:, j] for j in range(6))
    rho_max = p[:, 6] if supply else None
    dh = d_s / 3600.0
    L, lam = topo.L, topo.lam
    single_up = topo.up_mode == 1
    multi_up = topo.up_mode == 2
    single_dn = topo.dn_mode == 1
    multi_dn = topo.dn_mode == 2
    ghost_dn = topo.dn_mode == 3
    no_succ = (topo.dn_mode == 3) | (topo.dn_mode == 0)   # discharge freely out of the network
    first = torch.tensor([topo.first])
    if supply:
        cap = lam * rc * vf * torch.exp(-1.0 / alpha)               # veh/h, all lanes
        gap = torch.clamp(rho_max - rc, min=1e-6)
    rho, v = wb.rho0, wb.v0
    rhos, vs = [rho], [v]
    for t in range(wb.T):
        q = rho * v
        if not supply:
            inflow = q @ topo.S
            inflow = inflow.index_add(1, first, wb.q_in[:, t:t + 1])
            if topo.onramps:
                inflow = inflow.index_add(1, topo.on_idx, wb.ramp_q[:, t, :])
            rho_new = rho + (dh / L) * (inflow - q)
        else:
            # As Simulation._compute_active_edge_flows with METANET's receiving flow:
            # each edge min(demand share, receiving supply), then a receiver's inflows
            # scaled down together if they exceed its supply; boundary inflows capped by
            # supply; cells with no successor discharge their whole q.
            S = cap * torch.clamp((rho_max - rho / lam) / gap, 0.0, 1.0)               # [B, C]
            D = q.unsqueeze(2) * topo.S.unsqueeze(0)                                    # [B, p, c]
            F1 = torch.minimum(D, S.unsqueeze(1))
            tot = F1.sum(1)
            scale = torch.where(tot > S, S / torch.clamp(tot, min=1e-300), torch.ones_like(tot))
            F = F1 * scale.unsqueeze(1)
            inflow = F.sum(1)
            outflow = F.sum(2) + torch.where(no_succ, q, torch.zeros_like(q))
            ext = torch.zeros_like(q)
            ext = ext.index_add(1, first, torch.minimum(wb.q_in[:, t:t + 1], S[:, first]))
            if topo.onramps:
                ext = ext.index_add(1, topo.on_idx, torch.minimum(wb.ramp_q[:, t, :], S[:, topo.on_idx]))
            rho_new = rho + (dh / L) * (inflow + ext - outflow)

        rl = rho / lam
        V = vf * torch.exp(-(1.0 / alpha) * (torch.clamp(rho, min=1e-12) / (rc * lam)) ** alpha)
        # upstream speed
        num = (q * v) @ topo.Pm
        den = q @ topo.Pm
        v_multi = (num + net.FLOW_EPS * v) / (den + net.FLOW_EPS)
        v_up = torch.where(multi_up, v_multi, torch.where(single_up, v[:, topo.up_single], v))
        bvals = v_up.clone()
        bvals[:, topo.first] = wb.v_in[:, t]
        if topo.onramps:
            bvals[:, topo.on_idx] = wb.ramp_v[:, t, :]
        v_up = bvals
        # downstream per-lane density
        dn_multi = (rl * rl) @ topo.Sm / (rl @ topo.Sm + net.DENSITY_EPS)
        rho_dn = torch.where(multi_dn, dn_multi, torch.where(single_dn, rl[:, topo.dn_single], rl))
        rho_dn = torch.where(ghost_dn, wb.ghost[:, t:t + 1].expand_as(rl), rho_dn)
        # merge speed drop
        ramp_in = q @ topo.Pr
        merge = torch.where(topo.has_ramp_pred, md * dh * ramp_in * v / (L * lam * (rl + kap)),
                            torch.zeros_like(v))
        v_new = (v + (d_s / tau) * (V - v) + (dh * v / topo.dx_up) * (v_up - v)
                 - (eta * d_s / (tau * topo.dx_dn)) * (rho_dn - rl) / (rl + kap) - merge)
        if wb.noise is not None:
            # process noise (km/h, pre-scaled per cell; see speed_noise_draws)
            v_new = v_new + wb.noise[:, t]
        rho = torch.clamp(rho_new, min=0.0)
        v = torch.clamp(v_new, min=0.0)
        rhos.append(rho)
        vs.append(v)
    return torch.stack(rhos, 1), torch.stack(vs, 1)


def speed_noise_draws(topo: Topology, wb: WindowBatch, d_s: float, speed_noise_kmh: float, seed: int) -> torch.Tensor:
    """Process noise for the speed update, the same as simulation.METANETModel's:
    per step and mainline cell sigma * N(0, 1) with
    sigma = speed_noise_kmh * sqrt(d_s / 60) * sqrt(100 m / L) (km/h); ramps get none.
    Drawn once per stage from ``seed`` (common random numbers): every evaluation of
    the stage sees the same noise, so the loss stays deterministic and differentiable
    and the parameters are fitted with the noise present rather than without it."""
    gen = torch.Generator().manual_seed(int(seed))
    xi = torch.randn(wb.rho0.shape[0], wb.T, len(topo.cells), generator=gen, dtype=DT)
    sigma = speed_noise_kmh * math.sqrt(d_s / 60.0) * torch.sqrt(0.1 / topo.L)   # topo.L in km
    sigma = torch.where(topo.is_main, sigma, torch.zeros_like(sigma))
    return xi * sigma


def loss_fn(topo: Topology, wb: WindowBatch, rho: torch.Tensor, v: torch.Tensor, scale: Tuple[float, float, float]):
    """Eq. (5) on the mainline interior over predicted steps, as a mean per point."""
    vmax, rmax, qmax = scale
    r = rho[:, 1:, topo.main_idx]
    vv = v[:, 1:, topo.main_idx]
    terms = (net.WEIGHTS["v"] * ((vv - wb.obs_v[:, 1:]) / vmax) ** 2
             + net.WEIGHTS["rho"] * ((r - wb.obs_rho[:, 1:]) / rmax) ** 2
             + net.WEIGHTS["q"] * ((r * vv - wb.obs_q[:, 1:]) / qmax) ** 2)
    return terms.mean()


# --------------------------------------------------------------------------- #
# Wave structure (phase-insensitive)
# --------------------------------------------------------------------------- #
WAVE_TREND_S = 600.0       # detrending window: speed minus its 10-minute moving average
WAVE_PERIODS_S = (60.0, 1200.0)  # spectral bands between 1 and 20 minutes
WAVE_BANDS = 6
WAVE_EPS = 0.5             # (km/h)^2 floor on band power, so near-silent segments don't dominate the logs
WAVE_AMP_SCALE = 10.0      # km/h, normalises the amplitude mismatch
CONGESTED_KMH = 60.0       # a segment-time counts as congested when its trend speed is below this


def _detrend(x: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """x [B, T, X] -> (x - moving average over k steps, moving average); edges replicated."""
    xt = x.permute(0, 2, 1)
    pad_l, pad_r = k // 2, k - 1 - k // 2
    trend = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(xt, (pad_l, pad_r), mode="replicate"),
                                           kernel_size=k, stride=1).permute(0, 2, 1)
    return x - trend, trend


def wave_features(v: torch.Tensor, d_s: float):
    """Stop-and-go features of speeds v [B, T, X] (km/h): log band powers [B, X, bands]
    of the detrended speed (Hann-windowed spectrum), its amplitude (std) [B, X], and
    the congested share of each segment's time [B, X]. None if the window is too
    short to resolve the bands."""
    T = v.shape[1]
    k = int(min(WAVE_TREND_S / d_s, T // 2))
    lo_p, hi_p = WAVE_PERIODS_S[0], min(WAVE_PERIODS_S[1], T * d_s / 2.0)
    if k < 3 or hi_p <= 2 * lo_p:
        return None
    d, trend = _detrend(v, k)
    win = torch.hann_window(T, periodic=False, dtype=v.dtype)
    P = torch.abs(torch.fft.rfft(d * win[None, :, None], dim=1)) ** 2 / (win ** 2).sum()
    f = torch.fft.rfftfreq(T, d_s, dtype=v.dtype)
    edges = np.geomspace(1.0 / hi_p, 1.0 / lo_p, WAVE_BANDS + 1)
    bands = []
    for b in range(WAVE_BANDS):
        m = (f >= edges[b]) & (f < edges[b + 1])
        bands.append(P[:, m, :].sum(1) if bool(m.any()) else torch.zeros_like(P[:, 0, :]))
    logpow = torch.log(torch.stack(bands, -1) + WAVE_EPS)
    amp = d.std(dim=1)
    congested = (trend < CONGESTED_KMH).to(v.dtype).mean(1)
    return logpow, amp, congested


def wave_loss(sim_v: torch.Tensor, emp_feat, d_s: float) -> torch.Tensor:
    """Mismatch of the simulation's stop-and-go structure with the data's, per
    segment and window, weighted by how congested the data is there (free-flowing
    segments have no waves to match): mean squared log-band-power difference plus
    the squared amplitude difference over WAVE_AMP_SCALE."""
    sim_feat = wave_features(sim_v, d_s)
    if sim_feat is None or emp_feat is None:
        return torch.zeros((), dtype=sim_v.dtype)
    s_log, s_amp, _ = sim_feat
    e_log, e_amp, e_cong = emp_feat
    # w = e_cong / torch.clamp(e_cong.sum(), min=1e-9)  # normalised within the road: a road with
    # little congestion put the whole term's weight on its few congested points (EB eq5 0.033 -> 0.064)
    w = e_cong / e_cong.numel()  # absolute congested share: a rarely congested road contributes little
    spec = ((s_log - e_log) ** 2).mean(-1)
    ampt = ((s_amp - e_amp) / WAVE_AMP_SCALE) ** 2
    return (w * (spec + ampt)).sum()


# Wave speed: how a stop-and-go wave at one segment reappears 600 m away. The
# lagged correlation of the detrended speeds of segment pairs WAVE_PAIR_GAP apart,
# over lags of +-WAVE_MAX_LAG_S, peaks at the travel time of the waves (600 m at
# -20 km/h is 108 s). Matching the whole correlation-vs-lag curve to the data's
# pins the wave speed (the peak's lag) and how coherent waves stay over 600 m (its
# height), and, unlike picking the best lag, it is differentiable.
# WAVE_PAIR_GAP = 3            # segments (3 x 200 m = 600 m)
WAVE_PAIR_DIST_M = 600.0     # distance between the paired segments, whatever the grid


def wave_pair_gap(seg_m: float) -> int:
    """Segments between a wave-speed pair: WAVE_PAIR_DIST_M on this grid (3 at 200 m, 6 at 100 m)."""
    return max(1, int(round(WAVE_PAIR_DIST_M / seg_m)))
WAVE_MAX_LAG_S = 300.0
WAVE_LAG_STEP_S = 10.0       # lag resolution of the curve (2 steps of 5 s)


def wave_speed_features(v: torch.Tensor, d_s: float, congested_mask: Optional[torch.Tensor] = None,
                        gap: int = 3):
    """Lagged correlation curves [B, pairs, lags] of the detrended speeds v [B, T, X]
    (km/h) between segments j and j + gap (wave_pair_gap: WAVE_PAIR_DIST_M apart),
    plus the mask [B, T, X] used (where the data's trend speed is congested; built
    from v itself when not given, i.e. for the data) and each pair's congested share
    [B, pairs]. Positive lag = the upstream segment j lags the downstream one, i.e.
    an upstream-travelling wave. None if the window is too short."""
    T, X = v.shape[1], v.shape[2]
    k = int(min(WAVE_TREND_S / d_s, T // 2))
    max_lag = int(WAVE_MAX_LAG_S / d_s)
    if k < 3 or X <= gap or T <= 4 * max_lag:
        return None
    d, trend = _detrend(v, k)
    if congested_mask is None:
        congested_mask = (trend < CONGESTED_KMH).to(v.dtype)
    m = congested_mask
    # up = d[:, :, :-WAVE_PAIR_GAP] * m[:, :, :-WAVE_PAIR_GAP]   (fixed 3 segments = 600 m only at 200 m)
    # dn = d[:, :, WAVE_PAIR_GAP:] * m[:, :, WAVE_PAIR_GAP:]
    up = d[:, :, :-gap] * m[:, :, :-gap]
    dn = d[:, :, gap:] * m[:, :, gap:]
    # norm = torch.sqrt((up ** 2).sum(1) * (dn ** 2).sum(1)) + 1.0  # NaN gradient: d sqrt/dx = inf at 0 (empty mask)
    # +1 (km/h)^4 inside the root: silent pairs -> ~0 (not 0/0), and a finite gradient at 0.
    norm = torch.sqrt((up ** 2).sum(1) * (dn ** 2).sum(1) + 1.0)
    step = max(1, int(round(WAVE_LAG_STEP_S / d_s)))
    curves = []
    for lag in range(-max_lag, max_lag + 1, step):
        if lag >= 0:
            c = (dn[:, :T - lag] * up[:, lag:]).sum(1)
        else:
            c = (dn[:, -lag:] * up[:, :T + lag]).sum(1)
        curves.append(c / norm)
    share = torch.minimum(m[:, :, :-gap].mean(1), m[:, :, gap:].mean(1))
    return torch.stack(curves, -1), m, share


def wave_speed_loss(sim_v: torch.Tensor, emp_feat, d_s: float, gap: int = 3) -> torch.Tensor:
    """Mean squared difference of the simulation's lagged-correlation curves from the
    data's (same congested mask, from the data), per pair, weighted by the pair's
    congested share."""
    if emp_feat is None:
        return torch.zeros((), dtype=sim_v.dtype)
    e_curve, e_mask, e_share = emp_feat
    sim_feat = wave_speed_features(sim_v, d_s, congested_mask=e_mask, gap=gap)
    if sim_feat is None:
        return torch.zeros((), dtype=sim_v.dtype)
    # w = e_share / torch.clamp(e_share.sum(), min=1e-9)  # normalised within the road (see wave_loss)
    w = e_share / e_share.numel()
    return (w * ((sim_feat[0] - e_curve) ** 2).mean(-1)).sum()


def wave_speed_np(v: np.ndarray, d_s: float, seg_m: float) -> float:
    """Median wave speed (km/h, negative = upstream) over segment pairs WAVE_PAIR_DIST_M
    apart, from the lag of the peak correlation of the detrended speeds (report only)."""
    gap = wave_pair_gap(seg_m)
    with torch.no_grad():
        f = wave_speed_features(torch.as_tensor(v, dtype=DT)[None], d_s, gap=gap)
    if f is None:
        return float("nan")
    curves, _, share = f
    step = max(1, int(round(WAVE_LAG_STEP_S / d_s)))
    lags = np.arange(-int(WAVE_MAX_LAG_S / d_s), int(WAVE_MAX_LAG_S / d_s) + 1, step) * d_s
    speeds = []
    for j in range(curves.shape[1]):
        if float(share[0, j]) < 0.1:
            continue
        lag = lags[int(torch.argmax(curves[0, j]))]
        if abs(lag) > 1e-9:
            speeds.append(-gap * seg_m / 1000.0 / (lag / 3600.0))
    return float(np.median(speeds)) if speeds else float("nan")


# Speed distribution during congestion: per window and segment, the data's
# congested time steps (10-minute trend below CONGESTED_KMH) are taken, and the
# simulation's speeds at those same steps are sorted and compared with the data's
# sorted speeds (a 1-D Wasserstein-2 distance). Phase-insensitive within a window,
# but it sees what the spectrum and amplitude can trade away: missing dips (the low
# end of the distribution) and missing recoveries between waves, i.e. waves merged
# into one jam (the high end).
SPEED_DIST_SCALE = 10.0      # km/h
_DIST_FILL = 1.0e3           # km/h, parks non-congested steps at the end of both sorts


def speed_dist_features(v: torch.Tensor, d_s: float):
    """(sorted data speeds with non-congested steps parked at the end [B, T, X],
    congested mask [B, T, X], congested share [B, X]) of the data's speeds v [B, T, X]
    (km/h); None if the window is too short for the 10-minute trend."""
    T = v.shape[1]
    k = int(min(WAVE_TREND_S / d_s, T // 2))
    if k < 3:
        return None
    _, trend = _detrend(v, k)
    m = (trend < CONGESTED_KMH).to(v.dtype)
    srt = torch.sort(torch.where(m > 0, v, torch.full_like(v, _DIST_FILL)), dim=1).values
    return srt, m, m.mean(1)


def speed_dist_loss(sim_v: torch.Tensor, emp_feat) -> torch.Tensor:
    """Mean over the data's congested steps of the squared difference of sorted sim and
    data speeds (/ SPEED_DIST_SCALE), per window and segment, weighted by congested share."""
    if emp_feat is None:
        return torch.zeros((), dtype=sim_v.dtype)
    e_srt, m, share = emp_feat
    s_srt = torch.sort(torch.where(m > 0, sim_v, torch.full_like(sim_v, _DIST_FILL)), dim=1).values
    n = m.sum(1)                                            # congested steps per (window, segment)
    sq = (((s_srt - e_srt) / SPEED_DIST_SCALE) ** 2).sum(1)  # parked steps contribute exactly 0
    per = sq / torch.clamp(n, min=1.0)
    # w = share / torch.clamp(share.sum(), min=1e-9)  # normalised within the road (see wave_loss)
    w = share / share.numel()
    return (w * per).sum()


# Smoothness of the mainline parameters along the road: the fits so far are a
# patchwork (e.g. per-lane capacity 4208 / 1251 / 1002 / 1036 / 2291 veh/h over WB
# segments 22-26) that only works at 200 m / 5 s and creates artificial bottlenecks
# that pin jams. Penalty: neighbouring interior segments' parameters, as fractions of
# their bounds, through a Charbonnier (smooth absolute value) -- total-variation-like,
# so genuine steps (a lane drop, a real bottleneck) stay affordable while noise is not.
SMOOTH_EPS = 0.01
SMOOTH_REF_M = 200.0  # the penalty is variation per 200 m of road, so a weight means the same on any grid


def smoothness_penalty(pm: "ParamMap", topo: "Topology", p: torch.Tensor) -> torch.Tensor:
    cols = 7 if pm.supply else 6
    idx = topo.main_idx
    frac = (p[idx, :cols] - pm.lo[idx, :cols]) / (pm.hi[idx, :cols] - pm.lo[idx, :cols])
    d = frac[1:] - frac[:-1]
    # return (torch.sqrt(d ** 2 + SMOOTH_EPS ** 2) - SMOOTH_EPS).mean()
    # Mean per pair would halve at 100 m (twice the pairs, each step split over two):
    # scaled to variation per SMOOTH_REF_M of road instead (x1 at 200 m, x2 at 100 m).
    seg_m = float(topo.L[idx].mean()) * 1000.0
    return (torch.sqrt(d ** 2 + SMOOTH_EPS ** 2) - SMOOTH_EPS).mean() * (SMOOTH_REF_M / seg_m)


def wave_stats_np(v: np.ndarray, d_s: float) -> dict:
    """Plain-numpy wave summary of speeds v [T, X] (km/h) for the report: amplitude of
    speed minus its 10-minute mean where congested, and median dominant period."""
    k = int(WAVE_TREND_S / d_s)
    kernel = np.ones(k) / k
    trend = np.array([np.convolve(v[:, j], kernel, mode="same") for j in range(v.shape[1])]).T
    d = v - trend
    mask = trend < CONGESTED_KMH
    periods = []
    for j in range(v.shape[1]):
        m = mask[:, j]
        if m.sum() < 2 * k:
            continue
        x = d[m, j] - d[m, j].mean()
        f = np.fft.rfftfreq(len(x), d_s)
        P = np.abs(np.fft.rfft(x)) ** 2
        band = (f > 1 / WAVE_PERIODS_S[1]) & (f < 1 / WAVE_PERIODS_S[0])
        if band.any():
            periods.append(1 / f[band][np.argmax(P[band])])
    return {"amplitude_kmh": float(np.std(d[mask])) if mask.any() else float("nan"),
            "period_min": float(np.median(periods) / 60.0) if periods else float("nan")}


# --------------------------------------------------------------------------- #
def windows_of(grids: List["net.NetworkGrid"], minutes: float) -> Tuple[List, int]:
    g0 = grids[0]
    W = int(round(minutes * 60.0 / g0.d_s))
    if W <= 0 or g0.K % W:
        raise SystemExit(f"window {minutes} min does not divide the {g0.K}-step horizon")
    return [(d, s, net.grid_window(g, s, W)) for d, g in enumerate(grids) for s in range(0, g.K, W)], W


def initial_values(pm: ParamMap, topo: Topology, warm: Optional[str], rng: Optional[np.random.Generator],
                   rho_max_init: float = 120.0):
    if warm is not None:
        r = json.load(open(warm))
        # A result from another grid (e.g. 200 m vs 100 m) has other segment indices.
        main = [c for c in topo.cells if c.startswith("m")]
        if len(r["params_paper_units"]) != len(main):
            raise SystemExit(f"--warm-start-from {warm}: {len(r['params_paper_units'])} mainline segments "
                             f"(segment length {r.get('grid', {}).get('segment_length_m', '?')} m), but this grid has "
                             f"{len(main)}; warm starts only work on the same grid")
        params = {f"m{x}": q for x, q in r["params_paper_units"].items()}
        params.update(r.get("ramp_params_paper_units") or {})
        # A result without the supply constraint has no rho_max: start it at rho_max_init.
        vals = torch.tensor([[params[c][k] for k in PARAMS] + [params[c].get(RHO_MAX, rho_max_init)]
                             for c in topo.cells], dtype=DT)
        return pm.raw_from(vals, float(r.get("merge_delta", 0.0)))
    if rng is None:
        return torch.zeros_like(pm.lo), torch.tensor(0.0, dtype=DT)   # bound midpoints
    return (torch.tensor(rng.normal(0.0, 1.0, pm.lo.shape), dtype=DT),
            torch.tensor(float(rng.normal()), dtype=DT))


def capacity_warm_start(pm: ParamMap, topo: Topology, grids: List["net.NetworkGrid"], raw: torch.Tensor,
                        md_raw: torch.Tensor, margin: float) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Make the starting parameters consistent with the supply constraint.

    Under --supply a cell can never accept more than its equilibrium-curve capacity
    lambda * rho_crit * v_free * exp(-1/alpha). Plain-METANET fits carry no such
    limit (flow = rho v can exceed it), and many of their cells imply capacities
    below the flows observed there (westbound: 28 of 31 segments, at 0.4-0.95x), so
    starting from them makes artificial bottlenecks that small optimiser steps
    escape only slowly (eastbound loss 3.6-17 vs 0.03). Here every cell whose
    capacity is below ``margin`` x its peak observed flow (mainline: macro data,
    ramps: counted flow, over all days) gets rho_crit raised to reach it, then
    v_free if rho_crit hits its bound, then alpha; rho_max is kept >= rho_crit + 10.
    Returns (raw, md_raw, number of cells adjusted).
    """
    p, md = pm.bounded(raw, md_raw)
    vals = p.detach().clone()
    peak = {}
    for c in topo.cells:
        if c.startswith("m"):
            x = int(c[1:])
            peak[c] = max(float(np.max(g.q[:, x])) for g in grids)
        else:
            peak[c] = max(float(np.max(g.ramp_q[c])) for g in grids)
    j_rc, j_vf, j_a, j_rm = PARAMS.index("rho_crit_veh_per_km_lane"), PARAMS.index("v_free_kmh"), \
        PARAMS.index("alpha"), ALL_PARAMS.index(RHO_MAX)
    lam = topo.lam
    adjusted = 0
    for i, c in enumerate(topo.cells):
        need = margin * peak[c]
        cap = lambda: float(lam[i] * vals[i, j_rc] * vals[i, j_vf] * torch.exp(-1.0 / vals[i, j_a]))  # noqa: E731
        if cap() >= need or need <= 0:
            continue
        adjusted += 1
        for j in (j_rc, j_vf, j_a):
            if cap() >= need:
                break
            hi = float(pm.hi[i, j]) * (1 - 1e-6)
            if j == j_a:
                # capacity rises with alpha through exp(-1/alpha); solve for it directly.
                base = float(lam[i] * vals[i, j_rc] * vals[i, j_vf])
                target = -1.0 / math.log(min(need / base, 1 - 1e-9)) if need < base else hi
                vals[i, j] = min(max(target, float(vals[i, j])), hi)
            else:
                vals[i, j] = min(float(vals[i, j]) * need / cap(), hi)
        vals[i, j_rm] = max(float(vals[i, j_rm]), float(vals[i, j_rc]) + 10.0)
    raw_new, md_new = pm.raw_from(vals, float(md))
    return raw_new, md_new, adjusted


def fit(topo, pm, grids, stages, iters, raw0, md0, log_prefix,
        optimizer: str = "lbfgs", lr: float = 0.01, clip_grad: float = 1.0,
        wave_weight: float = 0.0, wave_min_window: float = 30.0,
        checkpoint=None, wave_speed_weight: float = 0.0, speed_dist_weight: float = 0.0,
        smooth_weight: float = 0.0, speed_noise_kmh: float = 0.0,
        noise_seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor, float, List]:
    """Fit the parameters over the window stages. ``optimizer``:

    * "lbfgs": L-BFGS with a strong-Wolfe line search (default). Fast on smooth
      losses, but it stops when the line search fails, which it did after 20-90
      evaluations on westbound's long windows (kinks from the 0 floors, huge
      gradients through unstable dynamics).
    * "adam": ``iters`` Adam steps of learning rate ``lr`` with the gradient norm
      clipped to ``clip_grad``: no line search, so it keeps making (small) progress
      on rough losses. The best parameters seen are kept either way.

    Loss: eq. (5) (loss_fn), plus ``wave_weight`` x wave_loss -- the phase-insensitive
    stop-and-go mismatch -- in stages whose windows are at least ``wave_min_window``
    minutes (shorter windows cannot resolve the 1-20 minute bands), plus
    ``wave_speed_weight`` x wave_speed_loss -- the 600 m lagged-correlation curves,
    i.e. how fast and how coherently waves travel upstream -- in the same stages, plus
    ``speed_dist_weight`` x speed_dist_loss (sorted congested speeds: missing dips and
    missing recoveries) in the same stages, plus ``smooth_weight`` x
    smoothness_penalty (neighbouring segments' parameters) in every stage.

    ``checkpoint(stage_index, minutes, iteration, loss, best_loss, raw, md_raw, best_raw,
    best_md)``, if given, is called after every Adam step (every L-BFGS evaluation)
    with the current parameters and the stage's best so far.
    """
    raw = raw0.clone().requires_grad_(True)
    md_raw = md0.clone().requires_grad_(True)
    d_s = grids[0].d_s
    X = topo.main_x
    scale = (max(float(np.max(g.v[1:, X])) for g in grids), max(float(np.max(g.rho[1:, X])) for g in grids),
             max(float(np.max(g.q[1:, X])) for g in grids))
    history = []
    loss_val = float("nan")
    for stage_index, minutes in enumerate(stages):
        wins, W = windows_of(grids, minutes)
        wb = WindowBatch([w for _, _, w in wins], topo)
        if speed_noise_kmh > 0:
            wb.noise = speed_noise_draws(topo, wb, d_s, speed_noise_kmh, noise_seed + 1000 * stage_index)
        if optimizer == "adam":
            opt = torch.optim.Adam([raw, md_raw], lr=lr)
        else:
            opt = torch.optim.LBFGS([raw, md_raw], lr=1.0, max_iter=iters, history_size=20,
                                    line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)
        best = {"loss": float("inf"), "raw": raw.detach().clone(), "md": md_raw.detach().clone()}
        evals = [0]
        long_enough = minutes >= wave_min_window
        use_wave = wave_weight > 0 and long_enough
        use_speed = wave_speed_weight > 0 and long_enough
        emp_feat = wave_features(wb.obs_v[:, 1:], d_s) if use_wave else None
        gap = wave_pair_gap(grids[0].L_m)
        emp_speed = wave_speed_features(wb.obs_v[:, 1:], d_s, gap=gap) if use_speed else None
        use_dist = speed_dist_weight > 0 and long_enough
        emp_dist = speed_dist_features(wb.obs_v[:, 1:], d_s) if use_dist else None
        use_smooth = smooth_weight > 0

        # def total(rho, v):
        #     """(total loss, eq. 5 part, wave part)."""
        #     base = loss_fn(topo, wb, rho, v, scale)
        #     if emp_feat is None:
        #         return base, base, torch.zeros((), dtype=DT)
        #     wv = wave_loss(v[:, 1:, topo.main_idx], emp_feat, d_s)
        #     return base + wave_weight * wv, base, wv
        # def total(rho, v):
        #     """(total loss, eq. 5 part, wave part, wave-speed part)."""
        #     base = loss_fn(topo, wb, rho, v, scale)
        #     zero = torch.zeros((), dtype=DT)
        #     vm = v[:, 1:, topo.main_idx]
        #     wv = wave_loss(vm, emp_feat, d_s) if emp_feat is not None else zero
        #     ws = wave_speed_loss(vm, emp_speed, d_s) if emp_speed is not None else zero
        #     return base + wave_weight * wv + wave_speed_weight * ws, base, wv, ws
        def total(rho, v, p):
            """(total loss, eq. 5 part, wave part, wave-speed part, speed-distribution
            part, smoothness part) -- the parts unweighted."""
            base = loss_fn(topo, wb, rho, v, scale)
            zero = torch.zeros((), dtype=DT)
            vm = v[:, 1:, topo.main_idx]
            wv = wave_loss(vm, emp_feat, d_s) if emp_feat is not None else zero
            ws = wave_speed_loss(vm, emp_speed, d_s, gap) if emp_speed is not None else zero
            wd = speed_dist_loss(vm, emp_dist) if emp_dist is not None else zero
            sm = smoothness_penalty(pm, topo, p) if use_smooth else zero
            return (base + wave_weight * wv + wave_speed_weight * ws + speed_dist_weight * wd
                    + smooth_weight * sm, base, wv, ws, wd, sm)

        def closure():
            opt.zero_grad()
            p, md = pm.bounded(raw, md_raw)
            rho, v = simulate(topo, wb, p, md, d_s, pm.supply)
            loss = total(rho, v, p)[0]
            if torch.isfinite(loss):
                loss.backward()
                # A non-finite gradient would turn the parameters into NaN at the next step
                # (every later loss non-finite, the run silently stuck at its start).
                for t_ in (raw, md_raw):
                    if t_.grad is not None and not bool(torch.isfinite(t_.grad).all()):
                        print(f"{log_prefix}: non-finite gradient zeroed", flush=True)
                        t_.grad = torch.nan_to_num(t_.grad, nan=0.0, posinf=0.0, neginf=0.0)
                lv = float(loss.detach())
                if lv < best["loss"]:
                    best.update(loss=lv, raw=raw.detach().clone(), md=md_raw.detach().clone())
            else:
                loss = torch.tensor(1e30, dtype=DT, requires_grad=False)
                raw.grad = torch.zeros_like(raw)
                md_raw.grad = torch.zeros_like(md_raw)
            evals[0] += 1
            last_loss[0] = float(loss.detach())
            if checkpoint is not None and optimizer != "adam":
                checkpoint(stage_index, minutes, evals[0], last_loss[0], best["loss"], raw.detach(), md_raw.detach(),
                           best["raw"], best["md"])
            return loss

        last_loss = [float("nan")]

        t = time.time()
        with torch.no_grad():
            p, md = pm.bounded(raw, md_raw)
            start_parts = [float(x) for x in total(*simulate(topo, wb, p, md, d_s, pm.supply), p)]
            start = start_parts[0]
        try:
            if optimizer == "adam":
                for it in range(1, iters + 1):
                    closure()
                    torch.nn.utils.clip_grad_norm_([raw, md_raw], clip_grad)
                    opt.step()
                    if checkpoint is not None:
                        # The parameters after this step; its loss is the one just evaluated (before the step).
                        checkpoint(stage_index, minutes, it, last_loss[0], best["loss"], raw.detach(), md_raw.detach(),
                                   best["raw"], best["md"])
            else:
                opt.step(closure)
        except RuntimeError as exc:  # pragma: no cover - keep the best parameters
            print(f"{log_prefix} stage {minutes:g} min: optimiser stopped ({exc})", flush=True)
        with torch.no_grad():
            raw.copy_(best["raw"])
            md_raw.copy_(best["md"])
        loss_val = best["loss"]
        with torch.no_grad():
            p, md = pm.bounded(raw, md_raw)
            end_parts = [float(x) for x in total(*simulate(topo, wb, p, md, d_s, pm.supply), p)]
        history.append({"window_minutes": minutes, "windows": len(wins), "loss_start": start, "loss_end": loss_val,
                        "eq5_start": start_parts[1], "eq5_end": end_parts[1],
                        "wave_start": start_parts[2], "wave_end": end_parts[2], "wave_weight": wave_weight if use_wave else 0.0,
                        "wave_speed_start": start_parts[3], "wave_speed_end": end_parts[3],
                        "wave_speed_weight": wave_speed_weight if use_speed else 0.0,
                        "speed_dist_start": start_parts[4], "speed_dist_end": end_parts[4],
                        "speed_dist_weight": speed_dist_weight if use_dist else 0.0,
                        "smooth_start": start_parts[5], "smooth_end": end_parts[5],
                        "smooth_weight": smooth_weight,
                        "evaluations": evals[0], "seconds": round(time.time() - t, 1)})
        parts = [f"eq5 {start_parts[1]:.4g} -> {end_parts[1]:.4g}"]
        if use_wave:
            parts.append(f"wave {start_parts[2]:.4g} -> {end_parts[2]:.4g}")
        if use_speed:
            parts.append(f"wave speed {start_parts[3]:.4g} -> {end_parts[3]:.4g}")
        if use_dist:
            parts.append(f"speed dist {start_parts[4]:.4g} -> {end_parts[4]:.4g}")
        if use_smooth:
            parts.append(f"smooth {start_parts[5]:.4g} -> {end_parts[5]:.4g}")
        wave_txt = f" [{', '.join(parts)}]" if (use_wave or use_speed or use_dist or use_smooth) else ""
        print(f"{log_prefix} stage {minutes:g} min ({len(wins)} windows of {W} steps): loss {start:.4g} -> "
              f"{loss_val:.4g}{wave_txt} in {evals[0]} evaluations, {time.time() - t:.0f} s", flush=True)
    return raw.detach(), md_raw.detach(), loss_val, history


def growth_rate(g: "net.NetworkGrid", shared: dict, steps: int = 120) -> float:
    """Per-step amplification of a 1e-6 veh/km kick to every interior mainline
    density at the start, twin runs with simulation.py over `steps` steps."""
    w = net.grid_window(g, 0, min(steps, g.K))
    a, _ = net.forward_simulate(w, shared)
    w.rho = w.rho.copy()
    w.rho[0, 1:-1] += 1e-6
    b, _ = net.forward_simulate(w, shared)
    d = np.array([max(abs(b[c][t] - a[c][t]) for c in w.cells) for t in range(w.K + 1)])
    k = min(60, w.K)
    return float((d[k] / max(d[1], 1e-300)) ** (1.0 / max(k - 1, 1)))


def calibrate_road(days: List[str], road_id: str, args) -> Tuple[List[dict], dict]:
    grids = []
    for day in days:
        with open(os.path.join(net.CONFIG_DIR, f"{day}.json")) as h:
            config = json.load(h)
        grids.append(net.NetworkGrid(config, road_id, args.offset, args.hours))
        print(f"{day} {grids[-1].describe()}", flush=True)
    g0 = grids[0]
    topo = Topology(g0)
    pm = ParamMap(g0, topo)
    pm.supply = args.supply
    warm = net.pick_warm_start(args.warm_start_from, road_id)
    rng = np.random.default_rng(args.seed)
    best = None

    # Per-iteration checkpoints: parameters only (no states, no extra simulations),
    # in result-file form so sim_demo can load one with
    # metanet_params_full.table_from_results([...]).
    ck_root = os.path.join(args.output_dir, "checkpoints", f"road{road_id}")
    ck_grid = {"segments_s": [[float(a), float(b)] for a, b in zip(g0.seg_lo, g0.seg_hi)],
               "interior": list(g0.interior), "segment_length_m": g0.L_m, "time_step_s": g0.d_s}

    def make_checkpoint(start_index):
        if not args.checkpoint_every:
            return None

        best_written = {"key": None, "loss": float("inf")}

        def doc_for(raw_, md_raw_, info):
            with torch.no_grad():
                p_, md_ = pm.bounded(raw_, md_raw_)
            shared_ = pm.to_dicts(topo, p_, md_)
            return {"road_id": road_id, "days": days, "checkpoint": info,
                    "grid": ck_grid, "merge_delta": shared_["merge_delta"],
                    "params_paper_units": {str(x): shared_["params"][f"m{x}"] for x in g0.interior},
                    "ramp_params_paper_units": {r: shared_["params"][r] for r in g0.ramp_q}}

        def write(path, doc):
            # write-then-rename, so a demo never reads a half-written file
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w") as h:
                json.dump(doc, h, indent=1)
            os.replace(tmp, path)

        def ckpt(stage_index, minutes, iteration, loss, best_loss, raw_, md_raw_, best_raw=None, best_md=None):
            # best.json: the stage's best parameters so far (losses of different window
            # lengths are not comparable, so it restarts with each stage), rewritten only
            # when the best improves -- not thinned by --checkpoint-every.
            stage_key = (start_index, stage_index)
            if best_raw is not None and (best_written["key"] != stage_key or best_loss < best_written["loss"]):
                write(os.path.join(ck_root, "best.json"), doc_for(best_raw, best_md, {
                    "start": start_index + 1, "stage": stage_index + 1, "window_minutes": minutes,
                    "best_loss_in_stage": best_loss, "as_of_iteration": iteration,
                    "written": time.strftime("%Y-%m-%d %H:%M:%S")}))
                best_written.update(key=stage_key, loss=best_loss)
            if iteration % args.checkpoint_every:
                return
            folder = os.path.join(ck_root, (f"start{start_index + 1}_" if args.starts > 1 else "")
                                  + f"{stage_index + 1:02d}_{minutes:g}min", f"iter_{iteration:05d}")
            os.makedirs(folder, exist_ok=True)
            doc = doc_for(raw_, md_raw_, {
                "start": start_index + 1, "stage": stage_index + 1, "window_minutes": minutes,
                "iteration": iteration, "loss_at_iteration": loss, "best_loss_in_stage": best_loss,
                "written": time.strftime("%Y-%m-%d %H:%M:%S")})
            write(os.path.join(folder, f"checkpoint_road{road_id}.json"), doc)
            write(os.path.join(ck_root, "latest.json"), doc)

        return ckpt
    for k in range(args.starts):
        # Start 1: the warm-start result (or bound midpoints); further starts: random.
        raw0, md0 = (initial_values(pm, topo, warm, None, args.rho_max_init) if k == 0
                     else initial_values(pm, topo, None, rng))
        # Only for starts that were not fitted under the supply constraint: a supply
        # result's capacities are part of its fit (some deliberately below peak flow at
        # bottlenecks), and raising them undoes it (eq. 5 loss 0.226 -> 1.59).
        warm_has_supply = False
        if k == 0 and warm is not None:
            wr = json.load(open(warm))
            warm_has_supply = any(RHO_MAX in q for q in wr["params_paper_units"].values())
        if pm.supply and args.warm_capacity_margin and not warm_has_supply:
            raw0, md0, n_adj = capacity_warm_start(pm, topo, grids, raw0, md0, args.warm_capacity_margin)
            print(f"road {road_id} start {k + 1}: capacity warm start raised {n_adj} of {len(topo.cells)} cells to "
                  f">= {args.warm_capacity_margin:g} x their peak observed flow", flush=True)
        label = f"road {road_id} start {k + 1}/{args.starts}" + (" (warm)" if k == 0 and warm else "")
        raw, md_raw, loss, history = fit(topo, pm, grids, args.window_minutes, args.iters, raw0, md0, label,
                                         optimizer=args.optimizer, lr=args.lr, clip_grad=args.clip_grad,
                                         wave_weight=args.wave_weight, wave_min_window=args.wave_min_window,
                                         wave_speed_weight=args.wave_speed_weight,
                                         speed_dist_weight=args.speed_dist_weight, smooth_weight=args.smooth_weight,
                                         speed_noise_kmh=args.speed_noise, noise_seed=args.noise_seed,
                                         checkpoint=make_checkpoint(k))
        if best is None or loss < best["loss"]:
            best = {"loss": loss, "raw": raw, "md": md_raw, "history": history, "start": k}
    p, md = pm.bounded(best["raw"], best["md"])
    shared = pm.to_dicts(topo, p, md)
    pinned = {}
    for i, c in enumerate(topo.cells):
        hits = [k for j, k in enumerate(ALL_PARAMS if pm.supply else PARAMS)
                if min(float(p[i, j] - pm.lo[i, j]), float(pm.hi[i, j] - p[i, j])) <= 0.01 * float(pm.hi[i, j] - pm.lo[i, j])]
        if hits:
            pinned[c] = hits
    print(f"{'+'.join(days)} road {road_id}: best start {best['start'] + 1}, loss {best['loss']:.4g}, merge delta "
          f"{shared['merge_delta']:.3f}, {sum(map(len, pinned.values()))} of {6 * len(topo.cells)} parameters on a bound",
          flush=True)

    X = topo.main_x
    last_min = args.window_minutes[-1]
    wins, W = windows_of(grids, last_min)
    results = []
    for d, (day, g) in enumerate(zip(days, grids)):
        # windowed fit (last stage), simulated with simulation.py
        w_rho = np.full((g.K + 1, len(X)), np.nan)
        w_v = np.full((g.K + 1, len(X)), np.nan)
        for dd, s, w in wins:
            if dd != d:
                continue
            fr, fv = net.forward_simulate(w, shared)
            w_rho[s + 1:s + W + 1] = np.stack([fr[f"m{x}"][1:] for x in X], axis=1)
            w_v[s + 1:s + W + 1] = np.stack([fv[f"m{x}"][1:] for x in X], axis=1)
        sl = slice(1, g.K + 1)
        windowed = {"rho": net.mape(w_rho[sl], g.rho[sl][:, X]), "q": net.mape((w_rho * w_v)[sl], g.q[sl][:, X]),
                    "v": net.mape(w_v[sl], g.v[sl][:, X])}
        windowed["mean"] = float(np.mean(list(windowed.values())))
        f_rho, f_v = net.forward_simulate(g, shared)
        frho = np.stack([f_rho[f"m{x}"] for x in X], axis=1)
        fv = np.stack([f_v[f"m{x}"] for x in X], axis=1)
        free = {"rho": net.mape(frho[sl], g.rho[sl][:, X]), "q": net.mape((frho * fv)[sl], g.q[sl][:, X]),
                "v": net.mape(fv[sl], g.v[sl][:, X])}
        free["mean"] = float(np.mean(list(free.values())))
        growth = growth_rate(g, shared)
        # Absolute errors per hour of the free-running run: MAPE explodes on near-empty
        # cells (an early-morning start has observed densities ~0), absolute errors don't.
        per_hour = int(round(3600.0 / g.d_s))
        hourly = []
        for h0 in range(1, g.K + 1, per_hour):
            hs = slice(h0, min(h0 + per_hour, g.K + 1))
            hourly.append({"rho_mae_veh_per_km": float(np.mean(np.abs(frho[hs] - g.rho[hs][:, X]))),
                           "v_mae_kmh": float(np.mean(np.abs(fv[hs] - g.v[hs][:, X]))),
                           "max_sim_rho_veh_per_km": float(np.max(frho[hs]))})
        print(f"{day} road {road_id}: windowed ({last_min:g} min) MAPE rho {windowed['rho']:.2f}% q {windowed['q']:.2f}% "
              f"v {windowed['v']:.2f}%; free-running {g.K}-step MAPE rho {free['rho']:.2f}% q {free['q']:.2f}% "
              f"v {free['v']:.2f}%; perturbation growth x{growth:.3f}/step", flush=True)
        waves = {"data": wave_stats_np(g.v[:, X], g.d_s), "simulation": wave_stats_np(fv, g.d_s)}
        waves["data"]["wave_speed_kmh"] = wave_speed_np(g.v[:, X], g.d_s, g.L_m)
        waves["simulation"]["wave_speed_kmh"] = wave_speed_np(fv, g.d_s, g.L_m)
        print(f"{day} road {road_id}: stop-and-go amplitude data {waves['data']['amplitude_kmh']:.1f} / sim "
              f"{waves['simulation']['amplitude_kmh']:.1f} km/h, period data {waves['data']['period_min']:.1f} / sim "
              f"{waves['simulation']['period_min']:.1f} min, wave speed data {waves['data']['wave_speed_kmh']:.1f} / sim "
              f"{waves['simulation']['wave_speed_kmh']:.1f} km/h (free-running)", flush=True)
        print(f"{day} road {road_id}: free-running per hour |d rho| (veh/km) "
              + " ".join(f"{h['rho_mae_veh_per_km']:.1f}" for h in hourly)
              + " | |d v| (km/h) " + " ".join(f"{h['v_mae_kmh']:.1f}" for h in hourly)
              + " | max simulated rho " + " ".join(f"{h['max_sim_rho_veh_per_km']:.0f}" for h in hourly), flush=True)
        states = {"win_rho": w_rho, "win_v": w_v, "fwd_rho": frho, "fwd_v": fv, "obs_rho": g.rho, "obs_v": g.v,
                  "obs_q": g.q, "lam_main": g.lam_main}
        results.append({
            "day": day, "road_id": road_id, "joint_days": days if len(days) > 1 else None,
            "model": "network METANET, fitted by forward simulation (windowed single shooting)",
            "window": {"t0": g.t0, "offset_s": args.offset, "hours": args.hours, "steps": g.K},
            "grid": {"segment_length_m": g.L_m, "time_step_s": g.d_s, "segments": g.n, "interior": X,
                     "lambda": g.lam_main.tolist(),
                     "segments_s": [[float(a), float(b)] for a, b in zip(g.seg_lo, g.seg_hi)],
                     "onramps": g.onramps, "offramps": g.offramps, "exit_share": g.exit_share,
                     "ramp_length_m": g.ramp_L_m, "ramp_lambda": g.ramp_lam,
                     "ramps_covered_by_boundary": g.dropped},
            "bounds": {"mainline": net.BOUNDS, "ramps": net.RAMP_BOUNDS, "merge_delta": net.MERGE_DELTA_BOUNDS},
            "weights": net.WEIGHTS,
            "optimiser": {"method": ("Adam (lr %g, grad-norm clip %g)" % (args.lr, args.clip_grad)
                                     if args.optimizer == "adam" else "L-BFGS (strong Wolfe)") + ", PyTorch float64",
                          "stages": best["history"],
                          "iters_per_stage": args.iters, "starts": args.starts, "best_start": best["start"],
                          "warm_start": os.path.basename(warm) if warm else None},
            "loss": best["loss"],
            "mape_percent_windowed": windowed,
            "mape_percent_free_running": free,
            "free_running_per_hour": hourly,
            "wave_structure_free_running": waves,
            "perturbation_growth_per_step": growth,
            "merge_delta": shared["merge_delta"],
            "params_paper_units": {str(x): shared["params"][f"m{x}"] for x in X},
            "ramp_params_paper_units": {r: shared["params"][r] for r in g.ramp_q},
            "params_at_bound": pinned,
            "_states": states,
        })
    info = {"grid": g0, "shared": shared, "pinned": pinned,
            "solver": {"method": "forward L-BFGS", "loss": best["loss"], "stages": best["history"]}}
    return results, info


def check(args) -> None:
    """The PyTorch simulator against simulation.py on every window of a road/day."""
    for road_id in args.roads:
        with open(os.path.join(net.CONFIG_DIR, f"{args.days[0]}.json")) as h:
            config = json.load(h)
        g = net.NetworkGrid(config, road_id, args.offset, args.hours)
        topo = Topology(g)
        pm = ParamMap(g, topo)
        pm.supply = args.supply
        warm = net.pick_warm_start(args.warm_start_from, road_id)
        raw, md_raw = initial_values(pm, topo, warm, None, args.rho_max_init)
        p, md = pm.bounded(raw, md_raw)
        shared = pm.to_dicts(topo, p, md)
        wins, W = windows_of([g], args.window_minutes[0])
        wb = WindowBatch([w for _, _, w in wins], topo)
        t = time.time()
        with torch.no_grad():
            rho, v = simulate(topo, wb, p, md, g.d_s, pm.supply)
        t_torch = time.time() - t
        worst_r = worst_v = 0.0
        for b, (_, _, w) in enumerate(wins):
            fr, fv = net.forward_simulate(w, shared)
            for i, c in enumerate(topo.cells):
                worst_r = max(worst_r, float(np.max(np.abs(rho[b, :, i].numpy() - fr[c]))))
                worst_v = max(worst_v, float(np.max(np.abs(v[b, :, i].numpy() - fv[c]))))
        print(f"road {road_id} ({'warm-start' if warm else 'midpoint'} parameters), {len(wins)} windows of {W} steps: "
              f"max |PyTorch - simulation.py| rho {worst_r:.3e} veh/km, v {worst_v:.3e} km/h; "
              f"batched simulation {t_torch * 1000:.0f} ms", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", default=["2022-11-29", "2022-11-30"])
    p.add_argument("--roads", nargs="+", default=list(net.MAINLINE_ROADS), choices=list(net.MAINLINE_ROADS))
    p.add_argument("--offset", type=float, default=7200.0, help="seconds after the config's time_origin (06:00 local)")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--window-minutes", type=float, nargs="+", default=[5.0, 10.0, 30.0],
                   help="window length of each stage, in order; each stage continues from the last")
    p.add_argument("--iters", type=int, default=300, help="iterations per stage (L-BFGS iterations or Adam steps)")
    p.add_argument("--supply", action="store_true",
                   help="supply constraint: calibrate a jam density rho_max per cell and limit each cell's inflow "
                        "to lambda*Q_cap*clip((rho_max - rho/lambda)/(rho_max - rho_crit), 0, 1) "
                        "(METANETParams.rho_max); off = plain METANET")
    p.add_argument("--rho-max-init", type=float, default=120.0,
                   help="--supply: starting jam density (veh/km/lane) where the warm-start result has none")
    p.add_argument("--wave-weight", type=float, default=0.0,
                   help="weight of the phase-insensitive wave-structure term (stop-and-go amplitude and 1-20 min "
                        "spectrum per segment vs the data, congestion-weighted); 0 = eq. (5) only")
    p.add_argument("--checkpoint-every", type=int, default=100,
                   help="write a parameter checkpoint every N iterations (Adam steps / L-BFGS evaluations) to "
                        "<output-dir>/checkpoints/road<id>/<stage>_<min>min/iter_<N>/checkpoint_road<id>.json, plus "
                        "checkpoints/road<id>/latest.json; JSON only, no states; 0 disables")
    p.add_argument("--wave-speed-weight", type=float, default=0.0,
                   help="weight of the wave-speed term: lagged correlation of detrended speeds between segments "
                        "600 m apart vs the data's (how fast and how coherently waves travel upstream); 0 = off")
    p.add_argument("--speed-dist-weight", type=float, default=0.0,
                   help="weight of the congested speed-distribution term (sorted sim vs data speeds over the data's "
                        "congested steps, per window and segment: missing dips / missing recoveries); 0 = off")
    p.add_argument("--smooth-weight", type=float, default=0.0,
                   help="weight of the smoothness penalty on neighbouring mainline segments' parameters (fractions "
                        "of their bounds, Charbonnier / TV-like); applies in every stage; 0 = off")
    p.add_argument("--speed-noise", type=float, default=0.0,
                   help="process noise on the mainline speed equation, as simulation.METANETModel's speed_noise_kmh "
                        "(km/h std accumulated over one minute by a 100 m cell); drawn once per stage "
                        "(common random numbers); 0 = deterministic")
    p.add_argument("--noise-seed", type=int, default=0, help="seed of the --speed-noise draws")
    p.add_argument("--wave-min-window", type=float, default=30.0,
                   help="apply the wave term only in stages with windows at least this many minutes")
    p.add_argument("--warm-capacity-margin", type=float, default=1.1,
                   help="--supply: before fitting, raise each cell's equilibrium capacity (rho_crit, then v_free, "
                        "then alpha) to at least this x its peak observed flow; 0 disables")
    p.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs",
                   help="lbfgs (line search; stops when it fails) or adam (small clipped steps, keeps going)")
    p.add_argument("--lr", type=float, default=0.01, help="Adam learning rate (on the unconstrained parameters)")
    p.add_argument("--clip-grad", type=float, default=1.0, help="Adam: clip the gradient norm to this")
    p.add_argument("--starts", type=int, default=1, help="1 = warm start (or midpoints); more adds random starts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warm-start-from", nargs="+", default=None, help="result JSONs, one per road")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--check", action="store_true", help="compare the PyTorch simulator with simulation.py and exit")
    p.add_argument("--output-dir", default=os.path.join(HERE, "run_data", "calibration_metanet_network_full_forward"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    if args.check:
        check(args)
        return
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(net.CONFIG_DIR, f"{args.days[0]}.json")) as h:
        # gs = json.load(h).get("metanet_segments") or {"segment_length": 200.0, "time_step": 5.0}
        gs = json.load(h).get("metanet_segments") or {"segment_length": msf.DEFAULT_SEGMENT_LENGTH,
                                                      "time_step": msf.DEFAULT_TIME_STEP}
    tag = (f"L{int(round(float(gs['segment_length'])))}_dt{float(gs['time_step']):g}_forward_"
           + "-".join(f"{m:g}" for m in args.window_minutes) + "min" + ("_supply" if args.supply else "")
           + (f"_wave{args.wave_weight:g}" if args.wave_weight > 0 else "")
           + (f"_speed{args.wave_speed_weight:g}" if args.wave_speed_weight > 0 else "")
           + (f"_dist{args.speed_dist_weight:g}" if args.speed_dist_weight > 0 else "")
           + (f"_smooth{args.smooth_weight:g}" if args.smooth_weight > 0 else "")
           + (f"_noise{args.speed_noise:g}" if args.speed_noise > 0 else ""))
    candidate_roads = {}
    for road_id in args.roads:
        results, info = calibrate_road(list(args.days), road_id, args)
        for result in results:
            out = os.path.join(args.output_dir, f"joint_{'+'.join(args.days)}_{result['day']}_road{road_id}_{tag}.json")
            states = result.pop("_states")
            with open(out, "w") as h:
                json.dump(result, h, indent=2)
            np.savez_compressed(out[:-len(".json")] + "_states.npz", **states)
            print(f"wrote {out}", flush=True)
        candidate_roads[road_id] = net.candidate_entry(info)
    candidate = {
        "source": {"script": os.path.basename(__file__), "model": "network METANET (forward fit)", "days": args.days,
                   "window": {"offset_s": args.offset, "hours": args.hours},
                   "grid": {"segment_length_m": float(gs["segment_length"]), "time_step_s": float(gs["time_step"])},
                   "configuration": tag, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        "units": "tau_s s, eta_km2_per_h km^2/h, kappa_veh_per_km_lane and rho_crit_veh_per_km_lane veh/km/lane, "
                 "v_free_kmh km/h, alpha and merge_delta dimensionless",
        "roads": candidate_roads,
    }
    out = os.path.join(args.output_dir, f"metanet_params_candidate_{'+'.join(args.days)}_{tag}.json")
    with open(out, "w") as h:
        json.dump(candidate, h, indent=2)
    print(f"wrote candidate {out}", flush=True)


if __name__ == "__main__":
    main()
