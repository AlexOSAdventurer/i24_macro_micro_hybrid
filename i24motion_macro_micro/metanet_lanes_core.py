"""Shared pieces of the per-lane METANET calibration (sim_calibration_metanet_lanes_full_forward.py).

Refactor phase 1 (2026-12-28): what the per-lane calibrator, its JAX backend and its evaluation
script borrowed from the older METANET calibrators, moved here verbatim so those can be archived:

* from sim_calibration_metanet_full.py (station-cell calibration): CONFIG_DIR, BOUNDS, WEIGHTS;
* from sim_calibration_metanet_network_full.py (segment network): RAMP_BOUNDS, MERGE_DELTA_BOUNDS,
  FLOW_EPS, DENSITY_EPS, pick_warm_start;
* from sim_calibration_metanet_network_full_forward.py: the report-only wave diagnostics
  (wave_stats_np, wave_speed_np and what they need);
* from sim_calibration_metanet_lanes_full_forward.py: day_config_path.

BOUNDS / RAMP_BOUNDS here are the six-parameter base sets; the per-lane calibrator extends both
with rho_max.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DT = torch.float64

# --------------------------------------------------------------------------- #
# From sim_calibration_metanet_full.py
# --------------------------------------------------------------------------- #
CONFIG_DIR = os.path.join(HERE, "config_full")

# Default bounds: Table I widened. Under Table I most segments ended with 3-5
# parameters on a bound (2026-11-24 run): v* at its 110 km/h floor although this
# corridor's free flow is ~100 km/h, rho* at 15 or 100, tau at 15 or 60, eta and
# kappa at either end. tau's floor is also raised to the step by the stability
# condition delta/tau <= 1 (see build_nlp), whatever is written here.
BOUNDS = {
    "tau_s": (5.0, 60.0),
    "eta_km2_per_h": (5.0, 90.0),
    "kappa_veh_per_km_lane": (1.0, 100.0),
    "v_free_kmh": (80.0, 130.0),
    "rho_crit_veh_per_km_lane": (15.0, 40.0),
    "alpha": (1.0, 3.0),
}
WEIGHTS = {"v":20.0, "rho": 1.0, "q": 1.0}

# --------------------------------------------------------------------------- #
# From sim_calibration_metanet_network_full.py
# --------------------------------------------------------------------------- #
RAMP_BOUNDS = dict(BOUNDS)
# Widened from (0, 1): on a 5-minute WB window delta went straight to 1.
MERGE_DELTA_BOUNDS = (0.000001, 4.0)
# Same regularisers as simulation.METANETModel, in this script's units.
FLOW_EPS = 1e-3          # veh/h
DENSITY_EPS = 1e-6       # veh/km/lane


def pick_warm_start(paths: Optional[List[str]], road_id: str) -> Optional[str]:
    """The result among `paths` for `road_id` (None if none is for this road)."""
    for p in paths or []:
        with open(p) as h:
            if json.load(h).get("road_id") == road_id:
                return p
    return None


# --------------------------------------------------------------------------- #
# From sim_calibration_metanet_lanes_full_forward.py
# --------------------------------------------------------------------------- #
def day_config_path(day: str) -> str:
    """The config of a --days entry: config_full/<day>.json (the 2022 days), else
    config_full/<year>/<day>.json (the live-database days, e.g. config_full/2026/2026-12-02.json)."""
    flat = os.path.join(CONFIG_DIR, f"{day}.json")
    if os.path.exists(flat):
        return flat
    by_year = os.path.join(CONFIG_DIR, day[:4], f"{day}.json")
    if os.path.exists(by_year):
        return by_year
    raise SystemExit(f"day {day}: neither {flat} nor {by_year} exists")


# --------------------------------------------------------------------------- #
# The per-day calibration results (simulation_dataset_full.py stage 11, metanet_calibration.sh)
# --------------------------------------------------------------------------- #
METANET_LANES_RESULT = "metanet_lanes_road{road}.json"   # as simulation_dataset_full.METANET_LANES_RESULT


def day_metanet_result(day: str, road="2", fallback: Optional[str] = None) -> str:
    """The day's own per-lane METANET result for ``road``, as stage 11 stores it:
    <dataset of the day's density-corrected config>/metanet_lanes_road<R>.json. ``day`` with or
    without the _dc suffix (stage 11 only calibrates _dc days). The file is in the result format
    every reader takes (best.json's): metanet_lanes_full.per_lane_params_from_result, the SUMO
    couplers' result files, the evaluator's --results.

    If the day has no result yet: ``fallback`` (a result path, said so on stdout) when given, else
    SystemExit naming the command that makes it."""
    dc = day if day.endswith("_dc") else f"{day}_dc"
    try:
        cfg_path = day_config_path(dc)
    except SystemExit:
        cfg_path = None
    path = None
    if cfg_path is not None:
        with open(cfg_path) as f:
            dataset = json.load(f)["storage_locations"]["simulation_dataset"]
        path = os.path.join(HERE, dataset, METANET_LANES_RESULT.format(road=road))
        if os.path.exists(path):
            return path
    where = path or f"(no {dc} config: run the macro_corrected stage of {day[:10]} first)"
    if fallback is not None:
        print(f"day_metanet_result: no stage-11 result for {dc} road {road} {where}; using {fallback}", flush=True)
        return fallback
    raise SystemExit(f"day_metanet_result: no stage-11 result for {dc} road {road}: {where}. "
                     f"Make it with ./metanet_calibration.sh {dc}" + (f" (ROADS={road})" if str(road) != "2" else ""))


# --------------------------------------------------------------------------- #
# From sim_calibration_metanet_network_full_forward.py: wave diagnostics (report only)
# --------------------------------------------------------------------------- #
WAVE_TREND_S = 600.0       # detrending window: speed minus its 10-minute moving average
WAVE_PERIODS_S = (60.0, 1200.0)  # spectral bands between 1 and 20 minutes
CONGESTED_KMH = 60.0       # a segment-time counts as congested when its trend speed is below this


def _detrend(x: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """x [B, T, X] -> (x - moving average over k steps, moving average); edges replicated."""
    xt = x.permute(0, 2, 1)
    pad_l, pad_r = k // 2, k - 1 - k // 2
    trend = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(xt, (pad_l, pad_r), mode="replicate"),
                                           kernel_size=k, stride=1).permute(0, 2, 1)
    return x - trend, trend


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
    # +1 (km/h)^4 inside the root: silent pairs -> ~0 (not 0/0), and a finite gradient at 0.
    up = d[:, :, :-gap] * m[:, :, :-gap]
    dn = d[:, :, gap:] * m[:, :, gap:]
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
