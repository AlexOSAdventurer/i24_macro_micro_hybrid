"""SUMO-in-the-loop calibration of IDM + Gaussian acceleration noise + LC2013 for the micro bubble.

One SAMPLE is (day, 10-minute period): the coupled setup of
sim_demo.run_demo_sumo_metanet_lanes_full on westbound road 2 -- per-lane METANET
on network.json's lane cells, an I24MicroSimBridgeFull bubble with an
I24SumoCouplerFull engine, METANET face fluxes, spawning, flux memories, pinned
front leaders -- except that

* every macro cell OUTSIDE the bubble is held at macro.parquet's density and speed
  each step (``pin_macro_to_data``), so the bubble sees the data, not METANET; the
  only METANET quantity left in the face flux is the bubble's receiving capacity,
  from the per-lane parameters given (the 9-day calibration);
* the hero is a recorded vehicle driven along its recorded trajectory
  (``ReplayHeroPolicy``), so the bubble moves through the data as the real one did;
  when it reaches the end of the stretch the bubble restarts on a new recorded
  vehicle, until the period is covered;
* the SUMO vehicles get the candidate parameters: IDM and LC2013 from a per-run
  vehicle-type file (``write_vtype_file``), the acceleration noise sigma through the
  engine's existing ``apply_idm_noise`` (``idm_sigma``), the desired speed through
  the mainline lanes' speed limit, the spawn spacing through the coupler's
  ``min_spawn_distance`` -- all in subclasses here (``CalibEngine`` /
  ``CalibCoupler``), so the shared engine and coupler are untouched.

``run_sample`` returns the score parts (see ``SampleScorer``):
* ``ds``  density & speed of the vehicles under the bubble, per lane per base cell
          and step, against macro.parquet (eq. 5 form: speed weight 20, density 1,
          flow 1, fixed scales);
* ``tp``  throughput at the faces: vehicles owed but not yet put into / taken out of
          SUMO (positive flux memories beyond the one step in flight);
* ``lc``  lane changes per vehicle-hour and each lane's share of vehicle-time in the
          bubble, against the trajectories in the same moving window;
* ``sv``  the spread (std) of vehicle speeds in the bubble, against the data's.

Used by sim_calibration_sumo_idm_lc.py (the Optuna driver).
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time as _time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (low, high, default, log scale)
PARAM_SPACE: Dict[str, Tuple[float, float, float, bool]] = {
    "v0_kmh": (90.0, 150.0, 119.0, False),     # desired speed (mainline lane limit; speedFactor spread on top)
    "T_s": (0.6, 3.0, 1.5, False),             # IDM time headway (SUMO tau)
    "s0_m": (1.0, 15.0, 4.0, False),           # IDM minimum gap (SUMO minGap)
    "accel": (0.3, 3.0, 1.0, False),           # IDM maximum acceleration a
    # "decel": (0.5, 4.0, 1.5, False),         # IDM comfortable deceleration b
    "decel": (0.5, 6.0, 1.5, False),           # IDM comfortable deceleration b (4.0 bound was hit by the best trials)
    "delta": (2.0, 8.0, 4.0, False),           # IDM acceleration exponent
    "sigma": (0.0, 1.0, 0.2, False),           # Gaussian acceleration noise (m/s^2), apply_idm_noise
    "lcSpeedGain": (0.1, 10.0, 1.0, True),
    "lcKeepRight": (0.01, 10.0, 1.0, True),
    "lcStrategic": (0.1, 10.0, 1.0, True),
    "lcCooperative": (0.0, 1.0, 1.0, False),
    "lcAssertive": (0.5, 5.0, 1.0, True),
}


def default_params() -> Dict[str, float]:
    return {k: v[2] for k, v in PARAM_SPACE.items()}


# Driver heterogeneity WITHIN a class (per-class mode only; the homogeneous study keeps
# PARAM_SPACE). One T and one speedFactor spread per class left the data's spreads
# unreachable (midsize: speed sd 36.5 vs 42.8 km/h, gap IQR ~0.35 vs ~1.2 s) and drove T
# to its 0.6 s bound with a large s0 to compensate.
SPREAD_SPACE: Dict[str, Tuple[float, float, float, bool]] = {
    "speedDev": (0.0, 0.4, 0.1, False),   # sd of the per-vehicle speedFactor draw (desired speed v0 x factor)
    # "T_cv": (0.0, 0.6, 0.15, False),    # per-vehicle T = T_s x lognormal(mean 1, ~cv), drawn at insertion
    "T_cv": (0.0, 1.0, 0.15, False),      # same; 0.6 was hit or approached by every class in rs24_cw05 (2026-12-12)
}


def class_param_space() -> Dict[str, Tuple[float, float, float, bool]]:
    return {**PARAM_SPACE, **SPREAD_SPACE}


def default_class_params() -> Dict[str, float]:
    return {k: v[2] for k, v in class_param_space().items()}


def write_vtype_file(params: Dict[str, float], path: str) -> str:
    """Additional file with the single vType "car" the engine inserts every vehicle as:
    IDM + LC2013 with the candidate values. sigma="0": the noise is added over TraCI
    (apply_idm_noise), SUMO's own IDM sigma is a no-op anyway."""
    v0 = params["v0_kmh"] / 3.6
    attrs = {
        "vClass": "passenger", "carFollowModel": "IDM", "laneChangeModel": "LC2013",
        "accel": params["accel"], "decel": params["decel"], "emergencyDecel": 9.0, "sigma": 0.0,
        "tau": params["T_s"], "minGap": params["s0_m"], "delta": params["delta"], "length": 4.5,
        "maxSpeed": 1.3 * v0, "speedFactor": "normc(1.0,0.1,0.8,1.2)",
        "lcSpeedGain": params["lcSpeedGain"], "lcKeepRight": params["lcKeepRight"],
        "lcStrategic": params["lcStrategic"], "lcCooperative": params["lcCooperative"],
        "lcAssertive": params["lcAssertive"],
    }
    body = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    with open(path, "w") as h:
        h.write(f'<?xml version="1.0" encoding="UTF-8"?>\n<additional>\n    <vType id="car" {body}/>\n</additional>\n')
    return path


def class_index(x) -> int:
    """I-24 MOTION class of a vehicle record as an int: ints and digit strings ("3") as
    they are, anything else (spawned/ramp vehicles without classes) -1."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, str) and x.lstrip("-").isdigit():
        return int(x)
    return -1


def _vtype_attrs(params: Dict[str, float], vclass: str = "passenger", length: float = 4.5) -> Dict[str, object]:
    """IDM + LC2013 attributes of one vType from a parameter set (PARAM_SPACE names).
    The desired speed is per type: desiredMaxSpeed v0 (times the speedFactor draw), so
    types differ in free speed under one lane limit (set to the largest v0)."""
    v0 = params["v0_kmh"] / 3.6
    # speedFactor spread per class (speedDev; 0.1 = the homogeneous study's), clipped at +-2.5 sd
    dev = float(params.get("speedDev", 0.1))
    speed_factor = f"normc(1.0,{dev},{max(0.3, 1.0 - 2.5 * dev)},{1.0 + 2.5 * dev})" if dev > 0 else "1.0"
    return {
        "vClass": vclass, "carFollowModel": "IDM", "laneChangeModel": "LC2013",
        "accel": params["accel"], "decel": params["decel"], "emergencyDecel": 9.0, "sigma": 0.0,
        "tau": params["T_s"], "minGap": params["s0_m"], "delta": params["delta"], "length": length,
        # "desiredMaxSpeed": v0, "maxSpeed": 1.3 * v0, "speedFactor": "normc(1.0,0.1,0.8,1.2)",
        # "desiredMaxSpeed": v0, "maxSpeed": (1.0 + 2.5 * dev) * v0 + 1.0, "speedFactor": speed_factor,
        # maxSpeed is the physical cap, not the desire (desiredMaxSpeed x speedFactor, clipped at
        # 1 + 2.5 dev): at least 50 m/s, or a small speedDev makes SUMO refuse recorded vehicles
        # (and the hero, failing the sample) inserted at their recorded speed
        "desiredMaxSpeed": v0, "maxSpeed": max((1.0 + 2.5 * dev) * v0 + 1.0, 50.0), "speedFactor": speed_factor,
        **({"speedDev": 0} if dev <= 0 else {}),
        "lcSpeedGain": params["lcSpeedGain"], "lcKeepRight": params["lcKeepRight"],
        "lcStrategic": params["lcStrategic"], "lcCooperative": params["lcCooperative"],
        "lcAssertive": params["lcAssertive"],
    }


def write_class_vtype_file(class_params: Dict[int, Dict[str, float]], path: str, base_class: int = 1) -> str:
    """Additional file with one vType per I-24 MOTION class, "cls0".."cls5", each with its
    own IDM/LC2013 values (class_params[k], PARAM_SPACE names), plus the run's type "car"
    (the hero's, and anything inserted without a class) with class ``base_class``'s.
    vClass is "passenger" for all: no lane is closed to any class (the left-lane truck
    restriction is left to lcKeepRight)."""
    lines = []
    for tid, p in [("car", class_params[base_class])] + [(f"cls{k}", class_params[k]) for k in sorted(class_params)]:
        body = " ".join(f'{k}="{v}"' for k, v in _vtype_attrs(p).items())
        lines.append(f'    <vType id="{tid}" {body}/>')
    with open(path, "w") as h:
        h.write('<?xml version="1.0" encoding="UTF-8"?>\n<additional>\n' + "\n".join(lines) + "\n</additional>\n")
    return path


def flatten_class_params(class_params: Dict[int, Dict[str, float]], base_class: int = 1) -> Dict[str, float]:
    """The single parameter set the engine/coupler still need with per-class types: the
    lane limit is the largest class v0 (each type's desiredMaxSpeed does the rest), the
    spawn gap the smallest class s0 (a spawn slot fits every class), everything else
    base_class's (only the hero uses it)."""
    flat = dict(class_params[base_class])
    flat["v0_kmh"] = max(p["v0_kmh"] for p in class_params.values())
    flat["s0_m"] = min(p["s0_m"] for p in class_params.values())
    return flat


# --------------------------------------------------------------------------- #
# Engine / coupler subclasses carrying the candidate parameters
# --------------------------------------------------------------------------- #
def _calib_classes():
    """Built lazily: importing the coupler pulls in traci/sumolib."""
    from i24_sumo_coupler_full import I24MotionSumoSimulationCoupledFull, I24SumoCouplerFull
    from i24_motion_sumo_coupled import HeroPolicy

    class CalibEngine(I24MotionSumoSimulationCoupledFull):
        """Vehicles keep the vType's IDM/LC2013 values (no per-vehicle FD overrides);
        mainline lanes are limited to the desired speed v0."""
        calib_params: Optional[Dict[str, float]] = None

        # per I-24 class (T_s, T_cv): each vehicle's own T drawn at insertion; None = the vType's T
        class_tau: Optional[Dict[int, Tuple[float, float]]] = None

        def _configure_vehicle(self, veh_id, lane, front_pos, length, width, speed, move=True, set_speed=True):
            try:
                self.conn.vehicle.setLength(veh_id, length)
                self.conn.vehicle.setWidth(veh_id, width)
                if move:
                    self.conn.vehicle.moveTo(veh_id, lane, front_pos)
                if set_speed:
                    self.conn.vehicle.setSpeed(veh_id, speed)
                if self.class_tau is not None:
                    self._draw_tau(veh_id)
            except Exception as exc:
                print(f"WARNING: configuring {veh_id} failed: {exc}")

        def _draw_tau(self, veh_id) -> None:
            """Per-vehicle T = T_s x exp(N(-cv^2/2, cv)) (mean T_s), clipped to the T bounds.
            The draw is keyed by (run seed, vehicle id), so a repeat call gives the same T."""
            import zlib
            tid = self.conn.vehicle.getTypeID(veh_id).split("@")[0]
            if not tid.startswith("cls"):
                return
            T, cv = self.class_tau.get(int(tid[3:]), (None, 0.0))
            if T is None or cv <= 0:
                return
            rng = np.random.default_rng((int(self.seed or 0), zlib.crc32(str(veh_id).encode())))
            lo, hi = PARAM_SPACE["T_s"][0] / 2.0, PARAM_SPACE["T_s"][1]
            self.conn.vehicle.setTau(veh_id, float(np.clip(T * math.exp(rng.normal(-0.5 * cv * cv, cv)), lo, hi)))

        def connect_to_host(self):
            super().connect_to_host()
            v0 = float(self.calib_params["v0_kmh"]) / 3.6
            for rid, edges in self.road_edges.items():
                if self.mapping.get(rid, {}).get("kind") != "mainline":
                    continue
                for edge, _s0, _s1, n in edges:
                    for index in range(n):
                        self.conn.lane.setMaxSpeed(f"{edge}_{index}", v0)
            self._lane_max_speed.clear()

        # per I-24 class acceleration-noise sigma (m/s^2); None = idm_sigma for everyone
        class_sigma: Optional[Dict[int, float]] = None

        def apply_idm_noise(self):
            """As the engine's apply_idm_noise (same skips, same per-vehicle generators),
            with each vehicle's sigma taken from its class (class_sigma)."""
            if self.class_sigma is None:
                return super().apply_idm_noise()
            dt = self.step_length
            for cosim_id, record in self.visible_states.items():
                if (cosim_id in self.lead_controlled) or (record["hold_substeps"] > 0):
                    continue
                sigma = self.class_sigma.get(class_index(record["cosim_data"].get("class")), self.idm_sigma)
                if not sigma:
                    continue
                veh_id = record["sumo_id"]
                sample = self._vehicle_sample(veh_id)
                if sample is None:
                    continue
                rng = self._noise_rngs.get(cosim_id)
                if rng is None:
                    rng = np.random.default_rng((self._noise_seed, int(cosim_id)) if (self._noise_seed is not None)
                                                else (int(cosim_id),))
                    self._noise_rngs[cosim_id] = rng
                speed = float(sample[self._tc.VAR_SPEED])
                try:
                    self.conn.vehicle.setPreviousSpeed(veh_id, max(0.0, speed + float(rng.normal(0.0, sigma)) * dt))
                except Exception:
                    pass

    class CalibCoupler(I24SumoCouplerFull):
        """I24SumoCouplerFull with CalibEngine, the candidate's noise and spawn spacing,
        and the recorded hero's data id kept (for ReplayHeroPolicy)."""

        # The hero is searched within this distance of desired_s (base class: 50 m). On
        # light days (Thanksgiving week) nobody is within 50 m of the start at times.
        desired_s_max_difference = 300.0

        # def __init__(self, *args, calib_params: Dict[str, float], **kwargs):
        # def __init__(self, *args, calib_params: Dict[str, float], class_params=None, **kwargs):
        # def __init__(self, *args, calib_params: Dict[str, float], class_params=None, seed_spacing: str = "fd",
        #              **kwargs):
        def __init__(self, *args, calib_params: Dict[str, float], class_params=None, seed_spacing: str = "fd",
                     coupling: str = "legacy", **kwargs):
            """``class_params``: per I-24 class parameter sets (vTypes cls0..cls5 come from
            the additional file); calib_params is then flatten_class_params(class_params).
            ``seed_spacing``: the gap the initial seed's overlap check requires behind each
            vehicle -- "fd" (as before: the base class's canonical triangular FD jam gap,
            1/rho_j - mean length = 19.71 m, since the base __init__ seeds before the s0
            below is set) or "s0" (the candidate's spawn gap, as mid-run spawning).
            ``coupling``: "legacy" (as before: no coupling mode, the FD-derived values with
            the calibration's own overrides) or "metanet" (coupling_modes.METANETCoupling
            with the candidate's per-class s0: seed and spawn gaps per class, local
            transition region, uncapped merge ports, the network's lane limits -- which
            CalibEngine replaces with the class v0 anyway)."""
            self.hero_data_id = None
            # load_visible (called by the base __init__) reads this before seeding
            self._seed_gap = float(calib_params["s0_m"]) if seed_spacing == "s0" else None
            if coupling == "metanet":
                from coupling_modes import make_coupling
                kwargs["coupling"] = make_coupling(
                    "metanet", fd=kwargs.get("fd"),
                    class_params=class_params if class_params is not None else {-1: {"s0_m": calib_params["s0_m"]}},
                    default_gap=float(calib_params["s0_m"]), gap_rule="class")
            elif coupling != "legacy":
                raise ValueError(f"coupling must be legacy or metanet, got {coupling!r}")
            super().__init__(*args, **kwargs)
            self.sumo_sim.__class__ = CalibEngine
            self.sumo_sim.calib_params = dict(calib_params)
            self.sumo_sim.idm_sigma = float(calib_params["sigma"])
            if class_params is not None:
                self.sumo_sim.class_sigma = {int(k): float(p["sigma"]) for k, p in class_params.items()}
                # IDM delta per class: SUMO does not expose it over TraCI, and the
                # virtual leader (METANET) computes the frontmost vehicle's IDM itself
                self.sumo_sim.class_delta = {int(k): float(p["delta"]) for k, p in class_params.items()}
                if any(float(p.get("T_cv", 0.0)) > 0 for p in class_params.values()):
                    self.sumo_sim.class_tau = {int(k): (float(p["T_s"]), float(p.get("T_cv", 0.0)))
                                               for k, p in class_params.items()}
            # spawn spacing follows the candidate's jam gap instead of the triangular FD's
            # (with a coupling mode the mode set it already: the smallest class s0, the same)
            if self.coupling is None:
                self.min_spawn_distance = float(calib_params["s0_m"])
                self.spawn_threshold = self.min_spawn_length + self.min_spawn_distance

        def load_visible(self):
            # seed_spacing "s0" (2026-12-14): with the FD's 19.71 m gap the overlap check
            # rejected 26-60% of the data's vehicles at each bubble start (gaps 8-28 m, ordinary
            # congested spacing; ~12 vehicles per lane max in the 300 m window), so every
            # bubble began ~20-35 vehicles short (claude_debug_junk_folder/seeding_trace.py)
            gap = getattr(self, "_seed_gap", None)
            if gap is not None:
                self.min_spawn_distance = gap
                self.spawn_threshold = self.min_spawn_length + gap
            super().load_visible()

        def load_hero(self, hero_road, desired_time, desired_s):
            # as I24MicroCouplerBase.load_hero, remembering the chosen row's data id
            potential = pd.concat(list(self.get_lane_dfs(
                desired_time - self.visible_time_max_difference, desired_time + self.visible_time_max_difference,
                desired_s - self.desired_s_max_difference, desired_s + self.desired_s_max_difference).values()))
            if len(potential) == 0:
                raise Exception(f"No available heroes with {hero_road} and {desired_time} and {desired_s}")
            potential["time_delta"] = (potential["time"] - desired_time).abs()
            potential["s_delta"] = (potential["s"] - desired_s).abs()
            row = potential.sort_values(by=["time_delta", "s_delta"]).iloc[0]
            self.hero_data_id = int(row["id"])
            self.hero_state = self.generate_vehicle_state_from_row(row, row.lane_id, float(row["time"]))
            self.hero_lane = row.lane_id
            self.current_timestamp = self.hero_state["time"]
            self.anchor_speed = self.hero_state["velocity"]

    class ReplayHeroPolicy(HeroPolicy):
        """Drives the hero along its recorded trajectory: speed = recorded speed plus a
        gentle correction of the position error (gain 0.2 /s), lane = recorded lane.
        After the trajectory ends (or leaves the road) the hero is handed back to SUMO."""

        def __init__(self, micro_df: pd.DataFrame, road: str):
            self.micro = micro_df
            self.road = str(road)
            self.t = None

        def reset(self, engine) -> None:
            self.engine = engine
            hid = engine.coupler.hero_data_id
            tr = self.micro[(self.micro["id"] == hid) & (self.micro["road_id"] == self.road)].sort_values("time")
            if len(tr) < 3:
                self.t = None
                return
            t, s = tr["time"].to_numpy(), tr["s"].to_numpy()
            grid = np.arange(t[0], t[-1], 0.5)
            sg = np.interp(grid, t, s)
            v = np.gradient(sg, grid)
            k = 3
            v = np.convolve(np.pad(v, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
            self.t, self.s, self.v = grid, sg, np.maximum(v, 0.0)
            self.lane_t, self.lane = t, tr["lane_id"].to_numpy()

        def act(self, obs: dict) -> Optional[dict]:
            if self.t is None:
                return None
            now = float(obs["time"])
            if now > self.t[-1]:
                self.t = None
                return {"speed": -1}
            v_rec = float(np.interp(now, self.t, self.v))
            s_rec = float(np.interp(now, self.t, self.s))
            act = {"speed": max(0.0, v_rec + 0.2 * (s_rec - float(obs["s"])))}
            lane = int(self.lane[min(int(np.searchsorted(self.lane_t, now)), len(self.lane) - 1)])
            if lane != int(obs["lane_id"]):
                try:
                    act["lane"] = int(self.engine.lane_index(self.road, lane))
                    act["lane_duration"] = 2.0
                except Exception:
                    pass
            return act

    return CalibEngine, CalibCoupler, ReplayHeroPolicy


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
MICRO_COLUMNS = ["id", "time", "class", "s", "t", "length", "width", "height", "road_id", "lane_id"]


def load_micro_window(dataset: str, roads: List[str], t0: float, t1: float, thin_s: float = 0.2) -> pd.DataFrame:
    """The trajectories of ``roads`` in [t0, t1), thinned from 0.04 s to one row per
    vehicle per ``thin_s`` (keeps exactly one sample of every vehicle in each thin_s
    interval, so the coupler's +-0.1 s seeding window still finds everyone)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tab = pq.read_table(os.path.join(dataset, "micro.parquet"), columns=MICRO_COLUMNS,
                        filters=[("road_id", "in", roads), ("time", ">=", t0), ("time", "<", t1)])
    phase = pc.subtract(tab["time"], t0)
    keep = pc.less(pc.subtract(phase, pc.multiply(pc.floor(pc.divide(phase, thin_s)), thin_s)), 0.04)
    return tab.filter(keep).to_pandas()


class DataGrid:
    """The thinned trajectories on the 2 s macro grid, for the data side of the
    lane-change, lane-share and speed-spread scores: s, lane and speed per (step, vehicle)."""

    def __init__(self, micro: pd.DataFrame, road: str, t0: float, steps: int, dt: float):
        m = micro[micro["road_id"] == str(road)]
        self.times = t0 + dt * np.arange(steps + 1)
        ids = m["id"].unique()
        self.ids = np.zeros(len(ids), dtype=np.int64)   # column -> recorded vehicle id (set below)
        n = len(self.times)
        self.s = np.full((n, len(ids)), np.nan)
        self.lane = np.zeros((n, len(ids)), dtype=int)
        self.v = np.full((n, len(ids)), np.nan)
        # per vehicle (column): I-24 MOTION class (most frequent label) and median length
        self.cls = np.full(len(ids), -1, dtype=int)
        self.length = np.full(len(ids), 4.5)
        # for j, (_, g) in enumerate(m.sort_values("time").groupby("id", sort=False)):
        for j, (vid, g) in enumerate(m.sort_values("time").groupby("id", sort=False)):
            self.ids[j] = int(vid)
            self.cls[j] = int(g["class"].mode().iloc[0])
            self.length[j] = float(g["length"].median())
            t, s = g["time"].to_numpy(), g["s"].to_numpy()
            inside = (self.times >= t[0]) & (self.times <= t[-1])
            if inside.sum() < 1 or len(t) < 2:
                continue
            self.s[inside, j] = np.interp(self.times[inside], t, s)
            idx = np.clip(np.searchsorted(t, self.times[inside]), 0, len(t) - 1)
            self.lane[inside, j] = g["lane_id"].to_numpy()[idx]
            v = np.gradient(s, t) if len(t) > 2 else np.full(len(t), (s[-1] - s[0]) / max(t[-1] - t[0], 1e-6))
            self.v[inside, j] = np.interp(self.times[inside], t, v)


def pin_macro_to_data(sim, rho_t: pd.DataFrame, vel_t: pd.DataFrame, times: np.ndarray, roads: List[str]):
    """Pre-step callback: every base cell of ``roads`` (and their ramps, as present in
    rho_t) the macro side still covers is set to the data's density and speed at the
    current time -- density over the length its macro mass is spread on
    (macro_length), so partly masked cells keep the convention base_to_active uses.
    Base cells wholly under a mask (no normal active cell over them last step) are
    left alone: their vehicles are the bubble's."""
    def cb(current_time, resolution):
        j = int(min(max(np.searchsorted(times, current_time - 1e-6), 0), len(times) - 1))
        covered_by_mask, covered_normal = set(), set()
        act = getattr(sim, "active", None)
        if act is not None:
            for ac in act.active_cells.values():
                for (key, _s0, _s1) in ac.base_segments:
                    (covered_by_mask if ac.kind == "mask" else covered_normal).add(key)
        for r in sim.network.roads.values():
            for c in r.cells.values():
                key = (c.road_id, c.cell_id)
                if c.cell_id not in rho_t.columns:
                    continue
                if key in covered_by_mask and key not in covered_normal:
                    continue
                L = c.macro_length if c.macro_length is not None else c.length
                rho = rho_t[c.cell_id].iloc[j]
                vel = vel_t[c.cell_id].iloc[j]
                if np.isfinite(rho):
                    c.mass = float(rho) * L
                if np.isfinite(vel):
                    c.velocity = float(vel)
    return cb


# --------------------------------------------------------------------------- #
# Data face fluxes (2026-12-14)
# --------------------------------------------------------------------------- #
# The METANET face flux min(demand, S_int - c rho_int) caps the bubble's inflow at the
# per-lane METANET fit's equilibrium peak, rho_crit v_free e^(-1/alpha): ~1250-1500
# veh/h/lane (median) where the data's per-lane flows exceed it 20-26% of the cell-time,
# so every run held ~80% of the data's vehicles whatever the driver parameters
# (count ratio 0.78-0.83). With the macro side pinned to the data anyway, the calibration
# takes the face fluxes from the data instead: the recorded vehicles crossing each moving
# face, counted on the raw 0.2 s points (DataFaceFlux.fine_crossings). The supply is then
# the micro side's own (a vehicle spawns only where it fits); what it cannot place waits in
# the flux memory and shows up in tp. Calibration only: in the coupled demo METANET sets
# the faces.
#
# The trajectories are fragmented (11-21, 10 min of road 2: 32,342 ids, median track 8.6 s
# / 37 m; ~1,600 tracks start and end inside the 300 m window per sample), but a crossing
# is lost only when a break straddles the face: the 0.2 s counts matched an Edie band flux
# around the face to a few vehicles per lane. The net counts are genuinely negative at the
# rear in the slow lanes (-1, -2: the bubble outruns them) and positive in the fast ones.
# Tried on the way (kept below): the 2 s grid count (``crossings``, ~10 vehicles off the
# fine count per sample), the pinned data cell's rho_d (v_d - c) at both faces
# (``cell_flux``: a 1 m/s offset between a lane's mean speed and the hero's is ~10
# phantom vehicles per lane per 10 min), and METANET's faces without supply caps
# (``upwind_flux``).
# DATA_FACE_LAG = 1   # data step offset of the face positions (see DataFaceFlux.crossings)
# 0: the bubble middle at coupler clock t matches the hero's recorded s at step t to a
# median 0.28 m (lag 1: 11.4 m, lag -1: 11.9 m; claude_debug_junk_folder/data_face_flux_check.py)
DATA_FACE_LAG = 0


class DataFaceFlux:
    """Data face fluxes for DataFluxBridge's masks: ``cell_flux`` gives the pinned data
    cell's moving-frame flow at a face. ``apply`` False only logs it next to the METANET
    flux (``face_flux="metanet_diag"``). Totals are vehicles per sample, all lanes."""

    # def __init__(self, grid: "DataGrid", t0: float, dt: float, apply: bool, lag: int = DATA_FACE_LAG):
    def __init__(self, grid: "DataGrid", t0: float, dt: float, apply: bool, lag: int = DATA_FACE_LAG,
                 micro: Optional[pd.DataFrame] = None, road: str = "2", trace: bool = False):
        self.grid, self.t0, self.dt, self.apply, self.lag = grid, t0, dt, apply, lag
        self.prev: Dict[Tuple[int, int, str], Tuple[int, float]] = {}
        self.totals = {"face_in_data": 0.0, "face_in_metanet": 0.0, "face_out_data": 0.0, "face_out_metanet": 0.0}
        # (sim_time, coupler clock, bubble middle, hero data id): lag check
        self.track: List[Tuple[float, float, float, int]] = []
        # fine_crossings: consecutive raw points of each track as pairs (a -> b), sorted by
        # the later point's time; each face's path so far
        self.pairs = None
        if micro is not None:
            m = micro[micro["road_id"] == str(road)].sort_values(["id", "time"])
            vid, t, s = m["id"].to_numpy(), m["time"].to_numpy(dtype=float), m["s"].to_numpy(dtype=float)
            ln = m["lane_id"].to_numpy().astype(int)
            same = vid[1:] == vid[:-1]
            o = np.argsort(t[1:][same], kind="stable")
            self.pairs = {"ta": t[:-1][same][o], "sa": s[:-1][same][o], "la": ln[:-1][same][o],
                          "tb": t[1:][same][o], "sb": s[1:][same][o], "lb": ln[1:][same][o]}
        self.face_hist: Dict[Tuple[int, str], Tuple[List[float], List[float]]] = {}
        self._fine_cache: Dict[Tuple[int, str, float], Dict[int, int]] = {}
        self.trace_on = trace
        self.trace: List[dict] = []    # per step: memories and vehicle counts per lane (trace=True)
        # Arrivals from the data, departures from SUMO (2026-12-14). Booking the data's
        # departures too (vehicles falling out behind the bubble in the slow lanes -1/-2,
        # -40 to -80 per sample) left rear memories of -10 to -30 in those lanes: SUMO's
        # vehicles did not fall back as fast, the debt absorbed every later arrival, and the
        # lanes under-filled (count ratio 0.66-0.84 vs METANET's 0.86;
        # claude_debug_junk_folder/face_memory_trace.py). So with ``apply`` only arrivals
        # are booked, and DataFluxBridge undoes the coupler's credits for vehicles leaving.
        self.arrivals_only = apply
        self.totals.update({"departed_rear": 0.0, "departed_front": 0.0, "insertion_recredits": 0.0})

    def fine_crossings(self, key: int, lane: int, side: str, face_s: float, clock: float) -> float:
        """Net recorded vehicles through face ``side`` of lane ``lane`` since the face's
        previous step, from the raw (0.2 s) points: a crossing is a sign change of
        s - face between two consecutive points of one track id -- gaps inside a track
        included (same vehicle) -- with the face interpolated along its own path at both
        points' times. Fragmentation only loses a crossing when a track break straddles
        the face; on three samples these counts matched an Edie band flux around the face
        (20 / 40 m) to a few vehicles per lane (claude_debug_junk_folder/
        face_crossing_compare.py). Into the bubble for "rear", out of it for "front"."""
        ck = (key, side, round(clock, 6))
        if ck not in self._fine_cache:
            ht, hp = self.face_hist.setdefault((key, side), ([], []))
            counts: Dict[int, int] = {}
            if ht and clock > ht[-1]:
                P = self.pairs
                i0, i1 = np.searchsorted(P["tb"], ht[-1], side="right"), np.searchsorted(P["tb"], clock, side="right")
                ta, sa, la, tb, sb, lb = (P[x][i0:i1] for x in ("ta", "sa", "la", "tb", "sb", "lb"))
                ht_a = np.r_[ht, clock]
                hp_a = np.r_[hp, face_s]
                known = ta >= ht_a[0]
                fa, fb = np.interp(ta, ht_a, hp_a), np.interp(tb, ht_a, hp_a)
                ra, rb = sa - fa, sb - fb
                fwd = known & (ra < 0) & (rb >= 0)
                back = known & (ra >= 0) & (rb < 0)
                # lane inside the bubble: rear -- after a forward crossing, before a backward
                # one; front -- before a forward crossing, after a backward one
                lf, lbk = (lb, la) if side == "rear" else (la, lb)
                if self.arrivals_only:
                    # only vehicles entering the bubble: forward through the rear, backward
                    # through the front (swept in, booked < 0); departures are SUMO's own
                    if side == "rear":
                        back = np.zeros_like(back)
                    else:
                        fwd = np.zeros_like(fwd)
                for l in np.unique(np.r_[lf[fwd], lbk[back]]):
                    counts[int(l)] = int((fwd & (lf == l)).sum()) - int((back & (lbk == l)).sum())
            if not ht or clock > ht[-1]:
                ht.append(float(clock))
                hp.append(float(face_s))
            self._fine_cache = {k: v for k, v in self._fine_cache.items() if k[2] >= round(clock, 6)}
            self._fine_cache[ck] = counts
        return float(self._fine_cache[ck].get(int(lane), 0))

    @staticmethod
    def cell_flux(exterior, c: float, model) -> float:
        """rho (v - c) of the data cell ``exterior`` (pinned to macro.parquet this step) at a
        face moving at c, veh/s: >0 = traffic passes the face forward (into the bubble at
        the rear, out of it at the front), <0 = the face outruns it. The data's own flow
        in the face's frame; no supply term."""
        rho = float(exterior.density)
        v = exterior.velocity
        if v is None:
            v = model.params_for(exterior).equilibrium_speed(rho)
        return rho * (float(v) - float(c))

    @staticmethod
    def upwind_flux(mask, side: str, exterior, mask_cell, model, dt: float) -> float:
        """The face flux (veh/s, >0 into the bubble at the rear / out of it at the front)
        from whichever side traffic crosses it from, in the face's frame -- METANET's
        rear/front_boundary_flux_metanet without their supply caps:
        * rear: traffic behind catches the face (v_ext >= c): the data cell's rho (v - c);
          else the bubble's own vehicles fall out behind: min(0, rho_int (v_int - c));
        * front: the bubble's vehicles catch the face (v_int >= c): rho_int (v_int - c);
          else the face sweeps in the data cell's: min(0, rho_ext (v_ext - c)).
        Interior state: the mask's Edie face state, as METANET's. Prescribing the data's
        flow on both sides whatever the direction (cell_flux) drained the bubble: rho (v - c)
        is a small difference, and a 1 m/s offset between a lane cell's mean speed and the
        hero's is ~10 vehicles per lane per 10 minutes."""
        c = mask.metanet_face_speed()
        rho_e = float(exterior.density)
        v_e = exterior.velocity if exterior.velocity is not None else \
            model.params_for(exterior).equilibrium_speed(rho_e)
        rho_i, v_i = mask.metanet_face_state(side, dt)
        if v_i is None:
            p_i = model.per_cell_params.get(mask_cell.base_segments[0][0], model.params) \
                if mask_cell.base_segments else model.params
            v_i = p_i.equilibrium_speed(rho_i)
        if side == "rear":
            return rho_e * (v_e - c) if v_e >= c else min(0.0, rho_i * (v_i - c))
        # return rho_i * (v_i - c) if v_i >= c else min(0.0, rho_e * (v_e - c))
        # front: the road ahead is the data's, so its moving-frame flow is the supply --
        # the bubble's vehicles leave no faster than the data's traffic passes the face,
        # and when that traffic is slower than the face (<0) the face sweeps it in.
        # Uncapped (the line above) let a fast interior drain the bubble (count ratio
        # 0.57-0.75 on three samples, METANET's 0.86).
        return min(max(rho_i * (v_i - c), 0.0), rho_e * (v_e - c))

    # Unused (fragmented trajectories, see above): net recorded vehicles through a face.
    def crossings(self, key: int, lane: int, side: str, face_s: float, data_time: float) -> float:
        """Net recorded vehicles through face ``side`` of lane ``lane`` since this face's
        previous call: into the bubble for "rear", out of it for "front". ``data_time``
        is the bubble's own clock (the coupler's current_timestamp, which starts at the
        hero's recorded row, not at the simulation's time): the faces sit where the
        recording put the hero at that time, so the data step is k = (data_time - t0)/dt
        + lag (DATA_FACE_LAG, from the lag check). A face seen for the first time (new
        bridge, new lane) or after a skipped step counts 0."""
        g = self.grid
        k = int(round((data_time - self.t0) / self.dt)) + self.lag
        k = min(max(k, 0), len(g.times) - 1)
        prev = self.prev.get((key, lane, side))
        self.prev[(key, lane, side)] = (k, float(face_s))
        if prev is None or prev[0] != k - 1:
            return 0.0
        f0, f1 = prev[1], float(face_s)
        s0, s1 = g.s[k - 1], g.s[k]
        ok = np.isfinite(s0) & np.isfinite(s1)
        fwd = ok & (s0 < f0) & (s1 >= f1)     # passed the face going forward (relative to it)
        back = ok & (s0 >= f0) & (s1 < f1)    # fell back behind it
        if side == "rear":
            # in: forward crossers, booked to the lane they are in now (inside); out: those
            # falling behind, from the lane they were in (inside)
            n = int((fwd & (g.lane[k] == lane)).sum()) - int((back & (g.lane[k - 1] == lane)).sum())
        else:
            # out: forward crossers from the lane they were in (inside); in: those the face
            # swept in, to the lane they are in now
            n = int((fwd & (g.lane[k - 1] == lane)).sum()) - int((back & (g.lane[k] == lane)).sum())
        return float(n)


def _data_flux_classes():
    """DataFluxBridge: I24MicroSimBridgeFull whose lane masks take their METANET face
    fluxes from a DataFaceFlux. Built lazily (imports simulation / the bridge)."""
    import itertools
    from functools import partial

    from i24_micro_bridge_full import I24MicroSimBridgeFull
    from simulation import I24MicroMask

    class DataFluxMask(I24MicroMask):
        """Set on each lane mask after the bridge rebuilds it (__class__ swap: the bridge
        constructs I24MicroMask itself). The METANET flux is still evaluated, for the
        diagnostic, and its booking into the memories undone when the data's applies."""
        _ff: Optional[DataFaceFlux] = None
        _ff_key: int = 0
        _ff_clock: float = 0.0     # the bubble's clock (coupler current_timestamp) this step

        # (first version: n = self._ff.crossings(self._ff_key, self.lane, side, face s,
        #  self._ff_clock) vehicles in place of q dt -- see DataFaceFlux)
        # (second: q = self._ff.cell_flux(exterior, self.metanet_face_speed(), model) at both
        #  faces whatever the direction -- see DataFaceFlux.upwind_flux)
        # (third: q = self._ff.upwind_flux(self, side, exterior, mask_cell, model, dt) --
        #  METANET's faces without supply caps, front capped by the data cell's flow)
        def rear_boundary_flux_metanet(self, exterior, mask_cell, model, sim_time, dt):
            mem, tot = self.rear_flux_memory, self.rear_flux_total
            q_m = super().rear_boundary_flux_metanet(exterior, mask_cell, model, sim_time, dt)
            q = self._ff.fine_crossings(self._ff_key, self.lane, "rear", self.segments[0].start_s,
                                        self._ff_clock) / dt
            self._ff.totals["face_in_metanet"] += q_m * dt
            self._ff.totals["face_in_data"] += q * dt
            if not self._ff.apply:
                return q_m
            self.rear_flux_memory, self.rear_flux_total = mem + q * dt, tot + q * dt
            self.current_rear_flux = q
            return q

        def front_boundary_flux_metanet(self, exterior, mask_cell, model, sim_time, dt):
            mem, tot = self.front_flux_memory, self.front_flux_total
            q_m = super().front_boundary_flux_metanet(exterior, mask_cell, model, sim_time, dt)
            q = self._ff.fine_crossings(self._ff_key, self.lane, "front", self.segments[-1].end_s,
                                        self._ff_clock) / dt
            self._ff.totals["face_out_metanet"] += q_m * dt
            self._ff.totals["face_out_data"] += q * dt
            if not self._ff.apply:
                return q_m
            self.front_flux_memory, self.front_flux_total = mem + q * dt, tot + q * dt
            self.current_front_flux = q
            return q

    keys = itertools.count(1)

    class DataFluxBridge(I24MicroSimBridgeFull):
        def __init__(self, *args, face_flux: DataFaceFlux, **kwargs):
            super().__init__(*args, **kwargs)
            self._ff, self._ff_key = face_flux, next(keys)
            # the base registers partial(I24MicroSimBridgeFull._step, self) under the same
            # key: replace it (same key, same place in the callback order)
            self.sim.register_step_callback(partial(DataFluxBridge._step, self), self.bridge_callback_name)
            if face_flux.arrivals_only:
                self._drop_departure_credits()

        def _snapshot(self):
            return dict(self.flow_memory_rear), dict(self.flow_memory_front)

        def _restore(self, snap):
            r0, f0 = snap
            for lane in list(self.flow_memory_rear):
                if lane in r0:
                    self.flow_memory_rear[lane] = r0[lane]
            for lane in list(self.flow_memory_front):
                if lane in f0:
                    self.flow_memory_front[lane] = f0[lane]

        def _drop_departure_credits(self) -> None:
            """Arrivals-only data faces: a vehicle leaving SUMO's window (the coupler's
            retire_departed_vehicles) or the engine (driving off the coupled road, the
            engine's _reap_vanished_vehicles) is NOT credited back to the flux memories --
            with the faces booking only the data's arrivals, a credit would only be spawned
            again. An insertion that never took is still re-credited (re-owed). Instance
            wrappers: the shared coupler and engine are unchanged."""
            cp, ff = self.micro_coupler, self._ff
            orig_retire = cp.retire_departed_vehicles

            def retire():
                snap = self._snapshot()
                orig_retire()
                ff.totals["departed_rear"] += sum(self.flow_memory_rear.get(l, 0.0) - v for l, v in snap[0].items())
                ff.totals["departed_front"] += sum(v - self.flow_memory_front.get(l, 0.0) for l, v in snap[1].items())
                self._restore(snap)
            cp.retire_departed_vehicles = retire

            eng = getattr(cp, "sumo_sim", None)
            if eng is None or not hasattr(eng, "_reap_vanished_vehicles"):
                return
            orig_reap = eng._reap_vanished_vehicles

            def reap():
                pending = [(cid, rec) for cid, rec in getattr(eng, "visible_states", {}).items() if not rec.get("seen")]
                snap = self._snapshot()
                orig_reap()
                self._restore(snap)
                for cid, rec in pending:
                    if cid not in eng.visible_states and not rec.get("seen"):
                        # never entered SUMO: still owed at the side it was spawned for
                        cp.credit_lost_vehicle(rec["last_lane_id"], rec["spawn_side"])
                        ff.totals["insertion_recredits"] += 1
            eng._reap_vanished_vehicles = reap

        def _step(self, sim_time: float, dt: float) -> None:
            super()._step(sim_time, dt)
            if not self.running:
                return
            ts = getattr(self.micro_coupler, "current_timestamp", None)
            clock = float(sim_time) if ts is None else float(ts)
            if len(self._ff.track) < 400:
                hid = getattr(self.micro_coupler, "hero_data_id", None)
                self._ff.track.append((float(sim_time), clock, float(self.middle_s), -1 if hid is None else int(hid)))
            if self._ff.trace_on:
                # memories as the coupler left them (after last step's spawns/retirements),
                # vehicles per lane in SUMO's window and in the data's, this step
                vis = getattr(self.micro_coupler, "visible_state", {}) or {}
                g = self._ff.grid
                k = min(max(int(round((clock - self._ff.t0) / self._ff.dt)), 0), len(g.times) - 1)
                sk = g.s[k]
                inw = np.isfinite(sk) & (sk >= self.middle_s - self.margin_s) & (sk < self.middle_s + self.margin_s)
                self._ff.trace.append({
                    "t": clock, "key": self._ff_key, "mid": float(self.middle_s),
                    "rear": {int(l): float(v) for l, v in self.flow_memory_rear.items()},
                    "front": {int(l): float(v) for l, v in self.flow_memory_front.items()},
                    "n_sim": {int(l): len(d) for l, d in vis.items()},
                    "n_data": {int(l): int((g.lane[k, inw] == l).sum()) for l in self.segments},
                    "ports": {str(p): float(getattr(o, "bank", 0.0)) for p, o in getattr(self, "ports", {}).items()}})
            for lane in self.segments:
                mask = self.sim.masking_cells.get(self._mask_id(lane))
                if mask is not None and type(mask) is I24MicroMask:
                    mask.__class__ = DataFluxMask
                    mask._ff, mask._ff_key, mask._ff_clock = self._ff, self._ff_key, clock

    return DataFluxBridge


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
DS_SCALES = (130.0 / 3.6, 0.1, 2500.0 / 3600.0)      # speed m/s, density veh/m, flow veh/s (eq. 5 form)
DS_WEIGHTS = (20.0, 1.0, 1.0)                         # as net.WEIGHTS (v, rho, q)
TP_SCALE = 3.0                                        # vehicles
LC_SHARE_SCALE = 0.05                                 # lane share
SV_SCALE = 5.0 / 3.6                                  # m/s
# per-class terms (class_terms)
CLASS_REL_SCALE = 5.0 / 3.6     # class mean speed relative to everyone in the window, m/s
CLASS_SV_SCALE = 5.0 / 3.6      # class speed spread, m/s
CLASS_SHARE_SCALE = 0.05        # class lane share
CLASS_GAP_SCALE = 0.3           # follower time gap median and IQR, s
GAP_MIN_SPEED = 5.0             # m/s: time gaps only when moving
GAP_MAX_S = 5.0                 # s: longer time gaps are not following
# Weight of the time-gap IQR. 0: every driver of a class shares one T, so the data's
# between-driver spread (IQR ~1.2 s vs ~0.35 s in SUMO) has no parameter to fit it --
# only sigma would move it, by destabilising following. Reported as a diagnostic.
CLASS_GAP_IQR_WEIGHT = 1.0
CLASS_MIN_STEPS = 20           # vehicle-steps per side below which a class term is not formed
CLASS_MIN_GAPS = 10


def _new_class_stats() -> dict:
    return {"n": 0, "rel": 0.0, "v": 0.0, "v2": 0.0, "lanes": {}, "lc": 0, "gaps": []}


def accumulate_class_stats(stats: Dict[int, dict], cls, lane, s, v, length) -> None:
    """One step's vehicles in the window (arrays) into per-class sums: vehicle-steps,
    speed relative to the window mean, speed and its square, vehicle-steps per lane, and
    the time gaps of each moving follower to its leader in the same lane (s is the rear,
    gap = s_leader - s_follower - length_follower)."""
    cls, lane, s, v, length = (np.asarray(x) for x in (cls, lane, s, v, length))
    ok = np.isfinite(v) & np.isfinite(s) & (cls >= 0)
    cls, lane, s, v, length = cls[ok], lane[ok], s[ok], v[ok], length[ok]
    if len(v) == 0:
        return
    mean_v = float(v.mean())
    for c in np.unique(cls):
        m = cls == c
        st = stats.setdefault(int(c), _new_class_stats())
        st["n"] += int(m.sum())
        st["rel"] += float((v[m] - mean_v).sum())
        st["v"] += float(v[m].sum())
        st["v2"] += float((v[m] ** 2).sum())
        for ln, k in zip(*np.unique(lane[m], return_counts=True)):
            st["lanes"][str(int(ln))] = st["lanes"].get(str(int(ln)), 0) + int(k)
    for ln in np.unique(lane):
        idx = np.where(lane == ln)[0]
        idx = idx[np.argsort(s[idx])]
        f, l = idx[:-1], idx[1:]
        gap = s[l] - s[f] - length[f]
        moving = v[f] >= GAP_MIN_SPEED
        th = np.where(moving, gap / np.maximum(v[f], 1e-6), np.inf)
        keep = moving & (gap > 0) & (th <= GAP_MAX_S)
        for c, t in zip(cls[f][keep], th[keep]):
            stats.setdefault(int(c), _new_class_stats())["gaps"].append(round(float(t), 3))


def merge_class_stats(many: List[Dict]) -> Dict[int, dict]:
    """Pool per-class stats over samples (keys may be str after a JSON round trip)."""
    out: Dict[int, dict] = {}
    for stats in many:
        for c, st in stats.items():
            o = out.setdefault(int(c), _new_class_stats())
            for k in ("n", "rel", "v", "v2", "lc"):
                o[k] += st[k]
            for ln, k in st["lanes"].items():
                o["lanes"][ln] = o["lanes"].get(ln, 0) + k
            o["gaps"].extend(st["gaps"])
    return out


# def class_terms(sim: Dict, data: Dict, c: int, dt: float) -> Optional[Dict[str, float]]:
def class_terms(sim: Dict, data: Dict, c: int, dt: float, p25_weight: float = 0.0) -> Optional[Dict[str, float]]:
    """Class c's score, sim against data (pooled or one sample's stats): relative speed,
    speed spread, lane shares, persistent lane-change rate, follower time-gap median and
    IQR. None when either side has fewer than CLASS_MIN_STEPS vehicle-steps of c.
    ``p25_weight`` > 0 adds the gap 25th percentile (the short-gap tail: median + IQR
    alone let the curr3 cars keep p25 ~0.2 s long, under-filling the bubble); 0 = as before."""
    s, d = sim.get(c) or sim.get(str(c)), data.get(c) or data.get(str(c))
    if not s or not d or s["n"] < CLASS_MIN_STEPS or d["n"] < CLASS_MIN_STEPS:
        return None

    def sd(x):
        return math.sqrt(max(x["v2"] / x["n"] - (x["v"] / x["n"]) ** 2, 0.0))
    rel = ((s["rel"] / s["n"] - d["rel"] / d["n"]) / CLASS_REL_SCALE) ** 2
    sv = ((sd(s) - sd(d)) / CLASS_SV_SCALE) ** 2
    lanes = set(s["lanes"]) | set(d["lanes"])
    share = float(np.mean([(s["lanes"].get(l, 0) / s["n"] - d["lanes"].get(l, 0) / d["n"]) ** 2
                           for l in lanes])) / CLASS_SHARE_SCALE ** 2
    rate_s, rate_d = s["lc"] / (s["n"] * dt / 3600.0), d["lc"] / (d["n"] * dt / 3600.0)
    lc = ((rate_s - rate_d) / max(rate_d, 5.0)) ** 2
    gap, q_s, q_d = 0.0, None, None
    if len(s["gaps"]) >= CLASS_MIN_GAPS and len(d["gaps"]) >= CLASS_MIN_GAPS:
        q_s, q_d = np.percentile(s["gaps"], [25, 50, 75]), np.percentile(d["gaps"], [25, 50, 75])
        # gap = ((q_s[1] - q_d[1]) / CLASS_GAP_SCALE) ** 2 \
        #     + (((q_s[2] - q_s[0]) - (q_d[2] - q_d[0])) / CLASS_GAP_SCALE) ** 2
        gap = ((q_s[1] - q_d[1]) / CLASS_GAP_SCALE) ** 2 \
            + CLASS_GAP_IQR_WEIGHT * (((q_s[2] - q_s[0]) - (q_d[2] - q_d[0])) / CLASS_GAP_SCALE) ** 2
        if p25_weight > 0:
            gap += p25_weight * ((q_s[0] - q_d[0]) / CLASS_GAP_SCALE) ** 2
    return {"total": rel + sv + share + lc + gap, "rel": rel, "sv": sv, "share": share, "lc": lc, "gap": gap,
            "rel_kmh_sim": 3.6 * s["rel"] / s["n"], "rel_kmh_data": 3.6 * d["rel"] / d["n"],
            "sd_kmh_sim": 3.6 * sd(s), "sd_kmh_data": 3.6 * sd(d), "lc_rate_sim": rate_s, "lc_rate_data": rate_d,
            "gap_q_sim": None if q_s is None else [round(float(x), 3) for x in q_s],
            "gap_q_data": None if q_d is None else [round(float(x), 3) for x in q_d],
            "steps_sim": s["n"], "steps_data": d["n"]}


class SampleScorer:
    """Accumulates the four score parts (module doc). Called as a PRE-step callback
    (and once after the last step): at that point the previous step is complete,
    whatever order the bridge's own post-step callback ended up in after a restart
    (a new bridge registers its callbacks last)."""

    def __init__(self, sim, road: str, rho_t, vel_t, times, grid: DataGrid, margin_s: float):
        self.sim, self.road, self.rho_t, self.vel_t, self.times = sim, str(road), rho_t, vel_t, times
        self.grid, self.margin = grid, margin_s
        self.t0 = float(grid.times[0])
        self.dt = float(grid.times[1] - grid.times[0]) if len(grid.times) > 1 else 2.0
        self.k = 0
        self.ds_sum, self.ds_n = 0.0, 0
        self.backlog = []
        self.mem_sum: Dict[str, float] = {}
        self.mem_n: Dict[str, int] = {}
        self.data_lc_persistent = 0
        self.sweep_backlog: List[float] = []
        # micro lane histories (last 5 scored steps; None = not in the window then)
        self.sim_hist: Dict[int, List[Optional[int]]] = {}
        self.sim_lc_raw = 0
        self.prev_lane: Dict[int, int] = {}
        self.sim_lc = self.sim_vsteps = 0
        self.sim_lane_time: Dict[int, int] = {}
        self.sim_speeds: List[float] = []
        self.data_lc = self.data_vsteps = 0
        self.data_lane_time: Dict[int, int] = {}
        self.data_speeds: List[float] = []
        # per I-24 class sums (accumulate_class_stats), sim and data; class of each sim vehicle
        self.cls_sim: Dict[int, dict] = {}
        self.cls_data: Dict[int, dict] = {}
        self.sim_cls_of: Dict[int, int] = {}
        self.cells = {}
        for c in sim.network.roads[self.road].cells.values():
            self.cells.setdefault(c.lane, []).append(c)

    def __call__(self, current_time, resolution):
        self.k = int(round((current_time - self.t0) / self.dt))
        bridge = getattr(self.sim, "current_bridge", None)
        if bridge is None or not bridge.running or not bridge.initialized:
            self.prev_lane = {}
            return
        coupler = bridge.micro_coupler
        lo, hi = bridge.middle_s - self.margin, bridge.middle_s + self.margin
        # --- micro vehicles now (after this step's micro advance) ---
        # vehs = []
        # for lane, d in getattr(coupler, "visible_state", {}).items():
        #     for vid, vd in d.items():
        #         vehs.append((int(vd["id"]), int(vd["lane_id"]), float(vd["s"]), float(vd["velocity"])))
        # if coupler.hero_state is not None:
        #     h = coupler.hero_state
        #     vehs.append((int(h["id"]), int(h["lane_id"]), float(h["s"]), float(h["velocity"])))
        # (id, lane, s, velocity, I-24 class or -1, length)
        _cls = class_index   # the coupler's visible state carries the class as a str ("0".."5")
        vehs = []
        for lane, d in getattr(coupler, "visible_state", {}).items():
            for vid, vd in d.items():
                vehs.append((int(vd["id"]), int(vd["lane_id"]), float(vd["s"]), float(vd["velocity"]),
                             _cls(vd.get("class")), float(vd.get("length", 4.5))))
        if coupler.hero_state is not None:
            h = coupler.hero_state
            vehs.append((int(h["id"]), int(h["lane_id"]), float(h["s"]), float(h["velocity"]),
                         _cls(h.get("class")), float(h.get("length", 4.5))))
        vehs = [v for v in vehs if lo <= v[2] <= hi]
        if vehs:
            accumulate_class_stats(self.cls_sim, *zip(*[(v[4], v[1], v[2], v[3], v[5]) for v in vehs]))
        for v in vehs:
            self.sim_cls_of[v[0]] = v[4]
        # --- ds: base cells wholly inside a lane's masked segment ---
        j = int(min(max(np.searchsorted(self.times, current_time - 1e-6), 0), len(self.times) - 1))
        for lane, seg in bridge.segments.items():
            for c in self.cells.get(lane, []):
                if c.start_s < seg.start_s - 1e-6 or c.end_s > seg.end_s + 1e-6 or c.cell_id not in self.rho_t.columns:
                    continue
                inside = [v for v in vehs if v[1] == lane and c.start_s <= v[2] < c.end_s]
                rho_s = len(inside) / c.length
                v_s = (len(inside) / sum(1.0 / max(v[3], 0.1) for v in inside)) if inside else None
                rho_d, v_d = float(self.rho_t[c.cell_id].iloc[j]), float(self.vel_t[c.cell_id].iloc[j])
                if not (np.isfinite(rho_d) and np.isfinite(v_d)):
                    continue
                if v_s is None:
                    v_s = v_d if rho_d < 1e-9 else 0.0
                e = (DS_WEIGHTS[0] * ((v_s - v_d) / DS_SCALES[0]) ** 2
                     + DS_WEIGHTS[1] * ((rho_s - rho_d) / DS_SCALES[1]) ** 2
                     + DS_WEIGHTS[2] * ((rho_s * v_s - rho_d * v_d) / DS_SCALES[2]) ** 2)
                self.ds_sum += e
                self.ds_n += 1
        # --- tp: vehicles owed through the faces beyond the step in flight. A memory out
        # of balance either way is a backlog: rear > 0 inflow not yet put into SUMO,
        # rear < 0 vehicles the face swept out not yet released; front < 0 vehicles to
        # sweep in not yet spawned, front > 0 outflow SUMO has not yet delivered. ---
        # owed = sum(max(0.0, abs(m) - 1.0) for m in bridge.flow_memory_rear.values()) \
        #     + sum(max(0.0, abs(m) - 1.0) for m in bridge.flow_memory_front.values())
        # Scored: the BOTTLENECK directions only -- inflow the rear face delivered that is
        # not yet in SUMO (rear > 0) and outflow the front face took that SUMO has not yet
        # delivered (front > 0). The other signs are the moving faces' sweep bookkeeping
        # (vehicles the face passed, not yet crossed in SUMO): a diagnostic, not IDM.
        owed = sum(max(0.0, m - 1.0) for m in bridge.flow_memory_rear.values()) \
            + sum(max(0.0, m - 1.0) for m in bridge.flow_memory_front.values())
        sweep = sum(max(0.0, -m - 1.0) for m in bridge.flow_memory_rear.values()) \
            + sum(max(0.0, -m - 1.0) for m in bridge.flow_memory_front.values())
        self.backlog.append(owed)
        self.sweep_backlog.append(sweep)
        # diagnostics: signed memories per face and lane, and port banks
        for side, mem in (("rear", bridge.flow_memory_rear), ("front", bridge.flow_memory_front)):
            for lane, m in mem.items():
                key = f"{side}{lane}"
                self.mem_sum[key] = self.mem_sum.get(key, 0.0) + m
                self.mem_n[key] = self.mem_n.get(key, 0) + 1
        for pid, p in getattr(bridge, "ports", {}).items():
            key = f"port:{pid}"
            self.mem_sum[key] = self.mem_sum.get(key, 0.0) + float(getattr(p, "bank", 0.0))
            self.mem_n[key] = self.mem_n.get(key, 0) + 1
        # --- lc / shares / speeds, micro ---
        lanes_now = {}
        # for vid, lane, s, v in vehs:
        for vid, lane, s, v, _c, _len in vehs:
            lanes_now[vid] = lane
            self.sim_vsteps += 1
            self.sim_lane_time[lane] = self.sim_lane_time.get(lane, 0) + 1
            self.sim_speeds.append(v)
            if vid in self.prev_lane and self.prev_lane[vid] != lane:
                self.sim_lc_raw += 1
        self.prev_lane = lanes_now
        # lane changes counted as on the data (see below): old lane held for the 2 steps
        # before, new lane for the 2 after, so both sides use the same rule
        for vid in set(self.sim_hist) | set(lanes_now):
            h = self.sim_hist.setdefault(vid, [])
            h.append(lanes_now.get(vid))
            if len(h) > 5:
                del h[0]
            if len(h) == 5 and None not in h and h[0] == h[1] and h[2] != h[1] and h[3] == h[2] and h[4] == h[2]:
                self.sim_lc += 1
                c = self.sim_cls_of.get(vid, -1)
                if c >= 0:
                    self.cls_sim.setdefault(c, _new_class_stats())["lc"] += 1
            if all(x is None for x in h):
                del self.sim_hist[vid]
        # --- the same on the data, in the same moving window ---
        g = self.grid
        kk = min(self.k, len(g.times) - 1)
        s_now = g.s[kk]
        inw = np.isfinite(s_now) & (s_now >= lo) & (s_now <= hi)
        self.data_vsteps += int(inw.sum())
        for lane in np.unique(g.lane[kk, inw]):
            self.data_lane_time[int(lane)] = self.data_lane_time.get(int(lane), 0) + int((g.lane[kk, inw] == lane).sum())
        self.data_speeds.extend(g.v[kk, inw][np.isfinite(g.v[kk, inw])].tolist())
        if inw.any():
            accumulate_class_stats(self.cls_data, g.cls[inw], g.lane[kk, inw], s_now[inw], g.v[kk, inw], g.length[inw])
        if kk > 0:
            s_prev = g.s[kk - 1]
            both = inw & np.isfinite(s_prev) & (s_prev >= lo - 100) & (s_prev <= hi + 100)
            self.data_lc += int((g.lane[kk, both] != g.lane[kk - 1, both]).sum())
            # diagnostic: changes whose new lane holds for the next 2 grid steps (4 s) and
            # whose old lane was held for the 2 before -- no back-and-forth flips
            if 2 <= kk <= len(g.times) - 3:
                L = g.lane
                pers = both & (L[kk] != L[kk - 1]) & (L[kk + 1] == L[kk]) & (L[kk + 2] == L[kk]) \
                    & (L[kk - 2] == L[kk - 1]) & np.isfinite(g.s[kk + 2]) & np.isfinite(g.s[kk - 2])
                self.data_lc_persistent += int(pers.sum())
                for c in g.cls[pers]:
                    if c >= 0:
                        self.cls_data.setdefault(int(c), _new_class_stats())["lc"] += 1

    def parts(self, dt: float) -> Dict[str, float]:
        ds = self.ds_sum / max(self.ds_n, 1)
        tp = (float(np.mean(self.backlog)) / TP_SCALE) ** 2 if self.backlog else 0.0
        hours_s = self.sim_vsteps * dt / 3600.0
        hours_d = self.data_vsteps * dt / 3600.0
        rate_s = self.sim_lc / hours_s if hours_s > 0 else 0.0
        # rate_d = self.data_lc / hours_d if hours_d > 0 else 0.0
        # (raw data changes are >half lane-assignment flips of the reconstruction; both
        # sides now count only changes held 4 s either side)
        rate_d = self.data_lc_persistent / hours_d if hours_d > 0 else 0.0
        lanes = sorted(set(self.sim_lane_time) | set(self.data_lane_time))
        diffs = [self.sim_lane_time.get(l, 0) / max(self.sim_vsteps, 1)
                 - self.data_lane_time.get(l, 0) / max(self.data_vsteps, 1) for l in lanes]
        share_err = float(np.mean(np.square(diffs))) / LC_SHARE_SCALE ** 2 if lanes else 0.0
        lc = ((rate_s - rate_d) / max(rate_d, 5.0)) ** 2 + share_err
        sd_s = float(np.std(self.sim_speeds)) if self.sim_speeds else 0.0
        sd_d = float(np.std(self.data_speeds)) if self.data_speeds else 0.0
        sv = ((sd_s - sd_d) / SV_SCALE) ** 2
        return {"ds": ds, "tp": tp, "lc": lc, "sv": sv,
                # per-class sums for class_terms (pooled over a batch by the driver)
                "classes": {"sim": self.cls_sim, "data": self.cls_data, "dt": dt},
                "diag": {"ds_points": self.ds_n, "backlog_mean": float(np.mean(self.backlog)) if self.backlog else 0.0,
                         "lc_rate_sim": rate_s, "lc_rate_data": rate_d, "speed_sd_sim_kmh": sd_s * 3.6,
                         "speed_sd_data_kmh": sd_d * 3.6, "vehicle_steps_sim": self.sim_vsteps,
                         "vehicle_steps_data": self.data_vsteps,
                         "lc_rate_data_raw": self.data_lc / hours_d if hours_d > 0 else 0.0,
                         "lc_rate_sim_raw": self.sim_lc_raw / hours_s if hours_s > 0 else 0.0,
                         "sweep_backlog_mean": float(np.mean(self.sweep_backlog)) if self.sweep_backlog else 0.0,
                         "memory_mean": {k: round(self.mem_sum[k] / self.mem_n[k], 2) for k in sorted(self.mem_sum)}}}


# --------------------------------------------------------------------------- #
# One sample
# --------------------------------------------------------------------------- #
class NoBubble(Exception):
    """The sample never had a bubble: no recorded vehicle to ride in the period."""


def run_sample(day: str, t_offset_s: float, params: Dict[str, float], metanet_result_files: Dict[str, str],
               duration_s: float = 600.0, seed: int = 0, road: str = "2", initial_middle_s: float = 2600.0,
               max_middle_s: float = 6300.0, margin_s: float = 150.0, workdir: Optional[str] = None,
               verbose: bool = False, vehicle_classes: bool = False, on_sim=None,
               class_params: Optional[Dict[int, Dict[str, float]]] = None, face_flux: str = "metanet",
               face_trace: bool = False, seed_spacing: str = "fd", coupling: str = "legacy") -> dict:
    """Run one sample (day, period starting time_origin + t_offset_s) with candidate
    ``params`` and return {"parts": {...}, "seconds": ..., "error": ...}.

    ``vehicle_classes``: vehicles carry their I-24 MOTION class (vehicle_classes.py; the
    coupler's class-aware seeding and spawning, vTypes "cls0".."cls5"). ``on_sim``: called
    with the Simulation before it runs (tests register their own callbacks).
    ``class_params``: one parameter set per class (keys 0..5) -- each class its own
    vType (write_class_vtype_file) and noise sigma; implies vehicle_classes, and
    ``params`` is ignored (flatten_class_params).
    ``face_flux``: "metanet" (as before), "data" (the bubble faces pass the recorded
    vehicles' crossings, DataFaceFlux.fine_crossings, no supply) or "metanet_diag"
    (METANET faces, the data's crossings only logged); the last two add
    face_in/out_data/metanet (vehicles) to the diag. ``face_trace`` (with either):
    parts["face_trace"], every step's per-lane flux memories and vehicle counts.
    ``seed_spacing``: "fd" (as before) or "s0" -- the gap the bubble's initial seed
    requires between data vehicles (CalibCoupler)."""
    # ``coupling``: "legacy" (as before) or "metanet" (CalibCoupler, coupling_modes.py).
    if coupling not in ("legacy", "metanet"):
        raise ValueError(f"coupling must be legacy or metanet, got {coupling!r}")
    if seed_spacing not in ("fd", "s0"):
        raise ValueError(f"seed_spacing must be fd or s0, got {seed_spacing!r}")
    if face_flux not in ("metanet", "data", "metanet_diag"):
        raise ValueError(f"face_flux must be metanet, data or metanet_diag, got {face_flux!r}")
    if class_params is not None:
        # class_params = {int(k): dict(default_params(), **v) for k, v in class_params.items()}
        class_params = {int(k): dict(default_class_params(), **v) for k, v in class_params.items()}
        params = flatten_class_params(class_params)
        vehicle_classes = True
    t_wall = _time.time()
    import contextlib
    import io
    quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    try:
        with quiet:
            # parts = _run_sample(day, t_offset_s, params, metanet_result_files, duration_s, seed, road,
            #                     initial_middle_s, max_middle_s, margin_s, workdir)
            # parts = _run_sample(day, t_offset_s, params, metanet_result_files, duration_s, seed, road,
            #                     initial_middle_s, max_middle_s, margin_s, workdir, vehicle_classes, on_sim)
            # parts = _run_sample(day, t_offset_s, params, metanet_result_files, duration_s, seed, road,
            #                     initial_middle_s, max_middle_s, margin_s, workdir, vehicle_classes, on_sim,
            #                     class_params)
            parts = _run_sample(day, t_offset_s, params, metanet_result_files, duration_s, seed, road,
                                initial_middle_s, max_middle_s, margin_s, workdir, vehicle_classes, on_sim,
                                class_params, face_flux, face_trace, seed_spacing, coupling)
        return {"day": day, "t_offset_s": t_offset_s, "parts": parts, "seconds": _time.time() - t_wall, "error": None}
    except NoBubble as exc:
        # not a failure: nothing to calibrate against in this period (left out of the mean)
        return {"day": day, "t_offset_s": t_offset_s, "parts": None, "seconds": _time.time() - t_wall,
                "error": None, "skipped": str(exc)}
    except Exception as exc:
        return {"day": day, "t_offset_s": t_offset_s, "parts": None, "seconds": _time.time() - t_wall,
                "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]}


# def _run_sample(day, t_offset_s, params, metanet_result_files, duration_s, seed, road, initial_middle_s,
#                 max_middle_s, margin_s, workdir, vehicle_classes=False, on_sim=None, class_params=None):
def _run_sample(day, t_offset_s, params, metanet_result_files, duration_s, seed, road, initial_middle_s,
                max_middle_s, margin_s, workdir, vehicle_classes=False, on_sim=None, class_params=None,
                face_flux="metanet", face_trace=False, seed_spacing="fd", coupling="legacy"):
    import metanet_lanes_full
    from fd_params import canonical_params
    from i24_micro_bridge_full import I24MicroSimBridgeFull
    from simulation import GroundTruthStore, Network, TriangularFD

    CalibEngine, CalibCoupler, ReplayHeroPolicy = _calib_classes()
    # with open(os.path.join(HERE, "config_full", f"{day}.json")) as f:
    #     config = json.load(f)
    # config_full/<day>.json (2022 days) or config_full/<year>/<day>.json (live days, e.g. 2026-12-02_dc)
    from vehicle_classes import day_paths
    with open(day_paths(day)[0]) as f:
        config = json.load(f)
    dataset = os.path.join(HERE, config["storage_locations"]["simulation_dataset"])
    dt = float(config["road_data"][road]["time_step"])
    steps = int(round(duration_s / dt))
    t0 = float(config["time_origin"]) + float(t_offset_s)

    # macro side: per-lane METANET over road + ramps (its parameters only matter for the
    # bubble's receiving capacity), every macro cell pinned to the data each step
    net, _, keep = metanet_lanes_full.load_lane_network(config, [road])
    network = Network.from_dict(net)
    mparams = {}
    for path in metanet_result_files.values():
        with open(path if os.path.isabs(path) else os.path.join(HERE, path)) as f:
            mparams.update(metanet_lanes_full.per_lane_params_from_result(network, json.load(f)))
    sim, _ = metanet_lanes_full.build_lane_simulation(config, mparams, roads=[road], offset_s=t_offset_s,
                                                       hours=duration_s / 3600.0, record_rollout=False,
                                                       origin_queue=False, lateral=True, here=HERE)
    sim.min_cell_length = 100.0
    mdf = pd.read_parquet(os.path.join(dataset, "macro.parquet"),
                          filters=[("road_id", "in", sorted(keep)), ("time", ">=", t0 - 1e-6),
                                   ("time", "<", t0 + (steps + 1) * dt - 1e-6)])
    rho_t = mdf.pivot_table(index="time", columns="cell_id", values="density")
    vel_t = mdf.pivot_table(index="time", columns="cell_id", values="velocity")
    times = rho_t.index.to_numpy(dtype=float)
    sim.register_prestep_callback(pin_macro_to_data(sim, rho_t, vel_t, times, [road]), "calib_pin_data")

    # micro side: the window's trajectories (thinned), the candidate's vType file
    micro = load_micro_window(dataset, sorted(keep), t0 - 30.0, t0 + duration_s + 30.0)
    gt = GroundTruthStore(micro_df=micro)
    workdir = workdir or tempfile.mkdtemp(prefix="sumo_calib_")
    # vtype_file = write_vtype_file(params, os.path.join(workdir, f"vtype_{os.getpid()}_{seed}.add.xml"))
    if class_params is not None:
        vtype_file = write_class_vtype_file(class_params, os.path.join(workdir, f"vtype_{os.getpid()}_{seed}.add.xml"))
    else:
        vtype_file = write_vtype_file(params, os.path.join(workdir, f"vtype_{os.getpid()}_{seed}.add.xml"))
    fd_p = canonical_params()
    fd = TriangularFD(v_f=fd_p["v_f"], w=fd_p["w"], rho_j=fd_p["rho_j"])
    lanes = [-1, -2, -3, -4, -5]
    n_bridge = [0]
    class_tables = None
    if vehicle_classes:
        from vehicle_classes import load_tables
        class_tables = load_tables(day)

    def make_bridge(desired_time):
        n_bridge[0] += 1
        coupler = CalibCoupler(
            gt, dt=dt, fd=fd, lanes=lanes, mapping=config, hero_road=road, desired_time=desired_time,
            desired_s=initial_middle_s, visible_window=margin_s, ghost_window=0.0, step_length=0.1,
            seed=int(seed) * 1000 + n_bridge[0], gui=False, verbose=False, net_file=config["network"]["sumo_net"],
            network_meta_path=os.path.join(dataset, "network_meta.json"), additional_file=vtype_file,
            hero_policy=ReplayHeroPolicy(micro, road), label=f"calib_{os.getpid()}_{seed}_{n_bridge[0]}",
            # calib_params=params)
            # calib_params=params, vehicle_classes=class_tables,
            # class_seed=None if class_tables is None else int(seed) * 1000 + n_bridge[0])
            calib_params=params, vehicle_classes=class_tables,
            class_seed=None if class_tables is None else int(seed) * 1000 + n_bridge[0],
            # per-class types from the additional file; {} (not None) also keeps the engine
            # from overriding each spawned vehicle's minGap with the spawn gap
            class_params=class_params, class_vtypes=None if class_params is None else {},
            seed_spacing=seed_spacing, coupling=coupling)
        # b = I24MicroSimBridgeFull(sim=sim, road_id=road, initial_middle_s=initial_middle_s, margin_s=margin_s,
        #                           max_middle_s=max_middle_s, micro_coupler=coupler, bridge_callback_name="bridge_step")
        if ff is None:
            b = I24MicroSimBridgeFull(sim=sim, road_id=road, initial_middle_s=initial_middle_s, margin_s=margin_s,
                                      max_middle_s=max_middle_s, micro_coupler=coupler, bridge_callback_name="bridge_step")
        else:
            b = DataFluxBridge(sim=sim, road_id=road, initial_middle_s=initial_middle_s, margin_s=margin_s,
                               max_middle_s=max_middle_s, micro_coupler=coupler, bridge_callback_name="bridge_step",
                               face_flux=ff)
        sim.current_bridge = b
        return b

    # grid before the first bridge (was built after it): the data face fluxes need it
    grid = DataGrid(micro, road, t0, steps, dt)
    ff, DataFluxBridge = None, None
    if face_flux != "metanet":
        # ff = DataFaceFlux(grid, t0, dt, apply=face_flux == "data")
        ff = DataFaceFlux(grid, t0, dt, apply=face_flux == "data", micro=micro, road=road, trace=face_trace)
        DataFluxBridge = _data_flux_classes()
    # make_bridge(t0)
    sim.current_bridge = None
    try:
        make_bridge(t0)
    except Exception:
        pass   # nobody to ride at the start: the restart callback keeps trying each step
    # grid = DataGrid(micro, road, t0, steps, dt)
    scorer = SampleScorer(sim, road, rho_t, vel_t, times, grid, margin_s)
    # sim.register_poststep_callback(scorer, "calib_score")   (order broke after a bridge restart)
    sim.register_prestep_callback(scorer, "calib_score")

    def restart(current_time, resolution):
        b = sim.current_bridge
        if (b is None or not b.running) and current_time < t0 + duration_s - 60.0:
            try:
                make_bridge(current_time)
            except Exception:
                pass   # no recorded vehicle to ride right now: try again next step
    sim.register_poststep_callback(restart, "calib_restart")
    if on_sim is not None:
        on_sim(sim)
    try:
        for _ in range(steps):
            sim.step()
        scorer(sim.current_time, dt)     # the last step (pre-step callbacks score the one before)
    finally:
        b = sim.current_bridge
        if b is not None and b.running:
            b.destroy()
    if scorer.sim_vsteps == 0 and scorer.ds_n == 0:
        raise NoBubble("no recorded vehicle to ride in this period")
    parts = scorer.parts(dt)
    parts["diag"]["bubbles"] = n_bridge[0]
    if ff is not None:
        parts["diag"].update(ff.totals)
        parts["face_track"] = ff.track        # (sim_time, middle_s, hero id): DATA_FACE_LAG check
        if face_trace:
            parts["face_trace"] = ff.trace    # per step, per lane memories and vehicle counts
    return parts
