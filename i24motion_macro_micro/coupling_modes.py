"""Coupling modes: every place the micro coupler needs a macroscopic notion of spacing,
capacity or speed goes through one object, chosen by the macro model the bubble is coupled
to (2026-12-14).

* ``LWRCoupling`` -- first-order LWR with a triangular FD: the coupler's behaviour as it has
  always been. Spawn/seed gap 1/rho_j - mean vehicle length (the FD's jam spacing),
  transition region 1/rho_c (the FD's spacing at capacity), merge ports capped by the FD's
  supply, mainline speed limits raised to v_f, and -- without per-class vTypes -- each
  vehicle's minGap / maxSpeed / tau set from the FD. Consistent with the LWR fluid.
* ``METANETCoupling`` -- second-order METANET: there is no triangular FD to be consistent
  with, so nothing comes from one. Spawn/seed gap is the smallest class s0 (the vType
  minGap; mid-run spawning in the calibration already did this; gap_rule="class" for
  each vehicle's own), the transition region is 1/rho_crit of the METANET cell on that
  side (region_rule="local" for 1 / its current per-lane density), merge ports are not
  capped (SUMO's own room check at insertion is the supply), mainline speed limits are
  left alone (the drivers' desired speeds govern), and vehicles keep their vType values.

Why: the canonical triangular FD (fd_params.py: v_f 140 km/h, rho_j 40 veh/km/lane,
capacity 711 veh/h/lane, rho_c 5.1 veh/km) reached the METANET-coupled demo and
calibration through the coupler: a 19.71 m spawn/seed gap (the calibration's seed kept
40-74% of the data's vehicles at each bubble start), a 711 veh/h/lane cap on every on-ramp
merge, and 140 km/h lane limits.

Hooks (``coupler.coupling``; None = everything as before, so existing callers are unchanged):
  i24_micro_coupler_base.py   __init__: min_spawn_distance <- spawn_gap (before seeding);
                              transition_region() and spawn_gap_for(cls) delegate
  i24_sumo_coupler_full.py    I24SumoCouplerFull(coupling=...); class-aware spawn gap,
                              merge_port_supply, connect_to_host lane raise, per-vehicle FD values
  i24_micro_bridge_full.py    check_against(sim.macro_model) when the coupler is attached
(the 1-mile engine, i24_motion_sumo_coupled.py, is left as it is.) The coupler takes
``coupling="lwr" | "metanet"`` explicitly at construction: it seeds in its __init__, before
the bridge (and so the macro model) is attached.
"""
from __future__ import annotations

from typing import Dict, Optional


class CouplingMode:
    """Interface. ``coupler`` is the I24MicroCouplerBase-derived coupler asking."""
    name = "base"

    def __init__(self, fd):
        self.fd = fd

    def spawn_gap(self, coupler, vehicle_class: Optional[int] = None) -> float:
        """Clear road required behind a seeded or spawned vehicle (m)."""
        raise NotImplementedError

    def transition_region(self, coupler, lane_id: int, side: str) -> float:
        """Length of a lane's transition region at one face ("ahead" / "behind"), m."""
        raise NotImplementedError

    def merge_port_supply(self, coupler, port_id: str) -> Optional[float]:
        """Flow (veh/s) a merge port may take from the macro ramp; None = uncapped."""
        raise NotImplementedError

    def lane_speed_cap(self, coupler) -> Optional[float]:
        """Speed (m/s) the mainline lane limits are raised to at connection; None = leave."""
        raise NotImplementedError

    def fd_vehicle_overrides(self) -> bool:
        """Without per-class vTypes: set each vehicle's minGap / maxSpeed / tau from the FD."""
        raise NotImplementedError

    def check_against(self, macro_model) -> None:
        """Raise if this mode does not match the macro model the bubble is coupled to."""
        from simulation import METANETModel
        is_metanet = isinstance(macro_model, METANETModel)
        if is_metanet != (self.name == "metanet"):
            raise ValueError(f"coupling mode {self.name!r} with macro model {type(macro_model).__name__}")


class LWRCoupling(CouplingMode):
    """Everything from the triangular FD, as the coupler always did."""
    name = "lwr"

    def spawn_gap(self, coupler, vehicle_class=None):
        return (1.0 / self.fd.rho_j) - coupler.average_spawn_length

    def transition_region(self, coupler, lane_id, side):
        return 1.0 / self.fd.rho_c

    def merge_port_supply(self, coupler, port_id):
        if not (coupler.initialized and coupler.sumo_sim.started):
            return None
        rho = coupler.sumo_sim.ramp_tail_density(port_id)
        lanes = max(n for _, _, _, n in coupler.sumo_sim.road_edges[port_id])
        return float(self.fd.supply(rho)) * lanes

    def lane_speed_cap(self, coupler):
        return float(self.fd.v_f)

    def fd_vehicle_overrides(self):
        return True


class METANETCoupling(CouplingMode):
    """Nothing from a triangular FD. ``class_gaps``: s0 per I-24 class (the class vTypes'
    minGap); ``default_gap`` for a vehicle without a class (and as the spacing the
    transition region never goes below)."""
    name = "metanet"

    # Defaults chosen on 11-30 (21 samples, rs144 parameters, claude_debug_junk_folder/
    # coupling_ablation.py): with "class" gaps and "local" transition regions the aggregate
    # was 1.852 (sv 0.398) against 1.498 (sv 0.107) for "min" and "rho_crit"; each alone
    # 1.659 / 1.739. A class's s0 is only identified jointly with its T (midsize: 11.5 m with
    # T 0.6 s), so it is not the spacing vehicles arrive at; and the local 1/rho reaches the
    # whole window in free flow, placing arrivals deep inside the bubble.
    def __init__(self, fd=None, class_gaps: Optional[Dict[int, float]] = None, default_gap: float = 2.5,
                 gap_rule: str = "min", region_rule: str = "rho_crit"):
        super().__init__(fd)
        self.class_gaps = {int(k): float(v) for k, v in (class_gaps or {}).items()}
        self.default_gap = float(default_gap)
        if gap_rule not in ("min", "class") or region_rule not in ("rho_crit", "local"):
            raise ValueError(f"gap_rule min|class, region_rule rho_crit|local; got {gap_rule!r}, {region_rule!r}")
        self.gap_rule, self.region_rule = gap_rule, region_rule

    def spawn_gap(self, coupler, vehicle_class=None):
        # "class": the vehicle's class s0; "min" (default), or class not known yet: the
        # smallest, so a slot fits every class -- as flatten_class_params' spawn gap
        if self.gap_rule == "class" and vehicle_class is not None and int(vehicle_class) in self.class_gaps:
            return self.class_gaps[int(vehicle_class)]
        return min(self.class_gaps.values()) if self.class_gaps else self.default_gap

    def transition_region(self, coupler, lane_id, side):
        if self.region_rule == "rho_crit":
            # the spacing at METANET's critical density of the macro cell on that side
            # (the coupler's METANET rule before coupling modes); no neighbour: the bubble's
            # rear/front cell parameters' rho_crit via the model default
            model = coupler.bridge.sim.macro_model if coupler.bridge is not None else None
            if model is None:
                return float(coupler.visible_window)
            cell = coupler._neighbor_cell(lane_id, side)
            p = model.params_for(cell) if cell is not None else model.params
            return 1.0 / float(p.rho_crit) if float(p.rho_crit) > 0 else float(coupler.visible_window)
        slot = coupler.min_spawn_length + self.spawn_gap(coupler)
        window = float(coupler.visible_window)
        cell = coupler._neighbor_cell(lane_id, side) if coupler.bridge is not None else None
        if cell is None:
            return window
        # the active cell's density (mass / length) per lane, in METANET's convention
        rho_lane = coupler.bridge.sim.macro_model.params_for(cell).per_lane_density(float(cell.density))
        if rho_lane <= 1e-9:
            return window
        return min(max(1.0 / rho_lane, slot), window)

    def merge_port_supply(self, coupler, port_id):
        return None

    def lane_speed_cap(self, coupler):
        return None

    def fd_vehicle_overrides(self):
        return False


def make_coupling(mode: str, fd=None, class_params: Optional[Dict[int, Dict[str, float]]] = None,
                  default_gap: float = 2.5, **metanet_options) -> CouplingMode:
    """``mode`` "lwr" or "metanet"; ``class_params`` (per-class parameter sets with s0_m) give
    METANETCoupling its per-class gaps; ``metanet_options``: gap_rule, region_rule."""
    if mode == "lwr":
        if fd is None:
            raise ValueError("LWR coupling needs the triangular FD")
        return LWRCoupling(fd)
    if mode == "metanet":
        gaps = {int(k): float(p["s0_m"]) for k, p in (class_params or {}).items() if "s0_m" in p}
        return METANETCoupling(fd, class_gaps=gaps, default_gap=default_gap, **metanet_options)
    raise ValueError(f"coupling mode must be 'lwr' or 'metanet', got {mode!r}")
