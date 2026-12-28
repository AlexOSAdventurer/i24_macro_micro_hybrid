"""Micro bubble bridge for the full-corridor network: the bubble may cross ramp
junctions and auxiliary lanes.

``I24MicroSimBridge`` (i24_micro_bridge.py) masks lanes -1..-4 over the window
[middle - margin, middle + margin] and stays valid only where the window
touches no ramp junction or lane add/drop. This bridge keeps its interface
(same step/poststep split, flux memories per lane, ``update_vehicles``,
``anchor_speed``, ``destroy``) and adds:

* **Every lane present in the window is masked**, auxiliary lanes included.
  An auxiliary lane that starts or ends inside the window gets a segment
  pinned at that end (simulation.MaskedSegmentRef.pin_start/pin_end): no face,
  and it stays put while the window moves. All lane masks share one
  ``group_id``, so lane adds/drops inside the window are internal to the micro
  model (ActiveMeshBuilder.build).
* **A port per ramp junction near the window** (BankedPort, a
  simulation.MaskPort keyed by the ramp road id):
    - merge (on-ramp -> bubble): flow = min(ramp demand, port supply), banked
      in ``bank``; the coupler spawns ``floor(bank)`` vehicles onto the SUMO
      on-ramp and takes them off the bank (``take_merge_vehicles``). Port supply
      comes from the coupler (``merge_port_supply``); without one it is
      unlimited.
    - diverge (bubble -> off-ramp): the coupler credits each vehicle that
      leaves SUMO onto the off-ramp (``credit_exit``); the port pays the bank
      out into the ramp's first cell as fast as that cell's supply allows.
* **Exact mass bookkeeping when the mesh changes discontinuously**:
    - A lane segment that APPEARS (the window's front passing an auxiliary lane's
      start) covers macro mass the remapper would otherwise drop; it is booked
      to that lane's front memory as owed vehicles.
    - A lane segment that DISAPPEARS (the rear passing the lane's end, or the
      lane leaving the window) hands its outstanding memory (rear - front) back
      to the base cell it last covered.
    - A port that is dropped (junction out of range, or bridge destroyed)
      returns its bank, and any vehicles the coupler still has staged on the
      SUMO ramp, to the ramp road's end cell.

Conserved, per step (up to whole-vehicle spawn rounding):
    macro mass + micro vehicles + staged ramp vehicles
        + sum(rear memory) - sum(front memory) + sum(merge banks) + sum(diverge banks)
``ledger()`` returns the non-macro part for checking.
"""
from __future__ import annotations

from functools import partial
from typing import Dict, List, Optional, Tuple

# from simulation import I24MicroMask, MaskedSegmentRef, MaskPort, Simulation
from simulation import I24MicroMask, MaskedSegmentRef, MaskPort, METANETModel, Simulation


class BankedPort(MaskPort):
    """A ramp port whose flow is banked against the micro side (see module doc)."""

    def __init__(self, port_id: str, group_id: str, kind: str, junction_s: float, ramp_cells: List[Tuple[str, str]],
                 supply_fn=None):
        super().__init__(port_id, group_id, kind)
        self.junction_s = float(junction_s)
        # Macro cells of the ramp at the junction end (where a flushed bank goes).
        self.ramp_cells = list(ramp_cells)
        self.supply_fn = supply_fn
        self.bank = 0.0
        self.total = 0.0  # cumulative flow through the port (veh), for diagnostics

    def merge_flux(self, demand: float, sim_time: float, dt: float) -> float:
        cap = self.supply_fn(self.port_id) if self.supply_fn is not None else None
        q = max(0.0, float(demand)) if cap is None else max(0.0, min(float(demand), float(cap)))
        self.bank += q * dt
        self.total += q * dt
        return q

    def diverge_flux(self, supply: float, sim_time: float, dt: float) -> float:
        q = max(0.0, min(self.bank / dt, float(supply)))
        self.bank -= q * dt
        self.total += q * dt
        return q

    def take_merge_vehicles(self, n: int) -> None:
        self.bank -= n

    def credit_exit(self, n: int = 1) -> None:
        self.bank += n


class I24MicroSimBridgeFull:
    def __init__(
        self,
        sim: Simulation,
        road_id: str,
        initial_middle_s: float,
        max_middle_s: float,
        margin_s: float,
        micro_coupler=None,
        bridge_callback_name=None,
        port_margin_s: Optional[float] = None,
        lanes: Optional[List[int]] = None,  # accepted for I24MicroSimBridge compatibility; lanes come from the network
    ) -> None:
        self.sim = sim
        self.road_id = str(road_id)
        self.middle_s = float(initial_middle_s)
        self.max_middle_s = float(max_middle_s)
        self.margin_s = float(margin_s)
        self.running = True
        self.initialized = False
        self.anchor_speed = 0.0
        self.group_id = f"micro_bubble_{self.road_id}_{bridge_callback_name}"
        # Ports are registered when their junction is within the window plus this
        # margin (default: one base cell), so a junction a sliver outside the
        # window is still covered if the mesh merges that sliver into the mask.
        self.port_margin_s = float(port_margin_s) if port_margin_s is not None else float(sim.min_cell_length)

        road = sim.network.roads[self.road_id]
        self.all_lanes = sorted(road.lane_data, reverse=True)  # -1, -2, ...
        self.lane_extents: Dict[int, List[Tuple[float, float]]] = {
            lane: self._extents(road, lane) for lane in self.all_lanes
        }
        self.junctions = self._find_junctions()

        self.flow_memory_rear: Dict[int, float] = {}
        self.flow_memory_front: Dict[int, float] = {}
        self.flow_total_rear: Dict[int, float] = {}
        self.flow_total_front: Dict[int, float] = {}
        self.segments: Dict[int, MaskedSegmentRef] = {}  # lane -> segment masked this step
        self.ports: Dict[str, BankedPort] = {}
        self.vehicles = {}
        self.lanes = [lane for lane in self.all_lanes if self._segment_for(lane, self.middle_s) is not None]
        for lane in self.lanes:
            self._reset_memory(lane)

        self.bridge_callback_name = bridge_callback_name
        sim.register_step_callback(partial(I24MicroSimBridgeFull._step, self), bridge_callback_name)
        sim.register_poststep_callback(partial(I24MicroSimBridgeFull._poststep, self), bridge_callback_name)
        self.micro_coupler = micro_coupler
        if micro_coupler is not None:
            micro_coupler.bridge = self
            # a coupling mode (coupling_modes.py) must match the macro model: LWR coupling
            # on METANET (or the reverse) raises here instead of running silently
            coupling = getattr(micro_coupler, "coupling", None)
            if coupling is not None:
                coupling.check_against(sim.macro_model)

    # ------------------------------------------------------------------ #
    # Network geometry
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extents(road, lane) -> List[Tuple[float, float]]:
        """Contiguous, connected runs of a lane's cells: [(start_s, end_s)]."""
        runs: List[Tuple[float, float]] = []
        prev = None
        for c in road.cells_for_lane(lane):
            linked = prev is not None and abs(prev.end_s - c.start_s) < 1e-6 and (
                (c.road_id, c.cell_id) in {tuple(x) for x in prev.outflow_connections}
                or (not prev.outflow_connections and not c.inflow_connections))
            if linked:
                runs[-1] = (runs[-1][0], float(c.end_s))
            else:
                runs.append((float(c.start_s), float(c.end_s)))
            prev = c
        return runs

    def _find_junctions(self) -> Dict[str, Dict]:
        """Ramp road id -> {kind, s, ramp_cells} for every ramp attached to this road."""
        net = self.sim.network
        out: Dict[str, Dict] = {}
        for c in net.roads[self.road_id].cells.values():
            for rid, cid in c.outflow_connections:
                if rid != self.road_id:
                    j = out.setdefault(rid, {"kind": "diverge", "s": float(c.end_s), "ramp_cells": set()})
                    j["ramp_cells"].add((rid, cid))
            for rid, cid in c.inflow_connections:
                if rid != self.road_id:
                    j = out.setdefault(rid, {"kind": "merge", "s": float(c.start_s), "ramp_cells": set()})
                    j["ramp_cells"].add((rid, cid))
        for j in out.values():
            j["ramp_cells"] = sorted(j["ramp_cells"])
        return out

    def _segment_for(self, lane: int, middle: float) -> Optional[MaskedSegmentRef]:
        """The part of a lane inside the window, if any. Any positive overlap
        counts: an auxiliary lane must be masked from the moment the window
        covers its add/drop junction, or that link would join a masked lane to an
        unmasked one. (move_active_masks keeps a shrinking segment from
        collapsing against its pinned end within a step.)"""
        rear, front = middle - self.margin_s, middle + self.margin_s
        found = None
        for a, b in self.lane_extents[lane]:
            lo, hi = max(a, rear), min(b, front)
            if hi - lo <= 1e-9:
                continue
            if found is not None:
                raise NotImplementedError(
                    f"lane {lane} of road {self.road_id} has two separate segments inside the bubble "
                    f"[{rear:.0f}, {front:.0f}]; one mask per lane is supported")
            found = MaskedSegmentRef(self.road_id, lane, lo, hi, pin_start=a > rear + 1e-9, pin_end=b < front - 1e-9)
        return found

    # ------------------------------------------------------------------ #
    # Bookkeeping helpers
    # ------------------------------------------------------------------ #
    def _reset_memory(self, lane: int) -> None:
        self.flow_memory_rear[lane] = 0.0
        self.flow_memory_front[lane] = 0.0
        self.flow_total_rear[lane] = 0.0
        self.flow_total_front[lane] = 0.0

    def _macro_mass_in(self, lane: int, lo: float, hi: float) -> float:
        """Macro mass the remapper currently assigns to [lo, hi] of a lane."""
        total = 0.0
        for c in self.sim.network.roads[self.road_id].cells_for_lane(lane):
            ov = min(hi, c.end_s) - max(lo, c.start_s)
            if ov <= 0.0:
                continue
            L = c.macro_length if c.macro_length is not None else c.length
            total += (c.mass / L) * ov if L > 1e-12 else 0.0
        return total

    def _return_to_cell(self, road_id: str, cell_id: str, mass: float) -> None:
        """Add mass to a base cell whose mask has just gone, and mark its macro
        mass as covering the whole cell again. The strip the mask left holds
        nothing on the macro side (its vehicles came back through the memory
        being returned here), so the existing macro mass is NOT re-spread over
        it: that would create mass."""
        cell = self.sim.network.get_cell(road_id, cell_id)
        new_mass = cell.mass + mass
        if new_mass < 0.0:
            print(f"WARNING: bridge {self.group_id}: returning {mass:.3f} veh to {cell_id} would make it negative "
                  f"({new_mass:.3f}); clamped to 0")
            new_mass = 0.0
        cell.mass = new_mass
        cell.macro_length = None

    def _cell_at(self, lane: int, s: float, side: str) -> Optional[Tuple[str, str]]:
        cells = self.sim.network.roads[self.road_id].cells_for_lane(lane)
        for c in cells:
            if (c.start_s <= s < c.end_s) if side == "after" else (c.start_s < s <= c.end_s):
                return c.road_id, c.cell_id
        return (cells[-1].road_id, cells[-1].cell_id) if cells else None

    def _flush_port(self, port: BankedPort) -> None:
        staged = 0
        flush = getattr(self.micro_coupler, "flush_port", None)
        if flush is not None:
            staged = int(flush(port.port_id))  # removes staged SUMO vehicles, returns how many
        amount = port.bank + staged
        if abs(amount) > 0.0 and port.ramp_cells:
            share = amount / len(port.ramp_cells)
            for rid, cid in port.ramp_cells:
                self._return_to_cell(rid, cid, share)
        port.bank = 0.0
        self.sim.mask_ports.pop(port.port_id, None)

    def ledger(self) -> float:
        """Non-macro part of the conserved total (see module doc), excluding micro
        vehicles and staged ramp vehicles, which the coupler owns."""
        return (sum(self.flow_memory_rear.values()) - sum(self.flow_memory_front.values())
                + sum(p.bank for p in self.ports.values()))

    def _mask_id(self, lane: int) -> str:
        return f"{self.group_id}_lane{lane}"

    # ------------------------------------------------------------------ #
    # Simulation callbacks
    # ------------------------------------------------------------------ #
    def _step(self, sim_time: float, dt: float) -> None:
        if not self.running:
            return
        if self.micro_coupler is not None:
            self.middle_s = self.micro_coupler.step()
        self.initialized = True
        if self.middle_s >= self.max_middle_s:
            self.destroy()
            return

        rear, front = self.middle_s - self.margin_s, self.middle_s + self.margin_s
        new_segments = {lane: seg for lane in self.all_lanes
                        if (seg := self._segment_for(lane, self.middle_s)) is not None}

        # Lanes leaving the bubble. By now their vehicles have changed into another
        # lane or exited inside the micro model, so the lane's memory imbalance is
        # the micro side's: it moves to the nearest lane still masked, as a vehicle
        # crossing lanes inside the bubble would (per-lane memories need not
        # balance, only their total). Only with no masked lane left does it go
        # back to the macro side.
        for lane in [l for l in self.segments if l not in new_segments]:
            old = self.segments[lane]
            target = min(new_segments, key=lambda l: (abs(l - lane), l)) if new_segments else None
            if target is not None:
                if target not in self.flow_memory_rear:
                    self._reset_memory(target)
                for d in (self.flow_memory_rear, self.flow_memory_front, self.flow_total_rear, self.flow_total_front):
                    d[target] = d.get(target, 0.0) + d.get(lane, 0.0)
            else:
                outstanding = self.flow_memory_rear[lane] - self.flow_memory_front[lane]
                where = self._cell_at(lane, old.end_s if old.pin_end else old.start_s,
                                      "before" if old.pin_end else "after")
                if where is not None and outstanding != 0.0:
                    self._return_to_cell(*where, outstanding)
            # Before: always back to the macro cell the lane last covered, which
            # clamped (creating mass) when the imbalance was a debt that cell
            # could not cover.
            # outstanding = self.flow_memory_rear[lane] - self.flow_memory_front[lane]
            # where = self._cell_at(lane, old.end_s if old.pin_end else old.start_s, "before" if old.pin_end else "after")
            # if where is not None and outstanding != 0.0:
            #     self._return_to_cell(*where, outstanding)
            del self.sim.masking_cells[self._mask_id(lane)]
            for d in (self.flow_memory_rear, self.flow_memory_front, self.flow_total_rear, self.flow_total_front):
                d.pop(lane, None)

        # Lanes entering the bubble after it started: the macro mass now under the
        # new segment is dropped by the remapper, so the micro side owes it. (On
        # the first step the coupler seeds the whole window from data instead, as
        # with I24MicroSimBridge.)
        first_step = not self.segments
        for lane, seg in new_segments.items():
            if lane in self.segments:
                continue
            self._reset_memory(lane)
            if not first_step:
                self.flow_memory_front[lane] -= self._macro_mass_in(lane, seg.start_s, seg.end_s)

        new_lanes = {lane for lane in new_segments if lane not in self.segments}  # incl. every lane on the first step
        self.segments = new_segments
        self.lanes = sorted(new_segments, reverse=True)
        # METANET coupling: each lane's vehicles one step ago, (absolute s, speed), for
        # the masks' Edie face states (I24MicroMask.edie_state). The LWR path never
        # reads them.
        prev_states = getattr(self, "_prev_vehicle_states", {})
        offset = self.middle_s - self.margin_s
        # ... and the speed the bubble actually moved at since the last rebuild, the
        # face speed the METANET face fluxes use (the mesh applies exactly this move
        # this step; anchor_speed, the hero's instantaneous speed, differs from it
        # while the hero accelerates). See I24MicroMask.metanet_face_speed.
        prev_mid = getattr(self, "_prev_middle_s", None)
        face_speed = None if prev_mid is None else (self.middle_s - prev_mid) / float(dt)
        self._prev_middle_s = self.middle_s
        new_prev_states: Dict[int, Dict[str, Tuple[float, float]]] = {}
        for lane, seg in new_segments.items():
            mask = I24MicroMask(
                mask_id=self._mask_id(lane),
                network=self.sim.network,
                road_id=self.road_id,
                lane=lane,
                middle_s=self.middle_s,
                margin_s=self.margin_s,
                anchor_speed=self.anchor_speed,
                rear_flux_memory=self.flow_memory_rear[lane],
                front_flux_memory=self.flow_memory_front[lane],
                rear_flux_total=self.flow_total_rear[lane],
                front_flux_total=self.flow_total_front[lane],
                group_id=self.group_id,
                segment=seg,
            )
            mask.vehicles = {k: v for k, v in self.vehicles.items() if v.lane == lane}
            mask.prev_vehicle_states = prev_states.get(lane)
            mask.face_speed = face_speed
            # METANET coupling: the remap's mask-jump booking skips a lane mask on the
            # step it appears (its macro mass is booked above or seeded from data).
            mask.coupling_new = lane in new_lanes
            new_prev_states[lane] = {k: (float(v.s) + offset, float(v.s_dt)) for k, v in mask.vehicles.items()}
            self.sim.masking_cells[self._mask_id(lane)] = mask
        self._prev_vehicle_states = new_prev_states

        # Ports for ramp junctions within reach of the window.
        supply_fn = getattr(self.micro_coupler, "merge_port_supply", None)
        for rid, j in self.junctions.items():
            near = rear - self.port_margin_s <= j["s"] <= front + self.port_margin_s
            if near and rid not in self.ports:
                port = BankedPort(rid, self.group_id, j["kind"], j["s"], j["ramp_cells"],
                                  supply_fn=supply_fn if j["kind"] == "merge" else None)
                self.ports[rid] = port
                self.sim.mask_ports[rid] = port
            elif not near and rid in self.ports:
                self._flush_port(self.ports.pop(rid))

    def _poststep(self, sim_time: float, dt: float) -> None:
        # Not before this bridge's first step: a bridge created inside another
        # poststep callback (sim_demo's 600 s restart) registers under the same
        # key, so Simulation.step() can call it in that same step, before its
        # coupler (and SUMO connection) exists.
        # if not self.running:
        if not self.running or not self.initialized:
            return
        for lane in self.segments:
            mask = self.sim.masking_cells[self._mask_id(lane)]
            self.flow_memory_rear[lane] = mask.rear_flux_memory
            self.flow_memory_front[lane] = mask.front_flux_memory
            self.flow_total_rear[lane] = mask.rear_flux_total
            self.flow_total_front[lane] = mask.front_flux_total
        poststep = getattr(self.micro_coupler, "poststep", None)
        if poststep is not None:
            poststep()

    def update_vehicles(self, vehicles) -> None:
        self.vehicles = vehicles

    def _edie_handback(self, masks: Dict[int, "I24MicroMask"]) -> Dict[Tuple[str, str], Tuple[float, float]]:
        """METANET hand-back at destroy: per base cell under the bubble, (mass, speed) of its bubble part.

        Each covered piece [s0, s1] of a base cell gets the bubble's Edie density over that piece in the
        last step (I24MicroMask.edie_state), instead of the lane's average (mask_mass, which spreads the
        lane's vehicles evenly over the whole bubble). Per lane the pieces are rescaled so they sum to the
        lane's mask_mass exactly -- the total the uniform hand-back returned, which also carries the last
        step's face flow (see double_counted in destroy) -- so conservation and the memory bookkeeping are
        unchanged; only where the mass goes moves. No Edie mass at all (no vehicle in the last step) but
        mask_mass to return: spread by length, as before. Speed: the pieces' Edie speed, mass-weighted;
        a cell no vehicle crossed takes the equilibrium speed at its handed-back density."""
        sim = self.sim
        active = getattr(sim, "active", None)
        if active is None:
            return {}
        dt = float(sim.time_resolution)
        model = sim.macro_model
        out: Dict[Tuple[str, str], Tuple[float, float]] = {}
        for lane, mask in masks.items():
            pieces = [seg for ac in active.active_cells.values()
                      if ac.kind == "mask" and ac.mask_id == mask.mask_id for seg in ac.base_segments]
            if not pieces:
                continue
            target = sum(float(sim.network.get_cell(*bk).mask_mass) for bk in {seg[0] for seg in pieces})
            edie = []
            for (bk, s0, s1) in pieces:
                rho, v = mask.edie_state(s0, s1, dt)
                edie.append((bk, s1 - s0, max(float(rho), 0.0) * (s1 - s0), v))
            total_edie = sum(m for _, _, m, _ in edie)
            total_len = sum(L for _, L, _, _ in edie)
            per_cell: Dict[Tuple[str, str], List[float]] = {}   # base key -> [mass, mass*speed, mass with speed, length]
            for bk, L, m, v in edie:
                if total_edie > 1e-12:
                    m = m * target / total_edie
                else:
                    m = target * L / total_len if total_len > 1e-12 else 0.0
                acc = per_cell.setdefault(bk, [0.0, 0.0, 0.0, 0.0])
                acc[0] += m
                acc[3] += L
                if v is not None:
                    acc[1] += m * float(v)
                    acc[2] += m
            for bk, (m, mv, m_v, L) in per_cell.items():
                if m_v > 1e-12:
                    v = mv / m_v
                else:
                    p = model.per_cell_params.get(bk, model.params) if model.per_cell_params else model.params
                    v = p.equilibrium_speed(m / L if L > 1e-12 else 0.0)
                out[bk] = (m, float(v))
        return out

    def destroy(self) -> None:
        if not self.running:
            return
        self.running = False
        # The masks' last-step face flow, already in the flux memories flushed
        # below but also in the mask_mass handed back below (a mask active cell's
        # mass after the fluid step is its vehicles plus that step's face flux).
        double_counted = {}
        popped = {}
        for lane in list(self.segments):
            mask = self.sim.masking_cells.pop(self._mask_id(lane), None)
            if mask is not None:
                double_counted[lane] = float(mask.rear_flow + mask.front_flow)
                popped[lane] = mask
        for port in list(self.ports.values()):
            self._flush_port(port)
        self.ports.clear()
        # METANET: where the bubble's vehicles were and how fast they went, per base cell
        # (_edie_handback); LWR keeps the uniform mask_mass below (it has no speed state).
        handback = self._edie_handback(popped) if isinstance(self.sim.macro_model, METANETModel) else {}
        # As I24MicroSimBridge.destroy: the mask mass goes back to the base cells,
        # whose mass then covers the whole cell again.
        for road_id, cell_id in self.sim.network.all_cell_keys():
            cell = self.sim.network.get_cell(road_id, cell_id)
            # cell.mass += cell.mask_mass
            hb = handback.get((road_id, cell_id))
            if hb is None:
                cell.mass += cell.mask_mass
            else:
                m_bubble, v_bubble = hb
                m_macro = max(float(cell.mass), 0.0)   # a partly covered cell's macro part (0 when wholly covered)
                if m_macro > 1e-12 and cell.velocity is not None and m_macro + m_bubble > 1e-12:
                    cell.velocity = (float(cell.velocity) * m_macro + v_bubble * m_bubble) / (m_macro + m_bubble)
                else:
                    cell.velocity = v_bubble
                cell.mass += m_bubble
            cell.mask_mass = 0
            cell.macro_length = None
        # Unlike I24MicroSimBridge, the outstanding lane flux memories are handed
        # back too. A memory is often a debt (macro already received mass a
        # vehicle has not yet delivered), so it is shared over the cells the
        # bubble just handed its vehicles back to, in proportion to their mass,
        # rather than charged to one cell outside the bubble.
        road = self.sim.network.roads[self.road_id]
        for lane, seg in self.segments.items():
            amount = (self.flow_memory_rear.get(lane, 0.0) - double_counted.get(lane, 0.0)
                      - self.flow_memory_front.get(lane, 0.0))
            if amount == 0.0:
                continue
            cells = [c for c in road.cells_for_lane(lane) if c.end_s > seg.start_s and c.start_s < seg.end_s]
            total = sum(max(c.mass, 0.0) for c in cells)
            if amount < 0.0 and total < -amount:
                print(f"WARNING: bridge {self.group_id}: lane {lane} owes {-amount:.3f} veh but its cells hold "
                      f"{total:.3f}; the shortfall is dropped")
            if cells and total > 1e-12:
                scale = max(-1.0, amount / total)
                for c in cells:
                    c.mass = max(c.mass, 0.0) * (1.0 + scale)
            elif cells:
                cells[0].mass += max(amount, 0.0)
        # Before: rear memory to the cell behind the bubble, front memory to the
        # cell ahead; a debt larger than that one cell clamped (creating mass).
        # for lane, seg in self.segments.items():
        #     for s, side, amount in ((seg.start_s, "after",
        #                              self.flow_memory_rear.get(lane, 0.0) - double_counted.get(lane, 0.0)),
        #                             (seg.end_s, "before", -self.flow_memory_front.get(lane, 0.0))):
        #         where = self._cell_at(lane, s, side)
        #         if where is not None and amount != 0.0:
        #             self._return_to_cell(*where, amount)
        self.segments = {}
        self.sim.unregister_step_callback(self.bridge_callback_name)
        self.sim.unregister_poststep_callback(self.bridge_callback_name)
        if self.micro_coupler is not None:
            self.micro_coupler.destroy()
