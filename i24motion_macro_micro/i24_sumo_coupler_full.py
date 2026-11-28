"""SUMO coupler for the full-corridor network (sumo/full, simulation_dataset_full).

``I24SumoCoupler`` assumes the 1-mile map: road N is the single SUMO edge
"-N", SUMO lane position equals s, and every road has one lane count. On the
full corridor a mainline road is a chain of SUMO edges (with junction-internal
lanes between them) whose lane counts change at auxiliary lanes. This module
adds that mapping layer and otherwise reuses the existing coupler and engine:

* road s <-> (SUMO edge, lane position): from the per-edge s ranges in the
  fluid network's sidecar (``network_meta.json``, ``roads[road]["sumo_edges"]``).
  Within an edge, s is scaled to each lane's own length, since s runs along the
  median border and outer lanes on a curve are slightly longer or shorter.
  A position inside a junction maps to the start of the next edge.
* Lane index <-> lane id per EDGE: ``sumo_index = n_lanes(edge) + lane_id``, so
  lane -1 is always the leftmost lane and an auxiliary lane appears as -5.
* One route per mainline edge, running from that edge to the downstream cut, so
  a vehicle can be inserted on whichever edge its s falls in.

With ``I24MicroSimBridgeFull`` (i24_micro_bridge_full.py) the bubble may also
cross ramp junctions and auxiliary lanes:

* **Auxiliary lanes are coupled.** The coupler's lanes are every lane of the
  hero road (pass ``lanes=[-1, ..., -5]``). Spawns at the bubble's rear/front
  happen only in lanes whose mask has a face there: an auxiliary lane that
  starts (ends) inside the bubble gets no rear (front) spawns.
* **Exits.** Every vehicle put into SUMO draws, from a generator seeded by
  (run seed, vehicle id), whether it takes each off-ramp ahead of it with that
  ramp's ``exit_probability`` (network.json, off-ramp cells). Only ramps it can
  still reach count: at least ``exit_min_distance_m`` plus
  ``exit_per_lane_change_m`` per lane it must cross. Exiting vehicles get a
  route onto the ramp (traci ``simulation.findRoute``) and SUMO's strategic
  lane changing does the rest; one that can no longer make it within
  ``exit_abandon_m`` of the gore is sent on along the mainline instead of
  stopping. A vehicle that drives onto an off-ramp is removed and credited to
  that ramp's port (``BankedPort.credit_exit``), not to its lane's front memory.
* **Merges.** Each merge port's bank is paid out as vehicles inserted on the
  SUMO on-ramp ``merge_spawn_back_m`` before the junction, when there is room
  on the ramp lane. The port's supply (how fast the macro ramp may feed the
  bank) is the FD supply at the density of vehicles on the last
  ``merge_supply_window_m`` of the SUMO ramp, so a queued merge backs the macro
  ramp up. Until such a vehicle reaches the mainline it is "staged": not in
  any mask, counted by ``staged_count``; when its port is dropped the bridge
  removes it and returns it to the macro ramp (``flush_port``).

Without a full bridge (``bridge.segments``/``bridge.ports`` absent) everything
falls back to the old behaviour: fixed lanes, no exits, no ports.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from i24_motion_sumo_coupled import I24MotionSumoSimulationCoupled
from i24_sumo_coupler import I24SumoCoupler


class I24MotionSumoSimulationCoupledFull(I24MotionSumoSimulationCoupled):
    """Engine wrapper whose roads are SUMO edge chains (full-corridor map)."""

    # Exit routing (see module doc).
    exit_min_distance_m = 50.0
    exit_per_lane_change_m = 75.0
    exit_abandon_m = 30.0
    # Merge staging (see module doc).
    merge_spawn_back_m = 60.0
    merge_supply_window_m = 100.0

    def __init__(self, *args, network_meta_path: str, **kwargs):
        super().__init__(*args, **kwargs)
        with open(network_meta_path) as h:
            side = json.load(h)
        self.side_roads: Dict[str, dict] = side["roads"]
        # road -> [(edge, s_start, s_end, lanes)], upstream to downstream
        self.road_edges: Dict[str, List[Tuple[str, float, float, int]]] = {
            rid: [(e["edge"], float(e["s_start"]), float(e["s_end"]), int(e["lanes"])) for e in r["sumo_edges"]]
            for rid, r in side["roads"].items()
        }
        self.edge_info: Dict[str, Tuple[str, float, float, int]] = {
            e: (rid, s0, s1, n) for rid, edges in self.road_edges.items() for (e, s0, s1, n) in edges
        }
        self._lane_length: Dict[str, float] = {}
        # cosim id -> tracking record, for vehicles inserted on an on-ramp that
        # have not reached the hero road yet (see module doc, "Merges").
        self.staged: Dict[int, dict] = {}
        self.staged_spawned = 0          # diagnostics: on-ramp insertions attempted
        self.staged_merged = 0           # ... that reached the mainline
        self.staged_failures: Dict[str, int] = {}
        self._exit_route_ids: Dict[Tuple[str, str], str] = {}
        self._ramp_info: Optional[Dict[str, dict]] = None

    def _staged_fail(self, reason: str) -> None:
        self.staged_failures[reason] = self.staged_failures.get(reason, 0) + 1

    # ---------------- edge-chain geometry ---------------- #
    def _edge_for_s(self, road_id, s: float) -> Tuple[str, float, float, int]:
        edges = self.road_edges[str(road_id)]
        for edge in edges:
            if s < edge[2]:
                return edge  # inside it, or in the junction just before it
        return edges[-1]

    def _lane_len(self, lane_id: str) -> float:
        if lane_id not in self._lane_length:
            self._lane_length[lane_id] = float(self.conn.lane.getLength(lane_id))
        return self._lane_length[lane_id]

    def s_to_edge_pos(self, road_id, s: float, lane_id: int) -> Tuple[str, int, float]:
        """road s (front bumper) -> (SUMO edge, lane index, lane position)."""
        edge, s0, s1, n = self._edge_for_s(road_id, s)
        index = n + int(lane_id)
        if not (0 <= index < n):
            index = min(max(index, 0), n - 1)  # lane absent on this edge: nearest one
        length = self._lane_len(f"{edge}_{index}")
        frac = (s - s0) / max(s1 - s0, 1e-9)
        pos = min(max(frac, 0.0), 1.0) * length
        return edge, index, min(max(pos, 0.1), length - 0.1)

    def edge_pos_to_s(self, edge: str, index: int, pos: float) -> Optional[Tuple[str, float, int]]:
        """(SUMO edge, lane index, lane position) -> (road, s, lane id), or None off the network's roads."""
        info = self.edge_info.get(edge)
        if info is None:
            return None
        rid, s0, s1, n = info
        length = self._lane_len(f"{edge}_{int(index)}")
        return rid, s0 + (pos / max(length, 1e-9)) * (s1 - s0), int(index) - n

    # ---------------- identifiers (hero road, current edge) ---------------- #
    def _hero_edge(self) -> str:
        if self.hero_state is not None:
            return self._edge_for_s(self.coupler.hero_road, float(self.hero_state["last_s"]))[0]
        return self.road_edges[str(self.coupler.hero_road)][0][0]

    def lane_index(self, road_id, lane_id) -> int:
        n = self.edge_info[self._hero_edge()][3]
        return n + int(lane_id)

    def lane_id(self, road_id, lane_id) -> str:
        return f"{self._hero_edge()}_{self.lane_index(road_id, lane_id)}"

    # ---------------- speed limits ---------------- #
    def connect_to_host(self):
        """Start SUMO, then lift its speed ceilings to the FD's v_f where needed.

        Macro-injected vehicles depart at V(rho) from the network's FD, up to
        v_f. SUMO refuses a departSpeed above the vehicle type's maxSpeed (30.02
        m/s in i24_corridor_coupled.add.xml, shared with the 1-mile runs, so it
        is changed here over TraCI rather than in the file), and the mainline
        lanes (31.29 m/s) would cap the desired speed below v_f. Both are only
        ever raised, so an FD with v_f below them (25.02 m/s, the previous
        canonical one) leaves the run exactly as it was.
        """
        super().connect_to_host()
        v_f = float(self.coupler.fd.v_f)
        type_max = float(self.conn.vehicletype.getMaxSpeed(self.vehicle_type))
        # speedFactor is drawn up to 1.2 (normc(1.0, 0.1, 0.8, 1.2)); the type's
        # maxSpeed must not clip a fast driver below what the lane then allows.
        if 1.2 * v_f > type_max:
            self.conn.vehicletype.setMaxSpeed(self.vehicle_type, 1.2 * v_f)
            print(f"SUMO: vType {self.vehicle_type} maxSpeed {type_max:.2f} -> {1.2 * v_f:.2f} m/s (1.2 x FD v_f)")
        raised = 0
        for rid, edges in self.road_edges.items():
            if self.mapping.get(rid, {}).get("kind") != "mainline":
                continue  # ramps keep their own limits; merges insert with departSpeed="max"
            for edge, _s0, _s1, n in edges:
                for index in range(n):
                    lane = f"{edge}_{index}"
                    if float(self.conn.lane.getMaxSpeed(lane)) < v_f:
                        self.conn.lane.setMaxSpeed(lane, v_f)
                        raised += 1
        if raised:
            self._lane_max_speed.clear()
            print(f"SUMO: raised {raised} mainline lanes' speed limit to FD v_f {v_f:.2f} m/s")

    # ---------------- routes ---------------- #
    def _register_routes(self):
        for rid, edges in self.road_edges.items():
            chain = [e[0] for e in edges]
            for k, edge in enumerate(chain):
                route_id = f"route_{edge}"
                self.conn.route.add(route_id, chain[k:])
                self.route_ids[edge] = route_id

    def _mainline_end_edge(self) -> str:
        return self.road_edges[str(self.coupler.hero_road)][-1][0]

    def _route_to(self, from_edge: str, ramp_id: Optional[str]) -> Optional[str]:
        """Route id from an edge to the mainline's end (ramp_id None) or to the far
        end of an off-ramp. Mainline routes are pre-registered; exit routes are
        found once with simulation.findRoute and cached."""
        if ramp_id is None:
            # The pre-registered route of an edge runs to the end of ITS OWN road,
            # so it only serves edges of the hero road: from an on-ramp it would end
            # at the merge and the vehicle would arrive (vanish) there.
            info = self.edge_info.get(from_edge)
            if from_edge in self.route_ids and info is not None and info[0] == str(self.coupler.hero_road):
                return self.route_ids[from_edge]
            to_edge = self._mainline_end_edge()
        else:
            to_edge = self.road_edges[ramp_id][-1][0]
        key = (from_edge, ramp_id or "")
        if key in self._exit_route_ids:
            return self._exit_route_ids[key]
        try:
            edges = list(self.conn.simulation.findRoute(from_edge, to_edge).edges)
        except Exception as exc:
            print(f"WARNING: no route {from_edge} -> {to_edge}: {exc}")
            return None
        if not edges:
            return None
        route_id = f"route_{from_edge}__{ramp_id or 'main'}"
        self.conn.route.add(route_id, edges)
        self._exit_route_ids[key] = route_id
        return route_id

    # ---------------- off-ramps: exit probability and reach ---------------- #
    def _ramps(self) -> Dict[str, dict]:
        """Off-ramps of the hero road: gore s, exit probability, the lanes that
        feed it. Built on first use (it needs the bridge's network)."""
        if self._ramp_info is not None:
            return self._ramp_info
        hero = str(self.coupler.hero_road)
        bridge = getattr(self.coupler, "bridge", None)
        network = bridge.sim.network if bridge is not None else None
        info = {}
        for rid, r in self.side_roads.items():
            if r.get("kind") != "off_ramp" or str(r.get("mainline_road")) != hero or "boundary" in r:
                continue
            beta, lanes = None, set()
            if network is not None:
                values = [c.exit_probability for c in network.roads[rid].cells.values()
                          if c.exit_probability is not None]
                beta = values[0] if values else None
                for c in network.roads[hero].cells.values():
                    if any(t[0] == rid for t in c.outflow_connections):
                        lanes.add(int(c.lane))
            info[rid] = {"s": float(r["mainline_s"]), "beta": beta, "lanes": lanes}
        self._ramp_info = dict(sorted(info.items(), key=lambda kv: kv[1]["s"]))
        return self._ramp_info

    def _draw_exit(self, cosim_id, s_front: float, lane: int) -> Optional[str]:
        """Which off-ramp this vehicle takes, if any (see module doc)."""
        rng = np.random.default_rng((self._noise_seed or 0, int(cosim_id), 0xE217))
        for rid, r in self._ramps().items():
            if r["beta"] is None or not r["lanes"]:
                continue
            exit_lane = max(abs(l) for l in r["lanes"])
            needed = self.exit_min_distance_m + self.exit_per_lane_change_m * max(0, exit_lane - abs(int(lane)))
            if r["s"] - s_front < needed:
                continue
            if rng.random() < float(r["beta"]):
                return rid
        return None

    # ---------------- spawning ---------------- #
    def spawn_vehicle_from_co_sim(self, cosim_data) -> Optional[str]:
        road_id = str(cosim_data["road_id"])
        if road_id not in self.road_edges:
            print(f"WARNING: road {road_id} is not in the network; cannot spawn {cosim_data['id']}")
            return None
        veh_id = self.vehicle_id(cosim_data["id"])
        length = max(float(cosim_data["length"]), self.min_vehicle_length)
        width = max(float(cosim_data["width"]), self.min_vehicle_width)
        speed = max(0.0, float(cosim_data["velocity"]))
        # cosim s is the rear bumper; SUMO positions the front bumper.
        s_front = float(cosim_data["s"]) + length
        edge, index, front_pos = self.s_to_edge_pos(road_id, s_front, cosim_data["lane_id"])
        lane = f"{edge}_{index}"
        hero = self.coupler.hero_state is not None and cosim_data["id"] == self.coupler.hero_state["id"]
        exit_ramp = None if hero else self._draw_exit(cosim_data["id"], s_front, int(cosim_data["lane_id"]))
        route_id = self._route_to(edge, exit_ramp) or self.route_ids[edge]
        if exit_ramp is not None and route_id == self.route_ids[edge]:
            exit_ramp = None  # no route onto the ramp from here
        try:
            self.conn.vehicle.add(veh_id, route_id, typeID=self.vehicle_type, depart="now",
                                  departLane=str(index), departPos=str(front_pos), departSpeed=str(speed))
        except Exception as exc:
            print(f"WARNING: SUMO rejected vehicle.add for {veh_id}: {exc}")
            return None
        self._configure_vehicle(veh_id, lane, front_pos, length, width, speed)
        self._pending_exit[veh_id] = exit_ramp
        return veh_id

    def _configure_vehicle(self, veh_id, lane, front_pos, length, width, speed, move=True, set_speed=True):
        try:
            self.conn.vehicle.setLength(veh_id, length)
            self.conn.vehicle.setWidth(veh_id, width)
            if move:
                self.conn.vehicle.moveTo(veh_id, lane, front_pos)
            if set_speed:
                self.conn.vehicle.setSpeed(veh_id, speed)
            self.conn.vehicle.setMinGap(veh_id, self.coupler.min_spawn_distance)
            self.conn.vehicle.setMaxSpeed(veh_id, self.coupler.fd.v_f)
            self.conn.vehicle.setAccel(veh_id, self.max_accel)
            self.conn.vehicle.setDecel(veh_id, self.max_decel)
            self.conn.vehicle.setTau(veh_id, 1.0 / (self.coupler.fd.w * self.coupler.fd.rho_j))
        except Exception as exc:
            print(f"WARNING: could not place {veh_id} at {lane}@{front_pos:.2f}: {exc}")
        self._vehicle_geometry[veh_id] = (length, width)

    @property
    def _pending_exit(self) -> Dict[str, Optional[str]]:
        # sumo id -> exit ramp drawn at spawn, read into the tracking record below.
        if not hasattr(self, "_pending_exit_map"):
            self._pending_exit_map = {}
        return self._pending_exit_map

    def _tracking_record(self, cosim_data, veh_id, spawn_side):
        record = super()._tracking_record(cosim_data, veh_id, spawn_side)
        record["exit_ramp"] = self._pending_exit.pop(veh_id, None)
        return record

    # ---------------- merge ports: staged on-ramp vehicles ---------------- #
    def _ramp_lanes(self, ramp_id: str) -> List[str]:
        return [f"{e}_{k}" for e, _, _, n in self.road_edges[ramp_id] for k in range(n)]

    def ramp_tail_density(self, ramp_id: str) -> float:
        """Vehicles per metre per lane on the last merge_supply_window_m of an
        on-ramp's SUMO edges, counting staged vehicles still waiting to depart."""
        edges = self.road_edges[ramp_id]
        length = edges[-1][2]
        lo = length - self.merge_supply_window_m
        count = 0
        for e, s0, s1, n in edges:
            if s1 <= lo:
                continue
            for k in range(n):
                lane = f"{e}_{k}"
                try:
                    ids = self.conn.lane.getLastStepVehicleIDs(lane)
                except Exception:
                    continue
                L = self._lane_len(lane)
                for vid in ids:
                    try:
                        pos = float(self.conn.vehicle.getLanePosition(vid))
                    except Exception:
                        continue
                    if s0 + (pos / max(L, 1e-9)) * (s1 - s0) >= lo:
                        count += 1
        count += sum(1 for r in self.staged.values() if r["port"] == ramp_id and not r["seen"])
        lanes = max(n for _, _, _, n in edges)
        return count / (min(self.merge_supply_window_m, length) * lanes)

    def spawn_staged(self, ramp_id: str, speed: float) -> bool:
        """Insert one vehicle on an on-ramp, merge_spawn_back_m before its
        junction, if the ramp lane has room there. True if inserted."""
        edges = self.road_edges[ramp_id]
        length_road = edges[-1][2]
        veh_len = self.coupler.average_spawn_length
        s_front = max(veh_len + 0.5, length_road - self.merge_spawn_back_m)
        edge, index, front_pos = self.s_to_edge_pos(ramp_id, s_front, -1)
        lane = f"{edge}_{index}"
        gap = self.coupler.min_spawn_distance
        try:
            for vid in self.conn.lane.getLastStepVehicleIDs(lane):
                pos = float(self.conn.vehicle.getLanePosition(vid))
                other_len = self._vehicle_geometry.get(vid, (veh_len, 0.0))[0]
                if (pos - other_len - gap) < front_pos + gap and pos > front_pos - veh_len - gap:
                    self._staged_fail("ramp lane occupied at the spawn point")
                    return False
        except Exception:
            pass
        if any(r["port"] == ramp_id and not r["seen"] for r in self.staged.values()):
            self._staged_fail("previous insertion on this ramp still pending")
            return False  # one pending insertion per ramp at a time
        cosim_id = self.coupler.generate_next_vehicle_id()
        veh_id = self.vehicle_id(cosim_id)
        # Exit draw for what lies downstream of the merge.
        exit_ramp = self._draw_exit(cosim_id, float(self.side_roads[ramp_id]["mainline_s"]), -4)
        route_id = self._route_to(edge, exit_ramp)
        if route_id is None:
            self._staged_fail("no route from the ramp")
            return False
        # departSpeed "max": the fastest speed that is safe at that spot. A fixed
        # speed (the macro ramp's) is refused whenever the lane ahead is slower,
        # and SUMO then leaves the vehicle waiting in its insertion queue.
        try:
            self.conn.vehicle.add(veh_id, route_id, typeID=self.vehicle_type, depart="now",
                                  departLane=str(index), departPos=str(front_pos), departSpeed="max")
        except Exception as exc:
            self._staged_fail(f"vehicle.add refused: {exc}")
            return False
        speed = max(0.0, min(float(speed), self.coupler.fd.v_f))
        self._configure_vehicle(veh_id, lane, front_pos, veh_len, self.coupler.estimated_vehicle_width, speed,
                                move=False, set_speed=False)
        self.staged_spawned += 1
        cosim_data = {"id": cosim_id, "class": "ramp", "length": veh_len,
                      "width": self.coupler.estimated_vehicle_width, "time": self.current_timestamp,
                      "s": s_front - veh_len, "t": 0.0, "velocity": speed, "lane_id": -4,
                      "road_id": self.coupler.hero_road}
        record = super()._tracking_record(cosim_data, veh_id, "front")
        record["exit_ramp"] = exit_ramp
        record["port"] = ramp_id
        self.staged[cosim_id] = record
        return True

    def flush_staged(self, ramp_id: str) -> int:
        """Remove every staged vehicle of a port from SUMO; returns how many."""
        n = 0
        for cosim_id in [k for k, r in self.staged.items() if r["port"] == ramp_id]:
            record = self.staged.pop(cosim_id)
            self.despawn_vehicle(record)
            n += 1
        return n

    def _port(self, ramp_id: str):
        bridge = getattr(self.coupler, "bridge", None)
        ports = getattr(bridge, "ports", None)
        return ports.get(ramp_id) if ports else None

    def _reap_staged(self, live_ids) -> None:
        hero = str(self.coupler.hero_road)
        for cosim_id in list(self.staged):
            record = self.staged[cosim_id]
            record["age_substeps"] += 1
            veh_id = record["sumo_id"]
            if veh_id not in live_ids:
                if not record["seen"] and record["age_substeps"] < self.insertion_grace_substeps:
                    continue
                # Never inserted, or gone: the vehicle goes back where it came from.
                # despawn (not just forget) so one still waiting in SUMO's insertion
                # queue cannot appear later untracked.
                self._staged_fail("insertion did not take" if not record["seen"] else "vanished on the ramp")
                self.staged.pop(cosim_id)
                self.despawn_vehicle(record)
                port = self._port(record["port"])
                if port is not None:
                    port.bank += 1
                else:
                    self.coupler.return_to_ramp(record["port"], 1.0)
                continue
            record["seen"] = True
            try:
                sample = self._vehicle_sample(veh_id)
                edge_id = sample[self._tc.VAR_ROAD_ID] if sample is not None else self.conn.vehicle.getRoadID(veh_id)
            except Exception:
                continue
            self._subscribe_vehicle(veh_id)
            info = self.edge_info.get(edge_id)
            if info is not None and info[0] == hero and self._refresh_record(record):
                # On the mainline: now an ordinary bubble vehicle.
                self.staged.pop(cosim_id)
                self.staged_merged += 1
                record["spawn_side"] = self._spawn_side_for({"s": record["last_s"]})
                self.visible_states[cosim_id] = record

    # ---------------- readback ---------------- #
    def _internal_s(self, record, edge_id: str, lane_index: int, lane_position: float) -> Optional[float]:
        """Front-bumper s of a vehicle on a junction-internal lane, interpolated
        across the gap between the hero-road edge it last drove on and the next
        one. None if it did not come off the hero road."""
        last = record.get("last_edge")
        info = self.edge_info.get(last) if last else None
        if info is None or info[0] != str(self.coupler.hero_road):
            return None
        edges = self.road_edges[info[0]]
        k = next((i for i, e in enumerate(edges) if e[0] == last), None)
        if k is None or k + 1 >= len(edges):
            return None
        s_end, s_next = edges[k][2], edges[k + 1][1]
        try:
            length = self._lane_len(f"{edge_id}_{int(lane_index)}")
        except Exception:
            return None
        return s_end + (min(max(lane_position, 0.0), length) / max(length, 1e-9)) * max(s_next - s_end, 0.0)

    def _refresh_record(self, record) -> bool:
        veh_id = record["sumo_id"]
        sample = self._vehicle_sample(veh_id)
        try:
            edge_id = sample[self._tc.VAR_ROAD_ID] if sample is not None else self.conn.vehicle.getRoadID(veh_id)
        except Exception:
            return False
        self._subscribe_vehicle(veh_id)
        if edge_id.startswith(":"):
            # Junction-internal lane. On this network these are up to ~80 m long
            # (netconvert moves merge/diverge junctions downstream of the OSM
            # node), so holding the last sample freezes the vehicle and then jumps
            # it; for the hero that teleports the whole bubble. Interpolate across
            # the junction gap instead (lane id kept from the last edge).
            try:
                if sample is not None:
                    lane_index = int(sample[self._tc.VAR_LANE_INDEX])
                    lane_position = float(sample[self._tc.VAR_LANEPOSITION])
                    speed = float(sample[self._tc.VAR_SPEED])
                else:
                    lane_index = int(self.conn.vehicle.getLaneIndex(veh_id))
                    lane_position = float(self.conn.vehicle.getLanePosition(veh_id))
                    speed = float(self.conn.vehicle.getSpeed(veh_id))
            except Exception:
                return True
            front_s = self._internal_s(record, edge_id, lane_index, lane_position)
            if front_s is not None:
                record["last_s"] = front_s - float(record["cosim_data"]["length"])
                record["cosim_data"]["velocity"] = speed
            return True
            # Before: keep the previous sample until the vehicle is on a real edge.
            # return True
        record["last_edge"] = edge_id
        geometry = self._vehicle_geometry.get(veh_id)
        if geometry is not None:
            length, width = geometry
        else:
            length = float(self.conn.vehicle.getLength(veh_id))
            width = float(self.conn.vehicle.getWidth(veh_id))
        if sample is not None:
            lane_index = int(sample[self._tc.VAR_LANE_INDEX])
            lane_position = float(sample[self._tc.VAR_LANEPOSITION])
            speed = float(sample[self._tc.VAR_SPEED])
        else:
            lane_index = int(self.conn.vehicle.getLaneIndex(veh_id))
            lane_position = float(self.conn.vehicle.getLanePosition(veh_id))
            speed = float(self.conn.vehicle.getSpeed(veh_id))
        mapped = self.edge_pos_to_s(edge_id, lane_index, lane_position)
        if mapped is None:
            return False
        road_id, front_s, lane_id = mapped
        if road_id != str(self.coupler.hero_road):
            record["left_to_road"] = road_id
            return False  # left the coupled road (an off-ramp, if it was routed there)
        if lane_id not in self.coupler.get_lanes():
            return False  # changed into a lane the macro side does not couple
        record["last_s"] = front_s - length
        record["last_lane_id"] = lane_id
        record["cosim_data"]["velocity"] = speed
        record["cosim_data"]["length"] = length
        record["cosim_data"]["width"] = width
        return True

    def _abandon_unreachable_exit(self, record) -> None:
        """Send a vehicle that cannot reach its exit lane in time on along the
        mainline, rather than let it stop at the gore."""
        rid = record.get("exit_ramp")
        if rid is None:
            return
        r = self._ramps().get(rid)
        if r is None:
            return
        front = record["last_s"] + float(record["cosim_data"]["length"])
        if r["s"] - front > self.exit_abandon_m or record["last_lane_id"] in r["lanes"]:
            return
        try:
            self.conn.vehicle.changeTarget(record["sumo_id"], self._mainline_end_edge())
            record["exit_ramp"] = None
        except Exception as exc:
            print(f"WARNING: could not re-route {record['sumo_id']} off its exit: {exc}")

    def _reap_vanished_vehicles(self):
        """As the base, plus: staged on-ramp vehicles, off-ramp exits credited to
        their port, and unreachable exits abandoned."""
        try:
            live_ids = set(self.conn.vehicle.getIDList())
            arrived_ids = set(self.conn.simulation.getArrivedIDList())
        except Exception:
            return
        self._reap_staged(live_ids)
        for cosim_id in list(self.visible_states.keys()):
            record = self.visible_states[cosim_id]
            record["age_substeps"] += 1
            if record["sumo_id"] in live_ids:
                record["seen"] = True
                if self._refresh_record(record):
                    self._abandon_unreachable_exit(record)
                    continue
                self.despawn_vehicle(record)
                self.visible_states.pop(cosim_id, None)
                self.lead_controlled.pop(cosim_id, None)
                port = self._port(record.get("left_to_road")) if record.get("left_to_road") else None
                if port is not None and port.kind == "diverge":
                    port.credit_exit(1)
                else:
                    self.coupler.credit_lost_vehicle(record["last_lane_id"], "front")
                continue
            if not record["seen"]:
                if record["age_substeps"] < self.insertion_grace_substeps:
                    continue
                side = record["spawn_side"]
            else:
                side = self._loss_side_for(record, arrived_ids)
            self.visible_states.pop(cosim_id, None)
            self.lead_controlled.pop(cosim_id, None)
            self._forget_vehicle(record["sumo_id"])
            self.coupler.credit_lost_vehicle(record["last_lane_id"], side)
        self._ensure_hero_present(live_ids)

    def rebuild_co_sim_visible_state(self) -> dict:
        out = {lane: {} for lane in self.coupler.get_lanes()}
        for record in self.visible_states.values():
            rebuilt = self.rebuild_co_sim_vehicle_state(record)
            out.setdefault(rebuilt["lane_id"], {})[rebuilt["id"]] = rebuilt
        return out

    # ---------------- boundary speed ---------------- #
    def _default_ahead_speed(self, road_id) -> float:
        lane = self.lane_id(road_id, -1)
        cached = self._lane_max_speed.get(lane)
        if cached is not None:
            return cached
        try:
            value = float(self.conn.lane.getMaxSpeed(lane))
        except Exception:
            value = 30.0
        self._lane_max_speed[lane] = value
        return value


class I24SumoCouplerFull(I24SumoCoupler):
    """``I24SumoCoupler`` on the full-corridor map. Same arguments, plus the
    fluid network's sidecar; ``net_file`` defaults to the full-corridor net.
    Pass every lane of the hero road in ``lanes`` (e.g. [-1, -2, -3, -4, -5])
    so auxiliary-lane vehicles stay coupled."""

    def __init__(self, *args, network_meta_path: str, net_file: str, **kwargs):
        super().__init__(*args, net_file=net_file, **kwargs)
        old = self.sumo_sim
        self.sumo_sim = I24MotionSumoSimulationCoupledFull(
            coupler=self,
            mapping=self.mapping["road_data"],
            net_file=net_file,
            additional_file=old.additional_file,
            vehicle_type=old.vehicle_type,
            step_length=old.step_length,
            use_libsumo=old.use_libsumo,
            gui=old.gui,
            seed=old.seed,
            lead_speed_control=old.lead_speed_control,
            hero_policy=old.hero_policy,
            hero_min_gap=old.__dict__.get("hero_min_gap"),  # only set when the caller overrode it
            label=old.label,
            extra_args=old.extra_args,
            verbose=old.verbose,
            network_meta_path=network_meta_path,
        )

    # ---------------- bridge capabilities ---------------- #
    def _full_bridge(self) -> bool:
        return hasattr(self.bridge, "segments") and hasattr(self.bridge, "ports")

    def _memory_lane(self, lane: int) -> Optional[int]:
        """The lane whose flux memory books a vehicle of `lane`: itself if masked,
        else the nearest masked lane (a vehicle can sit in a lane the bubble
        does not mask at that instant, e.g. just past an auxiliary lane's end)."""
        mem = self.bridge.flow_memory_rear
        if lane in mem:
            return lane
        if not mem:
            return None
        return min(mem, key=lambda l: (abs(l - lane), l))

    def _neighbor_cell(self, lane_id, side):
        """As the base, but a coupled lane with no mask cell right now (lane -5
        outside its stretches) has no macro neighbour rather than an error."""
        active = getattr(self.bridge.sim, "active", None)
        if active is None or active.get_cell_with_mask(self.bridge._mask_id(lane_id)) is None:
            return None
        return super()._neighbor_cell(lane_id, side)

    def credit_lost_vehicle(self, lane_id, side):
        if not self._full_bridge():
            return super().credit_lost_vehicle(lane_id, side)
        lane = self._memory_lane(int(lane_id))
        if lane is None:
            print(f"WARNING: no masked lane to credit a lost vehicle of lane {lane_id} to")
            return
        super().credit_lost_vehicle(lane, side)

    # ---------------- macro -> micro ---------------- #
    def inject_vehicles_from_macro(self):
        if not self._full_bridge():
            return super().inject_vehicles_from_macro()
        visible_window = self.get_current_visible_window()
        for lane, seg in self.bridge.segments.items():
            self.visible_state.setdefault(lane, {})
            if not seg.pin_start:
                rear_vehicle = self.get_lowest_behind_visible_vehicle(lane)
                room = (visible_window[3] - visible_window[2]) if rear_vehicle is None \
                    else rear_vehicle["s"] - visible_window[2]
                room = min(room, self.transition_region_size)
                if room > self.spawn_threshold:
                    self.visible_state = self._spawn_vehicles_in_rear(self.visible_state, lane, room)
            if not seg.pin_end:
                front_vehicle = self.get_highest_ahead_visible_vehicle(lane)
                room = (visible_window[3] - visible_window[2]) if front_vehicle is None \
                    else visible_window[3] - front_vehicle["s"] - front_vehicle["length"]
                room = min(room, self.transition_region_size)
                if room > self.spawn_threshold:
                    self.visible_state = self._spawn_vehicles_in_front(self.visible_state, lane, room)
        self.inject_vehicles_from_ports()

    def inject_vehicles_from_ports(self):
        """Pay merge banks out as vehicles on the SUMO on-ramps."""
        if not self.initialized:
            return
        for rid, port in self.bridge.ports.items():
            if port.kind != "merge":
                continue
            n = min(int(math.floor(port.bank)), int(self.vehicle_spawn_limit))
            if n <= 0:
                continue
            speed = self._ramp_speed(port)
            for _ in range(n):
                if not self.sumo_sim.spawn_staged(rid, speed):
                    break
                port.take_merge_vehicles(1)

    def _ramp_speed(self, port) -> float:
        cells = [self.bridge.sim.network.get_cell(*k) for k in port.ramp_cells]
        if not cells:
            return self.fd.v_f
        c = cells[0]
        L = c.macro_length if c.macro_length is not None else c.length
        return float(c.fd.velocity_from_density(c.mass / L)) if L > 1e-12 else self.fd.v_f

    def merge_port_supply(self, port_id: str) -> Optional[float]:
        """Flow (veh/s) the macro ramp may hand a merge port: FD supply at the
        density on the tail of the SUMO on-ramp, per lane times lanes."""
        if not (self.initialized and self.sumo_sim.started):
            return None
        rho = self.sumo_sim.ramp_tail_density(port_id)
        lanes = max(n for _, _, _, n in self.sumo_sim.road_edges[port_id])
        return float(self.fd.supply(rho)) * lanes

    def flush_port(self, port_id: str) -> int:
        """Called by the bridge when it drops a port: staged vehicles leave SUMO
        and are returned (by the bridge) to the macro ramp."""
        if not (self.initialized and self.sumo_sim.started):
            return 0
        return self.sumo_sim.flush_staged(port_id)

    def staged_count(self) -> int:
        return len(self.sumo_sim.staged)

    def return_to_ramp(self, ramp_id: str, mass: float) -> None:
        """A staged vehicle whose port is already gone: straight back to the ramp."""
        cells = [(rid, cid) for rid, cid in
                 (self.bridge.junctions.get(ramp_id, {}).get("ramp_cells") or [])]
        if cells:
            self.bridge._return_to_cell(*cells[0], mass)

    # ---------------- micro -> macro ---------------- #
    def retire_departed_vehicles(self):
        if not self._full_bridge():
            return super().retire_departed_vehicles()
        visible_window = self.get_current_visible_window()
        for lane in list(self.visible_state):
            departed = []
            for vehicle_id, vehicle_data in self.visible_state[lane].items():
                if vehicle_data["s"] < visible_window[2]:
                    departed.append(vehicle_id)
                    self.credit_lost_vehicle(lane, "rear")
                elif vehicle_data["s"] > visible_window[3]:
                    departed.append(vehicle_id)
                    self.credit_lost_vehicle(lane, "front")
            for vehicle_id in departed:
                self.visible_state[lane].pop(vehicle_id, None)
