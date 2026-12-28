"""Dash viewer for Simulation rollouts.

Usage
-----
From a notebook or script::

    from simulation import Simulation
    from sim_demo import run_app

    sim = ...  # Simulation with rollout_results populated
    run_app(sim)

Then open http://localhost:8050 in your browser.
For remote machines, SSH port-forward first::

    ssh -L 8050:localhost:8050 user@host

Standalone (requires a pickled Simulation at demo_sim.pickle)::

    python sim_demo.py
"""
from __future__ import annotations
from simulation import Simulation, RolloutRenderer, GroundTruthStore, I24WestAndEastNetworkCollapsed, METANETModel, METANETParams, TriangularFD
from fd_params import canonical_params
from i24_trajectory_replayer import I24TrajectoryReplayer
from i24_sumo_coupler import I24SumoCoupler
from i24_sumo_coupler_full import I24SumoCouplerFull
from i24_micro_bridge import I24MicroSimBridge
from i24_micro_bridge_full import I24MicroSimBridgeFull
from dash import Dash, dcc, html, Input, Output, State, callback
import plotly.graph_objects as go
import json
import math
import os


def run_app(
    sim: Simulation,
    rotation_deg: float = 0.0,
    port: int = 8050,
    host: str = "0.0.0.0",
    debug: bool = False,
) -> None:
    renderer = RolloutRenderer(sim, rotation_deg)
    N = renderer.N_frames
    step_marks = {
        i: str(int(renderer.sim_times[i]))
        for i in range(0, N, max(1, N // 10))
    }
    # ms per frame at 1x (one simulated second per real second)
    dt_ms = int((renderer.sim_times[1] - renderer.sim_times[0]) * 1000) if N > 1 else 1000
    speed_options = [
        {"label": "Stop", "value": 0},
        {"label": "1x",   "value": 1},
        {"label": "5x",   "value": 5},
        {"label": "10x",  "value": 10},
    ]
    mask_options = [
        {"label": "Hide Masks", "value": False},
        {"label": "Show Masks",   "value": True}
    ]

    # Build road/lane options from ts_road_lanes, NOT from ts_data: the time-space
    # entries are built lazily (only for the lane being viewed), so ts_data is still
    # empty at this point and the dropdown would come up with no options at all.
    road_lane_options = [
        {"label": f"Road {rid} · Lane {lane}", "value": f"{rid}:{lane}"}
        for rid, lane in sorted(renderer.ts_road_lanes)
    ]
    default_road_lane = road_lane_options[0]["value"] if road_lane_options else ""
    default_rid, default_lane = default_road_lane.split(":") if default_road_lane else ("", 0)

    app = Dash(__name__)
    app.layout = html.Div(
        [
            html.Div(
                [
                    dcc.RadioItems(
                        id="quantity",
                        options=[{"label": q.capitalize(), "value": q} for q in renderer.QUANTITIES],
                        value="density",
                        inline=True,
                        style={"marginRight": "30px"},
                    ),
                    dcc.RadioItems(
                        id="network-view",
                        options=[
                            {"label": "Base network", "value": "base"},
                            {"label": "Active network", "value": "active"},
                        ],
                        value="base",
                        inline=True,
                        style={"marginRight": "30px"},
                    ),
                    dcc.RadioItems(
                        id="speed",
                        options=speed_options,
                        value=0,
                        inline=True,
                    ),
                    dcc.RadioItems(
                        id="render_masks",
                        options=mask_options,
                        value=False,
                        inline=True,
                    )
                ],
                style={"display": "flex", "padding": "10px", "alignItems": "center"},
            ),
            dcc.Graph(
                id="sim-graph",
                figure=renderer.get_figure(0),
                style={"height": "70vh"},
            ),
            dcc.Slider(
                id="step-slider",
                min=0,
                max=N - 1,
                step=1,
                value=0,
                marks=step_marks,
                tooltip={"placement": "bottom", "always_visible": True},
            ),
            dcc.Interval(id="play-interval", interval=dt_ms, disabled=True),
            html.Hr(),
            html.Div(
                [
                    html.Label("Time-space diagram:", style={"marginRight": "10px", "fontWeight": "bold"}),
                    dcc.Dropdown(
                        id="ts-road-lane",
                        options=road_lane_options,
                        value=default_road_lane,
                        clearable=False,
                        style={"width": "220px"},
                    ),
                ],
                style={"display": "flex", "padding": "10px", "alignItems": "center"},
            ),
            dcc.Graph(
                id="ts-graph-sim",
                figure=renderer.get_ts_figure(default_rid, int(default_lane), version="sim"),
                style={"height": "40vh"},
            ),
            dcc.Graph(
                id="ts-graph-empirical",
                figure=renderer.get_ts_figure(default_rid, int(default_lane), version="empirical"),
                style={"height": "40vh"},
            ),
        ]
    )

    @app.callback(
        Output("sim-graph", "figure"),
        Input("step-slider", "value"),
        Input("quantity", "value"),
        Input("network-view", "value"),
    )
    def update(step_idx: int, quantity: str, network_view: str) -> go.Figure:
        return renderer.get_figure(step_idx, show_base=(network_view == "base"), quantity=quantity)

    @app.callback(
        Output("play-interval", "disabled"),
        Output("play-interval", "interval"),
        Input("speed", "value"),
    )
    def configure_interval(speed: int):
        if speed == 0:
            return True, dt_ms
        return False, dt_ms

    @app.callback(
        Output("ts-graph-sim", "figure"),
        Input("ts-road-lane", "value"),
        Input("quantity", "value"),
        Input("render_masks", "value")
    )
    def update_ts_sim(road_lane: str, quantity: str, render_masks: bool) -> go.Figure:
        if not road_lane or ":" not in road_lane:
            return go.Figure()
        rid, lane_str = road_lane.split(":")
        return renderer.get_ts_figure(rid, int(lane_str), quantity, version="sim", render_masks=render_masks)
    
    @app.callback(
        Output("ts-graph-empirical", "figure"),
        Input("ts-road-lane", "value"),
        Input("quantity", "value"),
    )
    def update_ts_empirical(road_lane: str, quantity: str) -> go.Figure:
        if not road_lane or ":" not in road_lane:
            return go.Figure()
        rid, lane_str = road_lane.split(":")
        return renderer.get_ts_figure(rid, int(lane_str), quantity, version="empirical")

    @app.callback(
        Output("step-slider", "value"),
        Input("play-interval", "n_intervals"),
        State("step-slider", "value"),
        State("speed", "value"),
    )
    def advance_slider(_, step_idx: int, speed: int) -> int:
        return (step_idx + speed) % N

    app.run(host=host, port=port, debug=debug)

"""
with open("i24_motion_to_dataset.json", "r") as f:
    config = json.load(f)

sim = Simulation.from_json(
    json_path=os.path.join(config["storage_locations"]["simulation_dataset"], "network.json"),
    time_resolution=config["time_step"],
    origin_time=config["time_origin"],
    min_cell_length=100.0
)

gt = GroundTruthStore.from_parquet(os.path.join(config["storage_locations"]["simulation_dataset"], "micro.parquet"), os.path.join(config["storage_locations"]["simulation_dataset"], "macro.parquet"))
sim.initialize_from_ground_truth(gt, time_value=config["time_origin"])
replayer = I24TrajectoryReplayer(gt, dt=1.0, lanes=[-1, -2, -3, -4])
bridge = I24MicroSimBridge(
    sim=sim,
    road_id="2",
    lanes=[-1, -2, -3, -4],
    initial_middle_s=150.0,
    margin_s=150.0,
    max_middle_s=1450,
    update_micro_callback=replayer.step,
    bridge_callback_name="bridge_step"
)
"""

def run_demo_lwr_triangular():
    with open("config/2022-11-30.json", "r") as f:
        config = json.load(f)

    sim = Simulation.from_json(
        json_path=os.path.join(config["storage_locations"]["simulation_dataset"], "network.json"),
        time_resolution=config["time_step"],
        origin_time=config["time_origin"],
        min_cell_length=100.0
    )

    gt = GroundTruthStore.from_parquet(os.path.join(config["storage_locations"]["simulation_dataset"], "micro.parquet"), os.path.join(config["storage_locations"]["simulation_dataset"], "macro.parquet"))
    sim.initialize_from_ground_truth(gt, time_value=config["time_origin"])
    for i in range(14399):
        sim.step()
    run_app(sim, rotation_deg=82.8192)

def run_demo_open_loop():
    with open("config/2022-11-30.json", "r") as f:
        config = json.load(f)

    sim = Simulation.from_json(
        json_path=os.path.join(config["storage_locations"]["simulation_dataset"], "network.json"),
        time_resolution=config["time_step"],
        origin_time=config["time_origin"],
        min_cell_length=100.0
    )

    gt = GroundTruthStore.from_parquet(os.path.join(config["storage_locations"]["simulation_dataset"], "micro.parquet"), os.path.join(config["storage_locations"]["simulation_dataset"], "macro.parquet"))
    sim.initialize_from_ground_truth(gt, time_value=config["time_origin"])
    replayer = I24TrajectoryReplayer(gt, dt=1.0, lanes=[-1, -2, -3, -4])
    
    bridge = I24MicroSimBridge(
        sim=sim,
        road_id="2",
        lanes=[-1, -2, -3, -4],
        initial_middle_s=350.0,
        margin_s=150.0,
        max_middle_s=1300,
        micro_coupler=replayer,
        bridge_callback_name="bridge_step"
    )
    bridge_time_window = 600.0 #360.0 #1080.0
    current_bridge_iteration = 1.0
    def update_bridge_callback(current_time, resolution):
        nonlocal bridge
        nonlocal bridge_time_window
        nonlocal current_bridge_iteration
        nonlocal sim
        if ((current_time - sim.origin_time) >= (bridge_time_window * current_bridge_iteration)):
            print("Resetting bridge!")
            bridge.destroy()
            bridge = I24MicroSimBridge(
                sim=sim,
                road_id="2",
                lanes=[-1, -2, -3, -4],
                initial_middle_s=350.0,
                margin_s=150.0,
                max_middle_s=1450,
                micro_coupler=replayer,
                bridge_callback_name="bridge_step"
            )
            #bridge._step(sim.current_time, sim.time_resolution)
            print("Bridge reset!")
            current_bridge_iteration += 1
    sim.register_step_callback(update_bridge_callback, "bridge_restart")
    for i in range(3599):
        sim.step()
    run_app(sim, rotation_deg=82.8192)

def run_demo_carla():
    from i24_carla_coupler import I24CarlaCoupler 
    with open("config/2022-11-30.json", "r") as f:
        config = json.load(f)

    sim = Simulation.from_json(
        json_path=os.path.join(config["storage_locations"]["simulation_dataset"], "network.json"),
        time_resolution=config["time_step"],
        origin_time=config["time_origin"]+2750.0,
        min_cell_length=100.0
    )

    gt = GroundTruthStore.from_parquet(os.path.join(config["storage_locations"]["simulation_dataset"], "micro.parquet"), os.path.join(config["storage_locations"]["simulation_dataset"], "macro.parquet"))
    sim.initialize_from_ground_truth(gt, time_value=config["time_origin"]+2750.0)
    params = canonical_params()  # fd_params.py: the same FD the network.json cells carry
    #params = {'v_f': 25.02031797294094, 'rho_j': 0.07719493079089293, 'lambda_lc': 0.13384902076274044, 'w': 5.728460762748048}
    #params = {'v_f': 30.019341712559083, 'rho_j': 0.09411385875052518, 'lambda_lc': 0.16914326352090997, 'w': 4.573064692495487} #. Best is trial 71 with value: -1.6869119514065773.
    triangular_fd = TriangularFD(v_f=params['v_f'], w=params['w'], rho_j=params['rho_j'])

    coupler = I24CarlaCoupler(gt, dt=1.0, fd=triangular_fd, lanes=[-1, -2, -3, -4], mapping=config, hero_road="2", desired_time=config["time_origin"]+2750.0, desired_s=350.0, visible_window=150.0, ghost_window=0.0, bev_video_path="carla_camera_1_low_congestion")
    bridge = I24MicroSimBridge(
        sim=sim,
        road_id="2",
        lanes=[-1, -2, -3, -4],
        initial_middle_s=350.0,
        margin_s=150.0,
        max_middle_s=1300,
        micro_coupler=coupler,
        bridge_callback_name="bridge_step"
    )
    bridge_time_step = 600.0 #1200.0 #360.0 #1080.0
    bridge_time_window = 150.0
    current_bridge_iteration = 1
    def update_bridge_callback(current_time, resolution):
        nonlocal bridge
        nonlocal bridge_time_step
        nonlocal current_bridge_iteration
        nonlocal sim
        if ((current_time - sim.origin_time) >= (bridge_time_step * (current_bridge_iteration))):
            if (bridge.running):
                bridge.destroy()
            current_bridge_iteration += 1
            coupler = I24CarlaCoupler(gt, dt=1.0, fd=triangular_fd, lanes=[-1, -2, -3, -4], mapping=config, hero_road="2", desired_time=sim.current_time, desired_s=350.0, visible_window=150.0, ghost_window=0.0, bev_video_path=f"carla_camera_{current_bridge_iteration}_low_congestion")
            bridge = I24MicroSimBridge(
                sim=sim,
                road_id="2",
                lanes=[-1, -2, -3, -4],
                initial_middle_s=350.0,
                margin_s=150.0,
                max_middle_s=1300,
                micro_coupler=coupler,
                bridge_callback_name="bridge_step"
            )
            #bridge._step(sim.current_time, sim.time_resolution)
            print("Bridge reset!")
    sim.register_poststep_callback(update_bridge_callback, "bridge_restart")
    for i in range(10799):
        sim.step()
    run_app(sim, rotation_deg=82.8192)

def run_demo_sumo():
    time_step = 0.1
    with open("config/2022-11-30.json", "r") as f:
        config = json.load(f)

    sim = Simulation.from_json(
        json_path=os.path.join(config["storage_locations"]["simulation_dataset"], "network.json"),
        time_resolution=time_step,
        origin_time=config["time_origin"]+3600.0,
        min_cell_length=100.0
    )

    gt = GroundTruthStore.from_parquet(os.path.join(config["storage_locations"]["simulation_dataset"], "micro.parquet"), os.path.join(config["storage_locations"]["simulation_dataset"], "macro.parquet"))
    sim.initialize_from_ground_truth(gt, time_value=config["time_origin"]+3600.0)
    params = canonical_params()  # fd_params.py: the same FD the network.json cells carry
    #params = {'v_f': 25.02031797294094, 'rho_j': 0.07719493079089293, 'lambda_lc': 0.13384902076274044, 'w': 5.728460762748048}
    #params = {'v_f': 30.019341712559083, 'rho_j': 0.09411385875052518, 'lambda_lc': 0.16914326352090997, 'w': 4.573064692495487} #. Best is trial 71 with value: -1.6869119514065773.
    triangular_fd = TriangularFD(v_f=params['v_f'], w=params['w'], rho_j=params['rho_j'])

    coupler = I24SumoCoupler(
        gt,
        dt=time_step,  # the micro clock advances by dt per macro step, so it must be the sim step (0.1 s), not the data step (1 s)
        fd=triangular_fd,
        lanes=[-1, -2, -3, -4],
        mapping=config,
        hero_road="2",
        desired_time=config["time_origin"]+3600.0,
        desired_s=350.0,
        visible_window=150.0,
        ghost_window=0.0,
        step_length=0.1,
        seed=42,
        gui=False,
        verbose=True,
    )
    #I24CarlaCoupler(gt, dt=1.0, lanes=[-1, -2, -3, -4], mapping=config, hero_road="2", desired_time=config["time_origin"], desired_s=350.0, visible_window=150.0, ghost_window=0.0, bev_video_path="carla_camera_1_low_congestion")
    bridge = I24MicroSimBridge(
        sim=sim,
        road_id="2",
        lanes=[-1, -2, -3, -4],
        initial_middle_s=350.0,
        margin_s=150.0,
        max_middle_s=1300,
        micro_coupler=coupler,
        bridge_callback_name="bridge_step"
    )
    bridge_time_step = 6000.0 #1200.0 #360.0 #1080.0
    bridge_time_window = 90.0
    current_bridge_iteration = 1
    def update_bridge_callback(current_time, resolution):
        nonlocal bridge
        nonlocal bridge_time_step
        nonlocal current_bridge_iteration
        nonlocal sim
        """
        if ((current_time - sim.origin_time) >= ((bridge_time_step * (current_bridge_iteration - 1)) + bridge_time_window)) and (bridge.running):
            print("Resetting bridge!")
            if (bridge.running):
                bridge.destroy()
        """
        if ((current_time - sim.origin_time) >= (bridge_time_step * (current_bridge_iteration))):
            if (bridge.running):
                bridge.destroy()
            current_bridge_iteration += 1
            coupler = I24SumoCoupler(
                gt,
                dt=time_step,  # the micro clock advances by dt per macro step, so it must be the sim step (0.1 s), not the data step (1 s)
                fd=triangular_fd,
                lanes=[-1, -2, -3, -4],
                mapping=config,
                hero_road="2",
                desired_time=sim.current_time,
                desired_s=350.0,
                visible_window=150.0,
                ghost_window=0.0,
                step_length=0.1,
                seed=42,
                gui=False,
                verbose=True,
            )
            #I24CarlaCoupler(gt, dt=1.0, lanes=[-1, -2, -3, -4], mapping=config, hero_road="2", desired_time=sim.current_time, desired_s=350.0, visible_window=150.0, ghost_window=0.0, bev_video_path=f"carla_camera_{current_bridge_iteration}_low_congestion")
            bridge = I24MicroSimBridge(
                sim=sim,
                road_id="2",
                lanes=[-1, -2, -3, -4],
                initial_middle_s=350.0,
                margin_s=150.0,
                max_middle_s=1300,
                micro_coupler=coupler,
                bridge_callback_name="bridge_step"
            )
            #bridge._step(sim.current_time, sim.time_resolution)
            print("Bridge reset!")
    sim.register_poststep_callback(update_bridge_callback, "bridge_restart")
    for i in range(107990):
        sim.step()
        print(i)
    run_app(sim, rotation_deg=82.8192)

def run_demo_sumo_full():
    """run_demo_sumo on the full-corridor map (sumo/full) and dataset (simulation_dataset_full).

    Same macro step, coupler settings and 600 s bridge restarts. The bubble rides
    westbound road "2" from s=2600 to s=6300, through the Hickory Hollow and Bell
    Rd interchanges: lane -5 is masked where it exists, ramps meet the bubble
    through ports, and SUMO vehicles take the off-ramps with each ramp's
    exit_probability (I24MicroSimBridgeFull, I24SumoCouplerFull). Exits need the
    dataset's network.json to carry exit_probability (simulation_dataset_full.py
    stage `exit_probability`); without it nobody exits in SUMO and the macro
    diverges split equally, as before.
    """
    time_step = 2.0
    with open("config_full/2022-11-30.json", "r") as f:
        config = json.load(f)
    dataset = config["storage_locations"]["simulation_dataset"]
    start_time = config["time_origin"] + 3600.0
    hero_road = "2"
    initial_middle_s = 2600.0
    max_middle_s = 6300.0
    lanes = [-1, -2, -3, -4, -5]
    # Before the bubble could cross junctions: a 4-lane stretch clear of ramps.
    # max_middle_s = 3300.0
    # lanes = [-1, -2, -3, -4]

    sim = Simulation.from_json(
        json_path=os.path.join(dataset, "network.json"),
        time_resolution=time_step,
        origin_time=start_time,
        min_cell_length=100.0,  # the full network's cells are ~50 m (100 m on the 1-mile map)
    )

    gt = GroundTruthStore.from_parquet(os.path.join(dataset, "micro.parquet"), os.path.join(dataset, "macro.parquet"))
    sim.initialize_from_ground_truth(gt, time_value=start_time)
    params = canonical_params()  # fd_params.py: the same FD the network.json cells carry
    triangular_fd = TriangularFD(v_f=params['v_f'], w=params['w'], rho_j=params['rho_j'])

    def make_coupler(desired_time):
        return I24SumoCouplerFull(
            gt,
            dt=time_step,  # the micro clock advances by dt per macro step, so it must be the sim step (0.1 s), not the data step (1 s)
            fd=triangular_fd,
            lanes=lanes,
            mapping=config,
            hero_road=hero_road,
            desired_time=desired_time,
            desired_s=initial_middle_s,
            visible_window=150.0,
            ghost_window=0.0,
            step_length=0.1,
            seed=42,
            gui=False,
            verbose=True,
            net_file=config["network"]["sumo_net"],
            network_meta_path=os.path.join(dataset, "network_meta.json"),
        )

    def make_bridge(coupler):
        # Masks every lane present in the window (lane -5 included) and opens a
        # port for each ramp junction near it; see i24_micro_bridge_full.py.
        return I24MicroSimBridgeFull(
            sim=sim,
            road_id=hero_road,
            initial_middle_s=initial_middle_s,
            margin_s=150.0,
            max_middle_s=max_middle_s,
            micro_coupler=coupler,
            bridge_callback_name="bridge_step"
        )
        # Before: lanes -1..-4 only, valid on ramp-free stretches.
        # return I24MicroSimBridge(
        #     sim=sim,
        #     road_id=hero_road,
        #     lanes=[-1, -2, -3, -4],
        #     initial_middle_s=initial_middle_s,
        #     margin_s=150.0,
        #     max_middle_s=max_middle_s,
        #     micro_coupler=coupler,
        #     bridge_callback_name="bridge_step"
        # )

    bridge = make_bridge(make_coupler(start_time))
    bridge_time_step = 600.0
    current_bridge_iteration = 1
    def update_bridge_callback(current_time, resolution):
        nonlocal bridge
        nonlocal current_bridge_iteration
        if ((current_time - sim.origin_time) >= (bridge_time_step * (current_bridge_iteration))):
            if (bridge.running):
                bridge.destroy()
            current_bridge_iteration += 1
            bridge = make_bridge(make_coupler(sim.current_time))
            print("Bridge reset!")
    sim.register_poststep_callback(update_bridge_callback, "bridge_restart")
    for i in range(1800):
        sim.step()
        print(i)

    # Lay the westbound mainline along the x axis, as rotation_deg=82.8192 does for the 1-mile map.
    polyline = sim.network.roads[hero_road].left_polyline
    heading_deg = math.degrees(math.atan2(polyline[-1][1] - polyline[0][1], polyline[-1][0] - polyline[0][0]))
    run_app(sim, rotation_deg=180.0 - heading_deg)

def run_demo_metanet():
    import sim_calibration_metanet
    """
    -0.7499999999999981 -0.8339045886961388
    1.0478862366201542 0.44127095672850625
    -1.583904588696137
    [I 2026-08-19 09:21:27,102] Trial 922 finished with value: -1.583904588696137 and parameters: {'tau_s': 47.86898722920049, 'eta_km2_per_h': 54.498074688599296, 'kappa_veh_per_km_lane': 45.95143563683463, 'v_free_kmh': 134.4172710870525, 'rho_crit_veh_per_km_lane': 24.27930712745335, 'alpha': 4.7917591228885, 'jam_threshold': 5.003871736480674}. Best is trial 922 with value: -1.583904588696137.
    """

    with open("config/2022-11-30.json", "r") as f:
        config = json.load(f)
    road_config = config["road_data"]["2"]
    # The FD is decorative under METANET (the model supplies demand and supply
    # itself); it is kept only so the cells carry one for plotting. The collapsed
    # generator scales its rho_j by the lane count.
    generator = I24WestAndEastNetworkCollapsed(
        fd=TriangularFD(v_f=49.73562026160161, w=5.697835695812354, rho_j=0.1304577157114563),
        lambda_lc=0.0,  # unused: one lane per road leaves no pair to exchange across
    )
    generator.create_network(
        road_config["road_length"],
        road_config["cell_length"],
        road_config["lanes"],
        lane_width=road_config["lane_width"],
    )

    lane_counts = set(generator.lanes_per_road.values())
    if len(lane_counts) != 1:
        raise ValueError(
            f"Roads have differing lane counts {generator.lanes_per_road}; a single "
            f"shared METANETParams cannot describe them. Use per_cell_params."
        )

    """
    param_dict = {'tau_s': 36.346679071778006, 
                  'eta_km2_per_h': 21.832917579225892, 
                  'kappa_veh_per_km_lane': 53.30974608164321, 
                  'v_free_kmh': 73.12670738279476, 
                  'rho_crit_veh_per_km_lane': 56.0129859172635, 
                  'alpha': 3.437269967637944}
    """
    param_dict = {'tau_s': 30.376601542684984, 
                  'eta_km2_per_h': 50.49894847234014, 
                  'kappa_veh_per_km_lane': 17.004542409940868, 
                  'v_free_kmh': 107.36993061424273, 
                  'rho_crit_veh_per_km_lane': 18.562273787100544, 
                  'alpha': 2.1228564728742834}
    #{'jam_recall': 0.7997352927753183, 'free_recall': 0.8387589013224821, 'metric_interior': -1.6210698664883636, 'velocity_rmse': 3.88641774859314, 'density_rmse': 0.03729489497405928}
    params = METANETParams.from_paper_units(tau_h=param_dict["tau_s"] / 3600.0,
        eta_km2_per_h=param_dict["eta_km2_per_h"],
        kappa_veh_per_km_lane=param_dict["kappa_veh_per_km_lane"],
        v_free_kmh=param_dict["v_free_kmh"],
        rho_crit_veh_per_km_lane=param_dict["rho_crit_veh_per_km_lane"],
        alpha=param_dict["alpha"],
        lanes=4
    )

    model = METANETModel(params)
    # No masks, so the active mesh is just the base cells: leave min_cell_length at
    # its default rather than passing the cell length and risking a merge.
    sim = Simulation(
        network=generator.network,
        time_resolution=config["time_step"],
        origin_time=config["time_origin"],
        macro_model=model,
    )
    sim.record_rollout = True

    t0 = float(config["time_origin"])
    gt_collapsed, _ = sim_calibration_metanet.load_collapsed_gt("2022-11-30.json")  # same day as config above
    sim.initialize_from_ground_truth(gt_collapsed, time_value=t0, drives_boundaries=False)
    #sim.initialize_from_ground_truth(sim_calibration_metanet.gt_collapsed, time_value=t0, drives_boundaries=False)
    # Shared with the calibration rather than copied: this used to be an inline
    # duplicate, and it drifted into prescribing the discharge through
    # outflow_boundary_map. That map is applied as min(demand, q_gt), a one-sided cap
    # that buried 1038 undischarged vehicles in road 1's 100 m terminal cell over an
    # hour and drove it to 2.1x the measured density.
    sim_calibration_metanet.install_boundary_conditions(
        sim, model, gt_collapsed
        #sim, model, sim_calibration_metanet.gt_collapsed
    )
    for i in range(3599):
        sim.step()
    run_app(sim, rotation_deg=82.8192)


def run_demo_metanet_full():
    """Pure network METANET on the full corridor, as calibrated.

    The dataset's segment network (simulation_dataset_full/<day>/
    network_metanet_segments.json: ~200 m mainline segments with lanes merged and
    a fractional lane count, one cell per ramp) at its 5 s step, set up exactly as
    sim_calibration_metanet_network_full.py calibrates it
    (metanet_segments_full.build_simulation): boundary segments held at the data,
    on-ramps fed by their counted flow, off-ramps split by their measured exit
    share. Parameters come straight from that script's result files (one per
    mainline road; a road without one is left out), not from a promotion; with
    RESULT_FILES empty, from a promoted metanet_params_full.json applied by the
    network_metanet_segments stage. Runs the 8-9 AM hour.

    Needs the dataset stages network_metanet_segments and macro_metanet_segments.
    """
    import metanet_params_full
    import metanet_segments_full

    day = "2022-11-30"
    # The 15-minute westbound calibration (2026-11-25) -- swap in the joint run's
    # results when they exist.
    result_files = [
        "run_data/calibration_metanet_network_full_forward_4h_100m_jax/joint_2022-11-29+2022-11-30_2022-11-30_road1_L100_dt2_forward_30-120min_supply_wave0.05_speed1.7_dist0.08_smooth0.5_noiselearn.json",
        "run_data/eq5only_0620_full/checkpoints/road2/best.json"]
    with open(f"config_full/{day}.json", "r") as f:
        config = json.load(f)
    table = metanet_params_full.table_from_results(result_files) if result_files else None
    # Process noise on the mainline speed equation (km/h accumulated over one minute
    # by a 100 m cell; 0 = deterministic) and its seed.
    speed_noise_kmh, noise_seed = 0.0, 42
    # Origin queues at the upstream end and on-ramps (match a calibration run with
    # --origin-queue), and the start: the recording ramps up over 06:00-06:16, so a
    # run from 06:00 starts from a falsely empty road; 1200 s = 06:20 (to 09:50).
    origin_queue, offset_s, hours = True, 1200.0, 3.5
    # sim, steps = metanet_segments_full.build_simulation(config, table=table, offset_s=0.0, hours=4.0)
    # sim, steps = metanet_segments_full.build_simulation(config, table=table, offset_s=0.0, hours=4.0,
    #                                                     speed_noise_kmh=speed_noise_kmh, noise_seed=noise_seed)
    sim, steps = metanet_segments_full.build_simulation(config, table=table, offset_s=offset_s, hours=hours,
                                                        speed_noise_kmh=speed_noise_kmh, noise_seed=noise_seed,
                                                        origin_queue=origin_queue)
    for warning in sim.macro_model.stability_report(sim)[:5]:
        print("stability:", warning)
    for i in range(steps):
        sim.step()
        if i % 100 == 0:
            print(i)

    polyline = sim.network.roads["2"].left_polyline
    heading_deg = math.degrees(math.atan2(polyline[-1][1] - polyline[0][1], polyline[-1][0] - polyline[0][0]))
    run_app(sim, rotation_deg=180.0 - heading_deg)


def run_demo_metanet_lanes_full():
    """Per-lane network METANET on the full corridor, as calibrated.

    One METANET cell per lane per 100 m station -- network.json, the LWR map's own
    cells (lanes, lane drops/adds, exit lanes, ramps) -- at the 2 s step, with lane
    changing on METANET's state (METANETModel(lateral=True)), set up exactly as
    sim_calibration_metanet_lanes_full_forward.py calibrates it
    (metanet_lanes_full.build_lane_simulation): each lane's first and last cell held
    at its data, on-ramps fed by their counted flow, optional origin queues.
    Parameters (per cell, per-station lane-change rates, merge delta) come straight
    from that script's result file for the road; the empirical side of the viewer is
    macro.parquet per lane.
    """
    import metanet_lanes_full

    from sim_calibration_metanet_lanes_full_forward import day_config_path

    # day = "2022-11-30"
    # Live day 2026-12-02 with the 5-live-day joint fit codebounds25 (true eq5 0.362; tau 15-150,
    # kappa 1-60, eta 1-60, rho_crit 18-45, lr 0.02, 10-min multiple shooting).
    day = "2026-12-02_dc"
    road = "2"
    # The vanilla per-lane eq. 5 calibration (2026-11-29); a checkpoint's best.json or
    # latest.json works too.
    # result_file = ("run_data/lanes_eq5_1130_opt_curr3/"
    #                "checkpoints/road2/best.json")
    result_file = ("run_data/lanes_eq5_noshared_road2_lr0.01_it30000_live_rampmainline_exitml_bptt15_block4_codebounds114/"
                   "checkpoints/road2/best.json")
    # Match the calibration: origin queues, and 06:20-09:50 (the recording ramps up
    # over 06:00-06:16, so a run from 06:00 starts from a falsely empty road).
    # origin_queue, offset_s, hours = True, 1200.0, 3.5
    # Live days: time_origin 05:30, data alive only from ~06:10-06:25 (dawn), so as cb25:
    # 06:25-08:55, and on-ramp demand from the mainline balance (--ramp-demand mainline).
    origin_queue, offset_s, hours, ramp_demand = True, 3300.0, 2.5, "mainline"
    # with open(f"config_full/{day}.json", "r") as f:
    with open(day_config_path(day), "r") as f:
        config = json.load(f)
    with open(result_file) as f:
        result = json.load(f)
    from simulation import Network
    net, _, _ = metanet_lanes_full.load_lane_network(config, [road])
    params = metanet_lanes_full.per_lane_params_from_result(Network.from_dict(net), result)
    # sim, steps = metanet_lanes_full.build_lane_simulation(config, params, roads=[road], offset_s=offset_s,
    #                                                       hours=hours, record_rollout=True,
    #                                                       origin_queue=origin_queue, lateral=True)
    sim, steps = metanet_lanes_full.build_lane_simulation(config, params, roads=[road], offset_s=offset_s,
                                                          hours=hours, record_rollout=True,
                                                          origin_queue=origin_queue, lateral=True,
                                                          ramp_demand=ramp_demand)
    for warning in sim.macro_model.stability_report(sim)[:5]:
        print("stability:", warning)
    for i in range(steps):
        sim.step()
        if i % 100 == 0:
            print(i)
    print("origin queues at the end (vehicles):", {k: round(v) for k, v in sim.origin_queues.items()})

    polyline = sim.network.roads[road].left_polyline
    heading_deg = math.degrees(math.atan2(polyline[-1][1] - polyline[0][1], polyline[-1][0] - polyline[0][0]))
    run_app(sim, rotation_deg=180.0 - heading_deg)


def run_demo_sumo_metanet_lanes_full():
    """Per-lane METANET on the full corridor with a SUMO micro bubble.

    The macro side is run_demo_metanet_lanes_full's (metanet_lanes_full.
    build_lane_simulation: network.json's lane cells, per-lane calibrated
    parameters, lane changing on METANET's state, each lane's ends held at the
    data, on-ramps fed by counts, origin queues). The bubble is run_demo_sumo_full's
    (I24MicroSimBridgeFull + I24SumoCouplerFull on westbound road "2" from s=2600 to
    s=6300, restarted every 600 s). With a METANET macro model the coupling uses
    METANET's own terms (designed 2026-11-30): face fluxes from the macro cells'
    speed state and the bubble's Edie state over 100 m at each face; the cell
    behind the bubble anticipates the bubble's density; mass leaving the bubble
    carries the bubble's face speed into the macro cell; base cells under the
    bubble keep its speed; spawned vehicles take the macro cells' METANET speeds.

    SUMO drivers: with ``idm_class_params_file`` set, the calibrated per-class drivers
    of sim_calibration_sumo_idm_lc.py --classes, set up as that calibration scores them
    (sumo_idm_calibration's CalibCoupler/CalibEngine): vehicles carry their I-24 MOTION
    class (vehicle_classes.py tables for the day: class-aware seeding and spawning),
    each class its own vType cls0..cls5 (IDM + LC2013, desired speed v0 x speedFactor
    with the class's speedDev), its own acceleration-noise sigma, a per-vehicle T drawn
    at insertion (T_cv), mainline lane limits at the largest class v0, spawn gap the
    smallest class s0. The hero is SUMO-driven with the midsize (class 1) type. Set it
    to None for the previous FD-derived single-type drivers.
    """
    import metanet_lanes_full
    from simulation import Network
    from sim_calibration_metanet_lanes_full_forward import day_config_path

    # day = "2022-11-30"
    # Live day 2026-12-02 (density-corrected), road 2's own-day fit cb114 (12-02 only, 15-min
    # windows; tau 5-60, eta 5-90, kappa 1-100, v_f 80-130, rho_crit 15-40, alpha 1-3, rho_max 110-150)
    day = "2026-12-02_dc"
    road = "2"  # the bubble's (hero) road
    time_step = 2.0
    # result_file = ("run_data/lanes_0620_210_smooth_rough_rhomax60/"
    #                "lanes_joint_2022-11-29+2022-11-30_road2_L100_dt2_lanes_forward_210min_queue_smooth0.2_rough0.05_rhomax60.json")
    # Macro roads and the per-lane result for each: both directions, from the 9-day
    # calibration (11-30 held out). Swap in the continuation's lanes_joint_*.json files
    # (run_data/lanes_0620_210_smooth_rough_rhomax60_9day_cont/) when they exist. A
    # road left out of this dict is not simulated.
    # result_files = {
    #     "1": "run_data/lanes_eq5_1130_opt_curr3/checkpoints/road1/best.json",
    #     "2": "run_data/lanes_eq5_1130_opt_curr3/checkpoints/road2/best.json",
    # }
    # Live days: road 2 only (no per-lane road-1 fit on the live days)
    result_files = {
        "2": ("run_data/lanes_eq5_noshared_road2_lr0.01_it30000_live_rampmainline_exitml_bptt15_block4_codebounds114/"
              "checkpoints/road2/best.json"),
    }
    roads = sorted(result_files)
    # 07:00 (as run_demo_sumo_full), two hours; origin queues as calibrated.
    # origin_queue, offset_s, hours = True, 3600.0, 2.0
    # Live days, as cb114 was calibrated: 06:25-08:55 (data alive only from ~06:10-06:25),
    # origin queues, on-ramp demand from the mainline balance (--ramp-demand mainline)
    origin_queue, offset_s, hours, ramp_demand = True, 3300.0, 2.5, "mainline"
    #initial_middle_s, max_middle_s = 2600.0, 6300.0
    initial_middle_s, max_middle_s = 1000.0, 6300.0
    lanes = [-1, -2, -3, -4, -5]
    # Calibrated per-class SUMO drivers (docstring). class_params.json holds every stage
    # finished so far (classes not yet calibrated keep the init values); a finished stage's
    # class_params_after_cls<k>.json works too. None = FD-derived single-type drivers.
    #idm_class_params_file = "run_data/sumo_idm_lc_classes_rs24_cw05/class_params.json"
    # idm_class_params_file = "run_data/sumo_idm_lc_classes_rs22_cw05_p25_cplmetanet_data/class_params_after_cls3.json"
    # the finished run (all six class stages; train_rs22_cw05_p25_cplmetanet.sh, --face-flux data)
    # idm_class_params_file = "run_data/sumo_idm_lc_classes_live_cw05_p25_cplmetanet_data_gapclass/class_params.json"
    # the same file, copied out of run_data/ by sumo_calibration.sh
    idm_class_params_file = "config_full/2026/sumo_idm_classes.json"
    # with open(f"config_full/{day}.json", "r") as f:
    with open(day_config_path(day), "r") as f:
        config = json.load(f)
    # with open(result_file) as f:
    #     result = json.load(f)
    dataset = config["storage_locations"]["simulation_dataset"]
    # net, _, _ = metanet_lanes_full.load_lane_network(config, [road])
    # params = metanet_lanes_full.per_lane_params_from_result(Network.from_dict(net), result)
    net, _, _ = metanet_lanes_full.load_lane_network(config, roads)
    network = Network.from_dict(net)
    params = {}
    for rid, path in result_files.items():
        with open(path) as f:
            params.update(metanet_lanes_full.per_lane_params_from_result(network, json.load(f)))
    # sim, steps = metanet_lanes_full.build_lane_simulation(config, params, roads=[road], ...)
    # sim, steps = metanet_lanes_full.build_lane_simulation(config, params, roads=roads, offset_s=offset_s,
    #                                                       hours=hours, record_rollout=True,
    #                                                       origin_queue=origin_queue, lateral=True)
    sim, steps = metanet_lanes_full.build_lane_simulation(config, params, roads=roads, offset_s=offset_s,
                                                          hours=hours, record_rollout=True,
                                                          origin_queue=origin_queue, lateral=True,
                                                          ramp_demand=ramp_demand)
    sim.min_cell_length = 100.0
    start_time = sim.current_time

    gt = GroundTruthStore.from_parquet(os.path.join(dataset, "micro.parquet"), os.path.join(dataset, "macro.parquet"))
    fd_p = canonical_params()  # the coupler's spawn spacing and speed caps, as run_demo_sumo_full
    triangular_fd = TriangularFD(v_f=fd_p['v_f'], w=fd_p['w'], rho_j=fd_p['rho_j'])

    # def make_coupler(desired_time):
    #     return I24SumoCouplerFull(
    #         gt, dt=time_step, fd=triangular_fd, lanes=lanes, mapping=config, hero_road=road,
    #         desired_time=desired_time, desired_s=initial_middle_s, visible_window=150.0, ghost_window=0.0,
    #         step_length=0.1, seed=42, gui=False, verbose=True, net_file=config["network"]["sumo_net"],
    #         network_meta_path=os.path.join(dataset, "network_meta.json"),
    #     )
    n_coupler = [0]
    if idm_class_params_file is not None:
        import tempfile
        import sumo_idm_calibration as sic
        from sim_calibration_sumo_idm_lc import load_class_params
        from vehicle_classes import load_tables
        # as sumo_idm_calibration.run_sample/_run_sample with class_params
        class_params = load_class_params(idm_class_params_file)
        flat_params = sic.flatten_class_params(class_params)
        class_tables = load_tables(day)
        vtype_file = sic.write_class_vtype_file(class_params, os.path.join(
            tempfile.mkdtemp(prefix="sumo_demo_"), "vtype_classes.add.xml"))
        CalibCoupler = sic._calib_classes()[1]
        print("SUMO drivers: per-class calibrated from", idm_class_params_file)
        for k in sorted(class_params):
            print(f"  cls{k}:", {n: round(v, 3) for n, v in class_params[k].items()})

    def make_coupler(desired_time):
        n_coupler[0] += 1
        common = dict(dt=time_step, fd=triangular_fd, lanes=lanes, mapping=config, hero_road=road,
                      desired_time=desired_time, desired_s=initial_middle_s, visible_window=150.0,
                      ghost_window=0.0, step_length=0.1, seed=42, gui=False, verbose=True,
                      net_file=config["network"]["sumo_net"],
                      network_meta_path=os.path.join(dataset, "network_meta.json"))
        if idm_class_params_file is None:
            return I24SumoCouplerFull(gt, **common)
        # class_vtypes={} (not None): vehicles keep their class vType's values (no FD
        # per-vehicle overrides, no spawn-gap minGap); a fresh class seed per bubble
        return CalibCoupler(gt, **common, additional_file=vtype_file, calib_params=flat_params,
                            vehicle_classes=class_tables, class_seed=42 * 1000 + n_coupler[0],
                            class_params=class_params, class_vtypes={}, coupling="metanet")

    def make_bridge(coupler):
        return I24MicroSimBridgeFull(sim=sim, road_id=road, initial_middle_s=initial_middle_s, margin_s=150.0,
                                     max_middle_s=max_middle_s, micro_coupler=coupler,
                                     bridge_callback_name="bridge_step")

    bridge = make_bridge(make_coupler(start_time))
    sim.current_bridge = bridge  # for headless checks (claude_debug_junk_folder/metanet_coupling_check.py)
    bridge_time_step = 600.0
    current_bridge_iteration = 1

    def update_bridge_callback(current_time, resolution):
        nonlocal bridge
        nonlocal current_bridge_iteration
        if (current_time - start_time) >= bridge_time_step * current_bridge_iteration:
            if bridge.running:
                bridge.destroy()
            current_bridge_iteration += 1
            bridge = make_bridge(make_coupler(sim.current_time))
            sim.current_bridge = bridge
            print("Bridge reset!")
    sim.register_poststep_callback(update_bridge_callback, "bridge_restart")
    for i in range(steps):
        sim.step()
        if i % 100 == 0:
            print(i)
    print("origin queues at the end (vehicles):", {k: round(v) for k, v in sim.origin_queues.items()})

    polyline = sim.network.roads[road].left_polyline
    heading_deg = math.degrees(math.atan2(polyline[-1][1] - polyline[0][1], polyline[-1][0] - polyline[0][0]))
    run_app(sim, rotation_deg=180.0 - heading_deg)


def run_demo_metanet_full_100m():
    """Pure METANET on the full corridor with the arXiv:2605.23042-style calibration.

    The lane-collapsed full-corridor network (simulation_dataset_full/<day>/
    network_metanet.json, 100 m cells, lambda per cell) at a 2 s step, run over the
    calibration window (8-9 AM, config time_origin + 7200 s). Parameters come
    straight from sim_calibration_metanet_full.py results for the same day, one per
    mainline road (no promotion to metanet_params_full.json, no dataset rebuild):
    each cell takes its 400 m segment's values, ramps their mainline's median.
    Boundaries are METANET's (sim_calibration_metanet.install_boundary_conditions):
    upstream demand + speed at every inlet -- the mainline ends and the on-ramps,
    which carry the measured ramp data rather than the calibration's estimated
    ramp flows -- and the measured density held at every outlet. The calibration
    grid was 400 m / 10 s, so this is a different discretisation of the same model.
    """
    import sim_calibration_metanet
    import metanet_params_full

    day = "2022-11-30"
    time_step = 2.0
    results_dir = "run_data/calibration_metanet_full"
    result_files = [os.path.join(results_dir, f"{day}_road{rid}_SV_TV.json") for rid in ("1", "2")]
    with open(f"config_full/{day}.json", "r") as f:
        config = json.load(f)
    dataset = config["storage_locations"]["simulation_dataset"]
    start_time = config["time_origin"] + 7200.0

    from simulation import Network
    network = Network.from_json(os.path.join(dataset, "network_metanet.json"))
    with open(os.path.join(dataset, "network_metanet_meta.json")) as f:
        lanes_per_cell = json.load(f)["lanes_per_cell"]
    ramp_mainline = {rid: r["mainline_road"] for rid, r in config["road_data"].items() if "mainline_road" in r}
    table = metanet_params_full.table_from_results(result_files)
    per_cell = metanet_params_full.per_cell_params_from_table(network, table, lanes_per_cell, ramp_mainline)
    model = METANETModel(params=next(iter(per_cell.values())), per_cell_params=per_cell)
    sim = Simulation(network=network, time_resolution=time_step, origin_time=start_time, macro_model=model)
    sim.record_rollout = True
    for warning in model.stability_report(sim)[:5]:
        print("stability:", warning)

    gt = GroundTruthStore.from_parquet(None, os.path.join(dataset, "macro_metanet.parquet"))
    sim.initialize_from_ground_truth(gt, time_value=start_time, drives_boundaries=False)
    # Seed the speed state from the data too, not from V[rho].
    series = sim_calibration_metanet.MacroSeries(gt)
    v0 = series.velocity[series.nearest(start_time)]
    for road_id, road in network.roads.items():
        for cell in road.cells.values():
            if (road_id, cell.cell_id) in v0:
                cell.velocity = float(v0[(road_id, cell.cell_id)])
    sim_calibration_metanet.install_boundary_conditions(sim, model, gt)

    for i in range(1800):  # the calibration hour
        sim.step()
        if i % 100 == 0:
            print(i)

    polyline = sim.network.roads["2"].left_polyline
    heading_deg = math.degrees(math.atan2(polyline[-1][1] - polyline[0][1], polyline[-1][0] - polyline[0][0]))
    run_app(sim, rotation_deg=180.0 - heading_deg)


if __name__ == "__main__":
    run_demo_sumo_metanet_lanes_full()
    # run_demo_metanet_full()
    # run_demo_metanet_lanes_full()
    # run_demo_sumo_full()
    #run_demo_sumo()
