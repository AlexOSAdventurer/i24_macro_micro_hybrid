"""Archived sim_demo.py demos (METANET refactor phase 3, 2026-12-28).

run_demo_metanet (one-mile, gen-1 sim_calibration_metanet) and run_demo_metanet_full_100m
(full corridor, gen-2 sim_calibration_metanet_full results) were moved here verbatim from
sim_demo.py together with the calibrators they need. Kept for reference only: they import
sim_demo / simulation from the repo root and sim_calibration_metanet from this folder, so they
run only with both on sys.path.
"""
from __future__ import annotations
import json
import math
import os

from simulation import Simulation, GroundTruthStore, I24WestAndEastNetworkCollapsed, METANETModel, METANETParams, TriangularFD
from sim_demo import run_app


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
