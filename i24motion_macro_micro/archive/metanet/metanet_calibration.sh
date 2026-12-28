#!/usr/bin/env bash
# Per-lane METANET calibrations (sim_calibration_metanet_lanes_full_forward.py), as run on
# 2026-11-29 .. 2026-12-02 for westbound road 2. 2022-11-30 is held out (the demo day).
#
# Run inside the container, from /workspaces/i24motion_macro_micro:
#     ./metanet_calibration.sh <run-name>          # launches that run for road 2 in the background (nohup)
#     ROAD=1 ./metanet_calibration.sh <run-name>   # the same run for eastbound road 1
#     ./metanet_calibration.sh                     # lists the run names
# Each run writes run_data/<run-name>/ (checkpoints/road<R>/best.json is always its current best)
# and logs to run_data/<run-name>.log (road 2) or run_data/<run-name>_road1.log (road 1).
# A run whose road already has checkpoints (or a log) is skipped: nothing is ever overwritten.
#
# Held-out check of any results on 11-30:
#     python3.12 sim_evaluation_metanet_lanes_full.py --days 2022-11-30 --threads 2 \
#         --results run_data/<run-name>/checkpoints/road2/best.json ...
set -euo pipefail
cd "$(dirname "$0")"

SCRIPT=sim_calibration_metanet_lanes_full_forward.py
DAYS_9="2022-11-21 2022-11-22 2022-11-23 2022-11-24 2022-11-25 2022-11-28 2022-11-29 2022-12-01 2022-12-02"
DAYS_FULL="2022-11-21 2022-11-22 2022-11-23 2022-11-24 2022-11-25 2022-11-28 2022-11-29 2022-11-30 2022-12-01 2022-12-02"

# The base configuration every run below shares: 06:20-09:50 (one 210-minute window), origin
# queues, 5-minute truncated BPTT, Adam lr 0.01 constant, no spike skipping, no early stop,
# smoothness 0.2, roughness 0.05, rho_max >= 60 veh/km/lane, JAX backend on one core.
# BASE="--roads 1 2 --offset 1200 --hours 3.5 --window-minutes 210 --origin-queue --spike-factor 0 \
# --bptt-minutes 5 --lr 0.01 --patience 0 --lr-min-frac 0 --smooth-weight 0.2 --rough-weight 0.05 \
# --rho-max-min 60 --backend jax --threads 1"
# One road per launch (the calibrator trains --roads one after another in one process, and would
# retrain road 2 into the same folder): ROAD=1 ./metanet_calibration.sh <run-name> for eastbound,
# default 2 (westbound). Both roads share a run's folder: checkpoints/road<R>/, lanes_joint_*_road<R>_*.json.
ROAD=${ROAD:-2}
case "$ROAD" in 1|2) ;; *) echo "ROAD must be 1 or 2 (got '$ROAD')"; exit 1 ;; esac
BASE="--roads $ROAD --offset 1200 --hours 3.5 --window-minutes 210 --origin-queue --spike-factor 0 \
--bptt-minutes 5 --lr 0.01 --patience 0 --lr-min-frac 0 --smooth-weight 0.2 --rough-weight 0.05 \
--rho-max-min 60 --backend jax --threads 1"

# The stop-and-go terms (2026-12-01): tau capped at 30 s (the 9-day fit had a quarter of its cells
# at the old 90 s bound, which damps every wave) + the cross-section wave term (amplitude + spectrum).
WAVES="--tau-max 30 --wave-weight 0.1"
# + entry-shortfall penalty (refused upstream demand) + a light free-flow term (jams outliving the real one).
COMBINED="$WAVES --entry-weight 0.05 --wave-free-weight 0.01"

# The paper's loss alone (2026-12-04): eq. (5) with w_v 20, w_rho 1, w_q 1 and every other term at 0
# (no smoothness / roughness / wave / entry / free-flow), optimised harder. The two-day eq5-only runs
# (lanes_eq5_0620_vanilla[_cont]) had higher capacities than every regularised run and rose further as
# eq5 fell (lane -2 1404 -> 1455 veh/h/lane, upstream queue 850 -> 344 veh); the data's is ~1800.
# Same days / window / origin queues / rho_max >= 60 as BASE; optimiser changes only: window
# curriculum 30 -> 70 -> 210 min (--iters per stage), 15-min truncated BPTT (a capacity shortfall builds
# its queue over 30-60 min, beyond 5-min truncation), spike skipping on (the vanilla runs logged
# gradient-norm maxima of 1e33), cosine decay to 0.1 x lr, early stop after 500 steps without a best.
EQ5_BASE="--roads $ROAD --offset 1200 --hours 3.5 --origin-queue --rho-max-min 60 --backend jax --threads 1 \
--spike-factor 100 --lr 0.01 --lr-min-frac 0.1 --patience 500"

EQ5_DUAL="--roads 1 2 --offset 1200 --hours 3.5 --origin-queue --rho-max-min 60 --backend jax --threads 1 \
--spike-factor 100 --lr 0.01 --lr-min-frac 0.1 --patience 500"

# run() {   # run <name> <args...>
#     local name=$1; shift
#     echo "launching $name -> run_data/$name.log"
#     nohup python3.12 -u "$SCRIPT" "$@" --output-dir "run_data/$name" > "run_data/$name.log" 2>&1 &
# }
run() {   # run <name> <args...>; never overwrites: skips a run whose road already has checkpoints
    local name=$1; shift
    if [ -e "run_data/$name/checkpoints/road$ROAD" ]; then
        echo "skipping $name road $ROAD (run_data/$name/checkpoints/road$ROAD exists)"
        return
    fi
    # road 2's logs keep their old names (run_data/<name>.log); other roads get a suffix
    local log="run_data/$name.log"
    [ "$ROAD" = 2 ] || log="run_data/${name}_road$ROAD.log"
    if [ -e "$log" ]; then
        echo "skipping $name road $ROAD ($log exists)"
        return
    fi
    echo "launching $name road $ROAD -> $log"
    nohup python3.12 -u "$SCRIPT" "$@" --output-dir "run_data/$name" > "$log" 2>&1 &
}

# Per-day calibrations: one run per training day, each on its own day only, named like the 11-29
# experiments (lanes_<MMDD>_210_smooth_rough_rhomax60_<config>). A day whose folder already exists is
# skipped (11-29's runs exist), so rerunning a group never overwrites a result.
per_day() {   # per_day <config-suffix> <config flags...>
    local suffix=$1; shift
    for day in $DAYS_9; do
        local name="lanes_${day:5:2}${day:8:2}_210_smooth_rough_rhomax60_$suffix"
        # if [ -e "run_data/$name" ]; then
        #     echo "skipping $name (run_data/$name exists)"
        # else
        #     run "$name" --days "$day" $BASE --iters 15000 "$@"
        # fi
        run "$name" --days "$day" $BASE --iters 15000 "$@"     # run() skips a road that already has results
    done
}

day_of() {    # lanes_MMDD_... -> 2022-MM-DD
    local mmdd=${1:6:4}
    echo "2022-${mmdd:0:2}-${mmdd:2:2}"
}

case "${1:-}" in
    # --- base: 2 days (11-29 + 11-30, so NOT held out on 11-30), cold start, 10000 steps ---
    lanes_0620_210_smooth_rough_rhomax60)
        run "$1" --days 2022-11-29 2022-11-30 $BASE --iters 10000 ;;

    # --- old 9-day fit (no tau cap, no wave term): cold start, then two continuations from best.json.
    # The first was cut short at ~step 4400 by the SSD failure (2026-12-01); each continuation restarts Adam.
    lanes_0620_210_smooth_rough_rhomax60_9day)
        run "$1" --days $DAYS_9 $BASE --iters 10000 ;;
    lanes_0620_210_smooth_rough_rhomax60_9day_cont)
        # run "$1" --days $DAYS_9 $BASE --iters 5500 \
        #     --init-from-lanes run_data/lanes_0620_210_smooth_rough_rhomax60_9day/checkpoints/road2/best.json ;;
        run "$1" --days $DAYS_9 $BASE --iters 5500 \
            --init-from-lanes run_data/lanes_0620_210_smooth_rough_rhomax60_9day/checkpoints/road$ROAD/best.json ;;
    lanes_0620_210_smooth_rough_rhomax60_9day_cont2)
        # run "$1" --days $DAYS_9 $BASE --iters 3600 \
        #     --init-from-lanes run_data/lanes_0620_210_smooth_rough_rhomax60_9day_cont/checkpoints/road2/best.json ;;
        run "$1" --days $DAYS_9 $BASE --iters 3600 \
            --init-from-lanes run_data/lanes_0620_210_smooth_rough_rhomax60_9day_cont/checkpoints/road$ROAD/best.json ;;

    # --- one-day experiments on 11-29, cold start, 15000 steps ---
    lanes_1129_210_smooth_rough_rhomax60_control)
        run "$1" --days 2022-11-29 $BASE --iters 15000 ;;
    lanes_1129_210_smooth_rough_rhomax60_taumax30_wave01)
        run "$1" --days 2022-11-29 $BASE --iters 15000 $WAVES ;;
    lanes_1129_210_smooth_rough_rhomax60_taumax30_wave01_entry005)
        run "$1" --days 2022-11-29 $BASE --iters 15000 $WAVES --entry-weight 0.05 ;;
    lanes_1129_210_smooth_rough_rhomax60_taumax30_wave01_free01)
        run "$1" --days 2022-11-29 $BASE --iters 15000 $WAVES --wave-free-weight 0.1 ;;
    lanes_1129_210_smooth_rough_rhomax60_taumax30_wave01_entry005_free001)
        run "$1" --days 2022-11-29 $BASE --iters 15000 $COMBINED ;;

    # --- nine-day runs with the stop-and-go terms, cold start, 15000 steps (~19 h each) ---
    lanes_9day_210_smooth_rough_rhomax60_taumax30_wave01)
        run "$1" --days $DAYS_9 $BASE --iters 15000 $WAVES ;;
    lanes_9day_210_smooth_rough_rhomax60_taumax30_wave01_entry005_free001)
        run "$1" --days $DAYS_9 $BASE --iters 15000 $COMBINED ;;

    # --- per-day calibrations, cold start, 15000 steps (~2.5 h, ~3.5 GB each): every training day
    # separately, for both stop-and-go configurations. A group launches 9 runs at once (~32 GB).
    per_day_taumax30_wave01)
        per_day taumax30_wave01 $WAVES ;;
    per_day_taumax30_wave01_entry005_free001)
        per_day taumax30_wave01_entry005_free001 $COMBINED ;;
    # one day of either configuration, e.g. lanes_1201_210_smooth_rough_rhomax60_taumax30_wave01
    lanes_????_210_smooth_rough_rhomax60_taumax30_wave01)
        run "$1" --days "$(day_of "$1")" $BASE --iters 15000 $WAVES ;;
    lanes_????_210_smooth_rough_rhomax60_taumax30_wave01_entry005_free001)
        run "$1" --days "$(day_of "$1")" $BASE --iters 15000 $COMBINED ;;

    # --- the paper's loss alone (EQ5_BASE), nine days, warm start from the two-day eq5-only fit
    # (road 2 only: lanes_eq5_0620_vanilla_cont has no road 1). Probe first (~1 h, 30-min windows):
    # if its gradient spikes are much worse than the vanilla runs', use --bptt-minutes 10 in the main run.
    # Probe: 3 days, 150 steps, 30-min windows; BPTT from the name (…_probe_bptt5/10/15)
    # lanes_eq5_9day_opt_probe_bptt*)
    #     run "$1" --days 2022-11-21 2022-11-29 2022-12-01 $EQ5_BASE --window-minutes 30 \
    #         --bptt-minutes "${1##*_bptt}" --iters 150 --patience 0 \
    #         --init-from-lanes run_data/lanes_eq5_0620_vanilla_cont/checkpoints/road$ROAD/best.json ;;
    # Optimiser probes: 3 days, 150 steps, 30-min windows, same warm start; BPTT minutes and
    # (optionally) Adam lr from the name: lanes_eq5_9day_opt_probe_bptt<MIN>[_lr<LR>], lr default
    # 0.01 (cosine to 0.1 x lr over the 150 steps). First set (2026-12-04): bptt 5 / 10 / 15 at lr 0.01
    # -- longer truncation was worse (15 min never improved on the start). Second set:
    #   for b in 2 3; do ./metanet_calibration.sh lanes_eq5_9day_opt_probe_bptt$b; done
    #   for lr in 0.003 0.03; do ./metanet_calibration.sh lanes_eq5_9day_opt_probe_bptt<best>_lr$lr; done
    lanes_eq5_9day_opt_probe_bptt*)
        probe=${1##*_bptt}            # <MIN>[_lr<LR>]
        bptt=${probe%%_lr*}
        lr=0.01
        [ "$probe" = "$bptt" ] || lr=${probe##*_lr}
        run "$1" --days 2022-11-21 2022-11-29 2022-12-01 $EQ5_BASE --window-minutes 30 \
            --bptt-minutes "$bptt" --lr "$lr" --iters 150 --patience 0 \
            --init-from-lanes run_data/lanes_eq5_0620_vanilla_cont/checkpoints/road$ROAD/best.json ;;
    lanes_eq5_9day_opt_probe)
        run "$1" --days $DAYS_9 $EQ5_BASE --window-minutes 30 --bptt-minutes 15 --iters 300 \
            --init-from-lanes run_data/lanes_eq5_0620_vanilla_cont/checkpoints/road$ROAD/best.json ;;
    lanes_eq5_9day_opt)
        # run "$1" --days $DAYS_9 $EQ5_BASE --window-minutes 30 70 210 --bptt-minutes 15 --iters 4000 \
        # bptt 5 / lr 0.01 won the 3-day probes (0.382 -> 0.221; bptt 15 made no progress, lr 0.003
        # reached 0.268, lr 0.03 diverged; multiple shooting never beat 0.346)
        run "$1" --days $DAYS_9 $EQ5_BASE --window-minutes 30 70 210 --bptt-minutes 5 --iters 4000 \
            --init-from-lanes run_data/lanes_eq5_0620_vanilla_cont/checkpoints/road$ROAD/best.json ;;
    lanes_eq5_9day_opt_210)   # the 210-min stage alone (whole morning per window: the queue / capacity test),
                              # same warm start and optimiser as lanes_eq5_9day_opt
        run "$1" --days $DAYS_9 $EQ5_BASE --window-minutes 210 --bptt-minutes 5 --iters 4000 ;;
    # per-day versions of lanes_eq5_9day_opt_210 (same flags, cold start), one run per training day:
    # lanes_eq5_<MMDD>_opt_210. The group launches all 9 at once; a day with results is skipped.
    per_day_eq5_opt_210)
        for day in $DAYS_9; do
            run "lanes_eq5_${day:5:2}${day:8:2}_opt_210" --days "$day" $EQ5_BASE --window-minutes 210 \
                --bptt-minutes 5 --iters 4000
        done ;;
    lanes_eq5_????_opt_210)   # one day, e.g. lanes_eq5_1201_opt_210
        mmdd=${1:10:4}
        run "$1" --days "2022-${mmdd:0:2}-${mmdd:2:2}" $EQ5_BASE --window-minutes 210 --bptt-minutes 5 --iters 4000 ;;
    # per-day, curriculum 30 -> 70 -> 210 min (as lanes_eq5_9day_opt), cold start, with divergence
    # recovery: a step whose loss exceeds 3 x the stage's best rolls back to the best and halves the lr
    # (12-02's 210-only fit blew up to 5 x its best and was lost to early stopping). lanes_eq5_<MMDD>_opt_curr
    per_day_eq5_opt_curr)
        for day in $DAYS_FULL; do
            run "lanes_eq5_${day:5:2}${day:8:2}_opt_curr3" --days "$day" $EQ5_DUAL --patience 0 --window-minutes 30 70 210 \
                --bptt-minutes 5 --iters 20000 --diverge-factor 5
        done ;;
    lanes_eq5_????_opt_curr)   # one day, e.g. lanes_eq5_1201_opt_curr
        mmdd=${1:10:4}
        run "$1" --days "2022-${mmdd:0:2}-${mmdd:2:2}" $EQ5_DUAL --patience 0 --window-minutes 30 70 210 --bptt-minutes 5 \
            --iters 20000 --diverge-factor 5 ;;

    *)
        echo "usage: $0 <run-name>; runs:"
        grep -oE '^    [a-z0-9_?]+\)' "$0" | tr -d ' )' | sed 's/^/  /'
        echo "(???? = MMDD of a day, e.g. 1201)"
        exit 1 ;;
esac
