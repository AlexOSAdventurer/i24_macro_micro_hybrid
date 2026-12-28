#!/bin/bash
# Per-day per-lane METANET calibration of the live density-corrected days: stage 11 (metanet_lanes) of
# simulation_dataset_full.py, one background build per day (each one core, ~3-4 GB, ~8 h per road), then
# its automatic evaluation on every live _dc day. (Replaces the 2022 run catalogue now in
# archive/metanet/metanet_calibration.sh.)
#
# Run inside the container:
#     ./metanet_calibration.sh                          # every config_full/2026/*_dc.json day
#     ./metanet_calibration.sh 2026-12-02 2026-12-07    # those days (with or without the _dc suffix)
#     ROADS="1 2" ./metanet_calibration.sh ...          # roads to calibrate, one after another (default 2)
#     RECALIBRATE=1 ./metanet_calibration.sh ...        # rerun days that already have a result / a started run
#     DRY_RUN=1 ./metanet_calibration.sh ...            # print the commands only
#
# Per day, in simulation_dataset_full/<year>/<day>_dc/:
#     metanet_lanes_road<R>.json         the parameters (what the demos read)
#     metanet_lanes_road<R>_meta.json    command, recipe, bounds, run time, per-day free-running eq. 5
#     metanet_lanes_road<R>_eval.json    the evaluator's full report (own day + the other live days)
#     metanet_lanes/                     the calibrator's run folder (checkpoints, road<R>.log, road<R>_eval.log)
# The launcher's own output goes to run_data/metanet_calibration/<day>_dc.log. A day with a result is
# skipped (and only evaluated if it has no evaluation yet), so rerunning this script is safe.
set -e
cd /workspaces/i24motion_macro_micro

CORES=5
ROADS=${ROADS:-2}
YEAR_DIR=config_full/2026
LOG_DIR=run_data/metanet_calibration

if [ $# -eq 0 ]; then
    DAYS=$(ls $YEAR_DIR/*_dc.json | xargs -n1 basename | sed 's/\.json$//')
else
    DAYS=$(for d in "$@"; do echo "${d%_dc}_dc"; done)
fi

EXTRA=""
[ -n "$RECALIBRATE" ] && EXTRA="--recalibrate"

mkdir -p $LOG_DIR
for DAY in $DAYS; do
    CONFIG=config_full/${DAY:0:4}/$DAY.json
    if [ ! -f $CONFIG ]; then
        echo "$CONFIG missing (run the macro_corrected stage of ${CONFIG%_dc.json}.json first)" >&2
        exit 1
    fi
    CMD="python3.12 -u simulation_dataset_full.py build --configs $CONFIG --stages metanet_lanes --workers $CORES --metanet-roads $ROADS $EXTRA"
    if [ -n "$DRY_RUN" ]; then
        echo "$CMD >> $LOG_DIR/$DAY.log 2>&1 &"
        continue
    fi
    nohup $CMD >> $LOG_DIR/$DAY.log 2>&1 &
    echo "$DAY: pid $! -> $LOG_DIR/$DAY.log"
done
