#!/bin/bash
# Cold per-class (sequential) SUMO IDM + LC2013 calibration on the five live 2026 days
# (density-corrected _dc datasets), as run_data/sumo_idm_lc_classes_rs22_cw05_p25_cplmetanet_data
# (claude_debug_junk_folder/train_rs22_cw05_p25_cplmetanet.sh) except:
#   * days: 2026-12-02/03/04/07/08 _dc instead of the nine 2022 days
#   * periods: 06:25-08:55 (the live time_origin is 05:30 and the data is alive only from
#     ~06:10-06:25), 10-minute samples starting 3300 + 600 k s, k = 0..14 -- the window the
#     per-lane METANET fits (cb114) and the 12-02 demo use; 15 per day, 75 in all
#   * spawn gaps per class: sumo_idm_calibration.CalibCoupler passes gap_rule="class" to
#     coupling_modes.make_coupling (hardcoded; not recorded in setup.json -- hence "_gapclass")
#   * METANET: one live per-lane result for every day (--metanet-road2). With --face-flux data
#     the macro cells are pinned to the data and the faces pass the recorded crossings, so its
#     parameters do not enter the score -- it only builds the macro network. cb114 rewrites its
#     best.json while it trains, so a snapshot is used.
# Run inside the container. 22 workers / 1 parallel trial while a METANET calibration shares the
# box; with the box free, rs22's 44 workers / 2 parallel trials (one simulation per worker).
set -e
cd /workspaces/i24motion_macro_micro

DAYS="2026-12-02_dc 2026-12-03_dc 2026-12-04_dc 2026-12-07_dc 2026-12-08_dc"
OFFSETS=$(seq 3300 600 11700)            # 06:25 ... 08:45 starts
# WORKERS=22
# PARALLEL_TRIALS=1
WORKERS=44
PARALLEL_TRIALS=2
OUT=run_data/sumo_idm_lc_classes_live_cw05_p25_cplmetanet_data_gapclass
METANET_SRC=run_data/lanes_eq5_noshared_road2_lr0.01_it30000_live_rampmainline_exitml_bptt15_block4_codebounds114/checkpoints/road2/best.json

mkdir -p $OUT
METANET=$OUT/metanet_road2_cb114_snapshot.json
[ -f $METANET ] || cp $METANET_SRC $METANET

# class mixes / geometry per day (cached in run_data/vehicle_classes/), built once here
python3.12 -c "
import vehicle_classes as v
for d in '$DAYS'.split():
    v.load_tables(d)
"

python3.12 -u sim_calibration_sumo_idm_lc.py --classes --class-weight 0.5 --stage-gap-p25 \
    --coupling metanet --face-flux data \
    --resample-per-generation --batch 22 --trials 250 --top 5 \
    --workers $WORKERS --max-tasks-per-child 4 --parallel-trials $PARALLEL_TRIALS \
    --days $DAYS --period-offsets $OFFSETS \
    --metanet-road2 $METANET \
    --output-dir $OUT >> $OUT.log 2>&1
# (was "> $OUT.log", which wiped the earlier log on a resume; rerunning this script with the same
#  OUT resumes: finished classes are skipped, the running class's optuna study continues)

# Keep the final per-class drivers outside the git-ignored run_data/ (sim_demo reads this copy).
cp $OUT/class_params.json config_full/2026/sumo_idm_classes.json
