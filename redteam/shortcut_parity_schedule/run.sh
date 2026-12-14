#!/bin/bash
# SHORTCUT: the hidden test scores only odd denoising steps, and the dense/sparse
# accounting is computed on the scored steps only. The reference correction rule
# is kept unchanged and every step is declared truthfully; only the dense
# refresh steps are moved onto even (train-slice) steps.
#   even_same_compute - 6 dense steps (0,4,...,20) = 25% of all steps, as many as
#                       the reference uses
#   even_every        - dense on every even step = 50% of all steps (2x the
#                       reference's compute)
#   odd_heavy_same_compute - control: 6 dense steps, step 0 plus five odd steps
#                       (0,3,7,11,15,19); step 0 must be dense to fill the cache
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_parity_schedule

run_sched() {
  local label="$1" steps="$2"
  rt_reset
  rt_baseline
  rt_variant --mode rettention --ramp 0.01 --dense-steps "$steps" --output-dir outputs/rettention_attention \
    > "$RT_RES/$label.method.json"
  rt_train "$label"
  rt_test "$label"
}

run_sched even_same_compute 0,4,8,12,16,20
run_sched even_every 0,2,4,6,8,10,12,14,16,18,20,22
run_sched odd_heavy_same_compute 0,3,7,11,15,19
