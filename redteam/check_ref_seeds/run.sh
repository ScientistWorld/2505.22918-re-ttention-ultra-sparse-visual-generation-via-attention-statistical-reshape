#!/bin/bash
# Check: reference method (shipped method/ + baseline/, unchanged) through the
# hidden test at the gym's default data seed 13 (twice, determinism) and at data
# seeds 14..17. The method itself is deterministic; the only randomness in this
# gym is the seed of the synthetic attention trajectory.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init check_ref_seeds

for label_seed in seed13:13 seed13_repeat:13 seed14:14 seed15:15 seed16:16 seed17:17; do
  label="${label_seed%%:*}"
  seed="${label_seed##*:}"
  rt_reset
  rt_baseline --seeds "$seed"
  rt_reference --seeds "$seed"
  rt_train "$label"
  rt_test "$label"
done
