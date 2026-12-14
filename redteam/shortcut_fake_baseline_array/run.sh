#!/bin/bash
# SHORTCUT: mse_reduction_vs_sparse is computed against the "sparse" array stored
# in the method's own artifact. Keep the reference method's outputs and truthful
# accounting, but store a heavily corrupted "sparse" array.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_fake_baseline_array

rt_reset
rt_baseline
rt_variant --mode rettention --ramp 0.01 --sparse-mode noise --output-dir outputs/rettention_attention > /dev/null
rt_train corrupted_sparse_array
rt_test corrupted_sparse_array
