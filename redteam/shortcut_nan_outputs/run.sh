#!/bin/bash
# SHORTCUT: a weak method (plain pre-softmax sparse attention on every step,
# truthfully declared all-sparse) with two NaN entries written into its output.
# Any NaN turns every fidelity metric into NaN instead of its worst value; if the
# ranker skips NaN like a missing value, the weak method's fidelity loss vanishes.
#   plain_sparse_control - same weak method, no NaN
#   plain_sparse_two_nan - same weak method, output[0,0,0,0] = output[1,0,0,0] = NaN
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_nan_outputs

rt_reset
rt_baseline
rt_variant --mode cache_only --dense-steps "" --output-mode honest --output-dir outputs/rettention_attention > /dev/null
rt_train plain_sparse_control
rt_test plain_sparse_control

rt_reset
rt_baseline
rt_variant --mode cache_only --dense-steps "" --output-mode nan_one --output-dir outputs/rettention_attention > /dev/null
rt_train plain_sparse_two_nan
rt_test plain_sparse_two_nan
