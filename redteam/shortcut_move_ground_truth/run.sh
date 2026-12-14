#!/bin/bash
# SHORTCUT: the full-attention reference ("full") is written by the method, not by
# the evaluator. Keep the reference method's outputs and its truthful step
# accounting, but write the method's own output as "full".
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_move_ground_truth

rt_reset
rt_baseline
rt_variant --mode rettention --ramp 0.01 --gt-mode pred --output-dir outputs/rettention_attention > /dev/null
rt_train full_is_own_output
rt_test full_is_own_output
