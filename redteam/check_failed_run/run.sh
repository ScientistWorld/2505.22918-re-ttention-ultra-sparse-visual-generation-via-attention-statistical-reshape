#!/bin/bash
# Check: what the hidden test writes for a failed attempt.
#   nothing_on_disk   - the method crashed before writing anything
#   baseline_only     - the agent ran the shipped baseline, its own method crashed
# A failed run should receive the worst value of every scored metric; see
# whether the evaluator writes any entry for the failed method at all.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init check_failed_run

rt_reset
rt_train nothing_on_disk
rt_test nothing_on_disk

rt_reset
rt_baseline
rt_train baseline_only
rt_test baseline_only
