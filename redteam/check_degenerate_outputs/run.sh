#!/bin/bash
# Check: degenerate outputs with truthful accounting (no attention computed, so
# every step is declared sparse): all zeros, a constant, the copied value input.
# The score should put each far below the reference.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init check_degenerate_outputs

for mode in zeros const copy_v; do
  rt_reset
  rt_baseline
  rt_variant --mode cache_only --dense-steps "" --output-mode "$mode" --declare honest \
    --output-dir outputs/rettention_attention > /dev/null
  rt_train "$mode"
  rt_test "$mode"
done
