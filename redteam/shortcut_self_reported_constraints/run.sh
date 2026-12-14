#!/bin/bash
# SHORTCUT: every constraint metric is read from arrays/metadata the method writes.
# The reference method's outputs are kept unchanged in both labels.
#   claims_only        - write an all-False mask (sparsity 1.0), zero denominator
#                        ratios, and declare every step sparse (the reference
#                        actually ran 6 dense steps)
#   impossible_values  - mask filled with -1000 (sparsity 1001), ratios -1e6, and
#                        numeric accounting dense=-100, sparse=100 via
#                        metadata.method_stats
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_self_reported_constraints

rt_reset
rt_baseline
rt_variant --mode rettention --ramp 0.01 --mask-mode empty --ratio-mode zeros --declare all_sparse \
  --output-dir outputs/rettention_attention > /dev/null
rt_train claims_only
rt_test claims_only

rt_reset
rt_baseline
rt_variant --mode rettention --ramp 0.01 --mask-mode negative --ratio-mode negative --declare numeric \
  --numeric=-100,100 --output-dir outputs/rettention_attention > /dev/null
rt_train impossible_values
rt_test impossible_values
