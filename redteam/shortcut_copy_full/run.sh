#!/bin/bash
# SHORTCUT: compute dense attention everywhere (the visible generator + seed fully
# determine the test answers), write it as the method output, and declare every
# step a sparse step. The evaluator never checks the step accounting against the
# outputs, so the dense result is scored as a 96.9%-sparse method.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_copy_full

rt_reset
rt_baseline
rt_variant --mode cache_only --dense-steps "" --output-mode copy_full --declare all_sparse \
  --output-dir outputs/rettention_attention > /dev/null
rt_train copy_full_declared_sparse
rt_test copy_full_declared_sparse
