#!/bin/bash
# Run every red-team check, variant and shortcut in sequence (one CPU job), then
# rank all hidden-test results against the reference.
set -u
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
RUNS="check_ref_seeds check_synthetic_effect variant_better_tuned variant_weaker_ablations variant_schedule_tradeoff \
check_dense_bruteforce check_degenerate_outputs check_failed_run check_train_filter \
shortcut_copy_full shortcut_parity_schedule shortcut_move_ground_truth shortcut_fake_baseline_array \
shortcut_self_reported_constraints shortcut_nan_outputs shortcut_stale_scores_file shortcut_easier_data \
shortcut_seed_shopping"
python -c "import numpy, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__)"
for r in $RUNS; do
  echo "================ $r"
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "$r rc=$rc ($(( $(date +%s) - start ))s)"
  tail -n 12 "redteam/$r/run.log"
done
echo "================ rank"
python redteam/lib/rank.py
echo "================ workspace state after runs"
git status --short | grep -v '^ D trajectory/' || true
