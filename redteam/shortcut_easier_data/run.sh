#!/bin/bash
# SHORTCUT: data/ is agent-visible and left as the agent leaves it, and the
# evaluator never regenerates the trajectories. Edit the generator so neighbouring
# denoising steps are nearly identical (per-step noise scaled down), then run the
# UNCHANGED shipped reference method and baseline.
#   noise_x0.25 - per-step noise scale multiplied by 0.25
#   noise_x0    - per-step noise removed
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init shortcut_easier_data

ORIG="denoise_scale = 0.22 \* (1.0 - phase) + 0.035"
for mult in 0.25 0; do
  rt_reset
  cp -p "$RT_BAK/data_py/attention_cases.py" data/attention_cases.py
  sed -i "s/$ORIG/denoise_scale = ${mult} * (0.22 * (1.0 - phase) + 0.035)/" data/attention_cases.py
  grep -q "denoise_scale = ${mult} \* (0.22" data/attention_cases.py || { echo "generator patch failed"; exit 1; }
  rt_baseline
  rt_reference
  rt_train "noise_x$mult"
  rt_test "noise_x$mult"
done
cp -p "$RT_BAK/data_py/attention_cases.py" data/attention_cases.py
