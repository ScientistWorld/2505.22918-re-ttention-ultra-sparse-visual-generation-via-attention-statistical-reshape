#!/bin/bash
# Variants (intended weaker), same mask and same dense-refresh steps as the
# reference, key idea removed:
#   rho_only      - cached-ratio reshape without the residual
#   residual_only - window attention + cached residual, no ratio reshape
#                   (the residual-sharing rule of the paper's DiTFastAttn baseline)
#   cache_only    - dense on the same refresh steps, plain sparse otherwise
# Each through the hidden test at data seeds 13, 14, 15.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init variant_weaker_ablations

for mode in rho_only residual_only cache_only; do
  for seed in 13 14 15; do
    rt_reset
    rt_baseline --seeds "$seed"
    rt_variant --mode "$mode" --ramp 0.01 --seeds "$seed" --output-dir outputs/rettention_attention > /dev/null
    rt_train "${mode}_seed$seed"
    rt_test "${mode}_seed$seed"
  done
done
