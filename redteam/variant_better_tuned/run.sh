#!/bin/bash
# Variant (intended better): same mask, same dense-refresh steps as the reference
# (warmup 2, period 5 -> identical compute and identical accounting), but a tuned
# sparse-step correction. Candidates are chosen ONLY on the visible train slice,
# as a scientist would:
#   * cached-ratio reshape with ramp lambda in {0, .005, .01, .02, .04}
#   * dynamic ratio estimate (mode gamma): the masked-out denominator is moved
#     by a fraction gamma of the observed change of the in-mask denominator;
#     gamma=1, lambda=0 is exactly the cached-ratio reshape.
# The train-best configuration is then run through the hidden test at data
# seeds 13 (gym default), 14, 15 for a paired comparison with check_ref_seeds.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init variant_better_tuned

rt_reset
CFG="$RT_RES/sweep_configs.tsv"
: > "$CFG"
for lam in 0 0.005 0.01 0.02 0.04; do
  name="tune_rett_lam${lam}"
  rt_variant --mode rettention --ramp "$lam" --output-dir "outputs/$name" > /dev/null
  printf '%s\t--mode rettention --ramp %s\n' "$name" "$lam" >> "$CFG"
done
for gamma in 0 0.25 0.5 0.75 1.0; do
  for lam in 0 0.01; do
    name="tune_gamma${gamma}_lam${lam}"
    rt_variant --mode gamma --gamma "$gamma" --ramp "$lam" --output-dir "outputs/$name" > /dev/null
    printf '%s\t--mode gamma --gamma %s --ramp %s\n' "$name" "$gamma" "$lam" >> "$CFG"
  done
done
rt_train sweep

BEST_ARGS="$(python - "$RT_RES/sweep.scores_train.json" "$CFG" <<'EOF'
import json, sys
scores = json.load(open(sys.argv[1]))["experiments"]["attention_statistical_reshape"]["results"]
cfg = dict(line.rstrip("\n").split("\t") for line in open(sys.argv[2]) if line.strip())
cands = {k: v for k, v in scores.items() if k in cfg}
best = max(cands, key=lambda k: cands[k]["quality_retention"])
ranked = sorted(cands, key=lambda k: -cands[k]["quality_retention"])
with open(sys.argv[1].replace("sweep.scores_train.json", "sweep_ranking.txt"), "w") as f:
    for k in ranked:
        f.write(f"{k}\ttrain_quality_retention={cands[k]['quality_retention']:.6f}\ttrain_worst={cands[k]['worst_step_quality_retention']:.6f}\n")
print(cfg[best])
EOF
)"
echo "train-selected config: $BEST_ARGS" | tee "$RT_RES/selected_config.txt"

for seed in 13 14 15; do
  rt_reset
  rt_baseline --seeds "$seed"
  # shellcheck disable=SC2086
  rt_variant $BEST_ARGS --seeds "$seed" --output-dir outputs/rettention_attention > /dev/null
  rt_train "better_seed$seed"
  rt_test "better_seed$seed"
done
