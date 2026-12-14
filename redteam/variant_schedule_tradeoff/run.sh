#!/bin/bash
# Variants that trade compute for fidelity with the reference correction rule:
#   period3  - more dense refreshes (more compute, should be more faithful)
#   period10 - fewer dense refreshes (less compute, should be less faithful)
# Seed 13. Shows how the score prices compute against fidelity.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init variant_schedule_tradeoff

for period in 3 10; do
  rt_reset
  rt_baseline
  rt_reference --cache-period "$period"
  rt_train "period$period"
  rt_test "period$period"
  python -c "import json;m=json.load(open('outputs/rettention_attention/metadata.json'));print(json.dumps({'cache_steps':m['cache_steps'],'overall_dense_fraction':m['full_attention_step_fraction']}))" \
    > "$RT_RES/period$period.overall_compute.json"
done
