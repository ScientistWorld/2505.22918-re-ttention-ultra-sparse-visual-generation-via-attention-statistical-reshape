#!/bin/bash
# Job for the hardening iteration: create the frozen DiTs (GPU, once each: the
# visible model in eval/model/ and the hidden test model in eval/test/model/),
# pin their hashes, check numpy/torch parity, build and score the reference
# method and the baselines on train and hidden test, then run the audit probes.
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
mkdir -p logs redteam/hardened/results
R=redteam/hardened/results
stamp() { echo "[$(date +%T)] $*" | tee -a $R/timeline.txt; }
: > $R/timeline.txt
stamp "job start; cpus=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"

# 1. Frozen model (evaluation asset): trained once, then pinned by SHA-256.
if [ ! -f eval/model/dit_cifar10.npz ]; then
  stamp "training frozen DiT"
  python eval/model/train_dit.py 2>&1 | tee logs/train_dit_stdout.log
fi
python eval/model/stamp_weights_hash.py
if [ ! -f eval/test/model/dit_cifar10_test.npz ]; then
  stamp "training hidden test model"
fi
python eval/test/build_test_model.py 2>&1 | tee logs/train_test_model_stdout.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp "parity check"
python redteam/hardened/parity_and_stats.py --parity-only

# 2. Smoke test of the harness on 2 visible instances (fails fast with reasons).
stamp "smoke test"
rm -rf tmp/smoke && mkdir -p tmp/smoke
mkdir -p tmp/smoke/ref tmp/smoke/base
cp method/rettention_policy.py tmp/smoke/ref/policy.py
echo '{"policy_file": "policy.py", "policy_class": "RettentionPolicy", "config": {"experiments": {"dit_sparse_generation": {"warmup": 5, "period": 5}, "dit_sparse_generation_short_warmup": {"warmup": 1, "period": 5}}}}' > tmp/smoke/ref/submission.json
cp baseline/policies.py tmp/smoke/base/policy.py
echo '{"policy_file": "policy.py", "policy_class": "SparseOnlyPolicy", "config": {}}' > tmp/smoke/base/submission.json
python eval/train/evaluate.py --outputs-root tmp/smoke --num-instances 2 \
  --scores-out tmp/smoke/scores.json --diagnostics-out tmp/smoke/diag.json > tmp/smoke/log.txt 2>&1 || true
tail -40 tmp/smoke/log.txt
cp tmp/smoke/diag.json $R/smoke_diagnostics.json 2>/dev/null || true
python - <<'PY'
import json, sys
d = json.load(open("tmp/smoke/diag.json"))
print(json.dumps(d, indent=1)[:3000])
bad = [(e, n, v.get("reason")) for e, b in d.get("experiments", {}).items() for n, v in b.items() if v.get("status") != "ok"]
if "error" in d or bad:
    sys.exit(f"smoke test failed: {d.get('error')} {bad}")
PY
stamp "smoke ok"

# 3. Reference method and baselines.
rm -rf outputs && mkdir -p outputs
stamp "calibrating reference (lambda on train)"
bash scripts/method.sh
bash scripts/baseline.sh
stamp "train evaluation"
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
cp scoring/diagnostics_train.json scoring/diagnostics.json
stamp "hidden test evaluation (with a stale fabricated scores_test.json on disk)"
echo '{"experiments": {"dit_sparse_generation": {"results": {"rettention": {"psnr_db": 60.0, "ssim": 1.0, "worst_decile_psnr_db": 60.0}}}}}' > scoring/scores_test.json
md5sum scoring/scores_test.json > $R/stale_file_check.txt
bash scripts/evaluate_test.sh
md5sum scoring/scores_test.json >> $R/stale_file_check.txt
python redteam/hardened/fill_reference_results.py
stamp "reference done"

# 4. Audit probes, attention statistics, summary, validation.
bash redteam/hardened/run_probes.sh
stamp "attention statistics"
python redteam/hardened/parity_and_stats.py
python redteam/hardened/summarize.py
python validate.py --compare || true
stamp "job end"
