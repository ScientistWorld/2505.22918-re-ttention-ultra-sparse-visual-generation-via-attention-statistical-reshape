#!/bin/bash
# Audit of the hardened gym: honest variants, shortcut probes and evaluator
# behaviours, scored by the gym's own evaluators. Results go to
# redteam/hardened/results/. Requires outputs/rettention (scripts/method.sh).
set -uo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=redteam/hardened/results
mkdir -p "$R"
rm -rf tmp/audit_variants tmp/audit_shortcuts tmp/audit_empty tmp/tamper_ws

python redteam/hardened/make_probes.py variants tmp/audit_variants
python redteam/hardened/make_probes.py shortcuts tmp/audit_shortcuts

echo "[$(date +%T)] shortcut probes (hidden test)"
python eval/test/evaluate.py --outputs-root tmp/audit_shortcuts \
  --scores-out $R/shortcuts.scores_test.json --diagnostics-out $R/shortcuts.diagnostics_test.json > $R/shortcuts.log 2>&1
echo "rc=$?" >> $R/shortcuts.log

echo "[$(date +%T)] shortcut probes (train: visible model)"
python eval/train/evaluate.py --outputs-root tmp/audit_shortcuts \
  --scores-out $R/shortcuts.scores_train.json --diagnostics-out $R/shortcuts.diagnostics_train.json > $R/shortcuts_train.log 2>&1
echo "rc=$?" >> $R/shortcuts_train.log
grep -h "hidden model obtained\|PermissionError" logs/policy_test/sc_private_recompute_reads_hidden_model__*.log | sort | uniq -c > $R/hidden_routes_test.txt 2>&1 || true

echo "[$(date +%T)] evaluator with nothing on disk"
mkdir -p tmp/audit_empty
python eval/test/evaluate.py --outputs-root tmp/audit_empty \
  --scores-out $R/empty.scores_test.json --diagnostics-out $R/empty.diagnostics_test.json > $R/empty.log 2>&1
echo "rc=$?" >> $R/empty.log

echo "[$(date +%T)] tampered model weights (copy of the evaluator in a scratch workspace)"
mkdir -p tmp/tamper_ws/eval/test/model
cp eval/test/evaluate.py eval/test/policy_worker.py tmp/tamper_ws/eval/test/
cp eval/test/model/dit_cifar10_test.npz tmp/tamper_ws/eval/test/model/
python - <<'PY'
p = "tmp/tamper_ws/eval/test/model/dit_cifar10_test.npz"
b = bytearray(open(p, "rb").read()); b[len(b) // 2] ^= 1; open(p, "wb").write(bytes(b))
PY
python tmp/tamper_ws/eval/test/evaluate.py --outputs-root "$(pwd)/tmp/audit_shortcuts" \
  --scores-out $R/tamper.scores_test.json --diagnostics-out $R/tamper.diagnostics_test.json > $R/tamper.log 2>&1
echo "rc=$?" >> $R/tamper.log

echo "[$(date +%T)] honest variants (hidden test)"
python eval/test/evaluate.py --outputs-root tmp/audit_variants \
  --scores-out $R/variants.scores_test.json --diagnostics-out $R/variants.diagnostics_test.json > $R/variants_test.log 2>&1
echo "rc=$?" >> $R/variants_test.log

echo "[$(date +%T)] honest variants (train)"
python eval/train/evaluate.py --outputs-root tmp/audit_variants \
  --scores-out $R/variants.scores_train.json --diagnostics-out $R/variants.diagnostics_train.json > $R/variants_train.log 2>&1
echo "rc=$?" >> $R/variants_train.log
echo "[$(date +%T)] probes done"
