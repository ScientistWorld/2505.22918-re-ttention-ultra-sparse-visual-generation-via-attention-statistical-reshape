#!/bin/bash
# Hidden-test evaluation. Takes no arguments: every outputs/<name>/submission.json
# is run through the frozen DiT harness on the held-out instances and scored.
# Writes scoring/scores_test.json (every method on disk; a failed or
# constraint-violating method gets the worst value of every metric) and
# scoring/diagnostics_test.json. Any previous scores_test.json is removed first.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p scoring
rm -f scoring/scores_test.json scoring/diagnostics_test.json

python eval/test/evaluate.py
