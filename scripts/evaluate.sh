#!/bin/bash
# Standard evaluation entry point: scores every outputs/<name>/submission.json
# on the visible development instances (same harness and metrics as the hidden
# test) and writes scoring/scores.json. Uses only code in eval/.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p scoring
python eval/train/evaluate.py --scores-out scoring/scores.json --diagnostics-out scoring/diagnostics.json "$@"
