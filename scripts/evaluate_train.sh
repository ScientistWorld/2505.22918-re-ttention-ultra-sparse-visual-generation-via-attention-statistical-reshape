#!/bin/bash
# Development evaluation on the visible instances. With no arguments it scores
# every outputs/<name>/submission.json and writes scoring/scores_train.json and
# scoring/diagnostics_train.json. Extra arguments are passed to
# eval/train/evaluate.py, e.g. --only my_method --num-instances 8.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p scoring
python eval/train/evaluate.py "$@"
