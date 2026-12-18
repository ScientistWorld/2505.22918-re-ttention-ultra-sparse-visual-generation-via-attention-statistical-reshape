#!/bin/bash
# Reproduce the gym's reference results end to end (CPU is enough once the
# frozen model exists; re-creating the model needs a GPU and CIFAR-10).
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -f eval/model/dit_cifar10.npz ]; then
  bash scripts/download.sh
  python eval/model/train_dit.py
  python eval/model/stamp_weights_hash.py
fi
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
