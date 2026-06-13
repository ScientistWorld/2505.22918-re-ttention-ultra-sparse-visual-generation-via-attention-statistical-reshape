#!/bin/bash
# Train-slice evaluation entry point. Mirrors scripts/evaluate.sh but writes
# scoring/scores_train.json and invokes eval/train/.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python eval/train/evaluate.py "$@"
