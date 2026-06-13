#!/bin/bash
# Held-out test-slice evaluation entry point. Mirrors scripts/evaluate.sh but
# writes scoring/scores_test.json and invokes eval/test/.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python eval/test/evaluate.py "$@"
