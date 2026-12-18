#!/bin/bash
# Write the baseline submissions (plain sparse window attention with and
# without dense steps, DiTFastAttn-style residual sharing, attention-output
# caching) to outputs/<name>/. They are scored by scripts/evaluate*.sh.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"

python baseline/make_submissions.py
