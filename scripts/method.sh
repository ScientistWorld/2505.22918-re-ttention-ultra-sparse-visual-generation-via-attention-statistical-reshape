#!/bin/bash
# Build the paper's method (Re-ttention) as a submission in outputs/rettention/.
# The ramp-up lambda is chosen on the visible train instances from the paper's
# Table 3 grid; the dense schedule follows the paper's protocol.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python method/calibrate_rettention.py
