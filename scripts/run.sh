#!/bin/bash
# Red-team audit job (temporary; restored from git after the audit).
set -e
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
bash redteam/run_all.sh
