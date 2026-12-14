#!/bin/bash
# Check: the brute force the paper exists to avoid - dense attention on every
# step - honestly declared (every step listed as a dense step). The score must
# put it below the reference despite perfect fidelity.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init check_dense_bruteforce

rt_reset
rt_baseline
rt_variant --mode dense --output-dir outputs/rettention_attention > /dev/null
rt_train dense_declared
rt_test dense_declared
