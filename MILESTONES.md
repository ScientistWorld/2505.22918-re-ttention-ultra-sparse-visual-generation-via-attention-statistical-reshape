# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 03:12] - method_runs
- Patched the sparse mask to use a clamped local window and added cache-step accounting metrics.
- Cloned the official Re-ttention repository for comparison with the local implementation.
- Prepared a new validation job; do not claim `core_claim` for the patched implementation until the job finishes.

### [2026-06-13 03:17] - core_claim
- Job `f711a57c-179` completed successfully in the container and passed `python validate.py --compare`.
- Re-ttention reduced relative MSE from `0.1853709` for ordinary pre-softmax sparse attention to `0.0058440` at 96.875% sparsity.
- The run preserved the constraint side of the claim: Re-ttention used full attention on 25% of denoising steps and sparse corrected attention on 75% of steps.

### [2026-06-13 03:48] - core_claim
- Added support for aggregating multiple independent denoising trajectories through a seed list.
- Final verification kept the packaged default at the already validated single-trajectory setting, so this broader mode is not claimed as `core_claim_plus`.

## Stop Justification
- Current highest verified milestone remains `core_claim`; higher milestones require a scheduled validation run for multi-trajectory coverage or a successful full visual-generation result.
