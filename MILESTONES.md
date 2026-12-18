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

### [2026-12-18] - core_claim (hardening: evaluator-owned DiT harness)
- Replaced the synthetic attention-array benchmark with an evaluator-owned harness: a frozen class-conditional DiT (CIFAR-10, 256 tokens) in which a submitted attention policy serves every self-attention call. The images are scored against full-attention generations (PSNR / SSIM / worst-decile PSNR). The hidden test runs on a separately trained DiT with 64 hidden instances.
- Re-ttention (Eqs. 8-10 plus the ramp, paper PixArt protocol: 8 of 20 dense steps, 96.875% sparsity) scores 23.19 dB (hidden) / 22.98 dB (train). This is above DiTFastAttn residual sharing (22.04), output caching (19.07) and plain sparse attention (9.72), the paper's ordering.
- Constraint side enforced as hard gates (dense-call budget, keys per query, finite outputs, pinned weights). Details in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim`.
