# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 00:00] - none
- Audited inherited workspace and found scaffold-only files.
- Implemented the paper's core Re-ttention computation for a scaled attention-statistics benchmark.
- Prepared scripts and scoring for a scheduled smoke run.

### [2026-06-13 00:30] - none
- Reviewed failed job `46332804-9e6`.
- Diagnosed import failure caused by missing workspace root on `PYTHONPATH`.
- Patched all shell entrypoints before resubmission.

### [2026-06-13 02:30] - core_claim
- Job `171ad5b5-5c5` completed successfully.
- Re-ttention ran end-to-end on the scaled attention-statistics benchmark at 96.875% sparsity.
- Reproduced the core computational claim: Re-ttention reduced relative MSE to full attention from 0.1854 for ordinary sparse attention to 0.00587.

### [2026-06-13 02:35] - core_claim
- Job `318d05ca-078` completed successfully on a one-GPU test node.
- The packaged `scripts/run.sh` path reproduced the same scores and passed `python validate.py --compare`.

## Stop Justification

Stopped at `core_claim` because the implemented benchmark reproduces the paper's central attention-statistical mechanism at scaled tensor level. Further milestones would require a substantially heavier Diffusers integration with CogVideoX/PixArt/Hunyuan visual generation benchmarks.
