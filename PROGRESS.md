# Progress

## What Works

- Audited the inherited workspace and found only templates/placeholders.
- Implemented a scaled attention-level Re-ttention benchmark with full attention, pre-softmax sparse attention, denominator-ratio reshape, ramp-up, and residual caching.
- Added an independent evaluator that reads saved artifacts and writes `scoring/scores.json`.
- The full `scripts/reproduce.sh` and `scripts/evaluate.sh` path runs successfully in the scheduled container.
- Added a tiny PixArtAlphaPipeline visual-generation experiment so Re-ttention runs inside an actual Diffusers DiT pipeline rather than only on synthetic attention tensors.

## Results

- Job `46332804-9e6` failed before running the benchmark because script execution did not put `/home/user` on `PYTHONPATH`; fixed in all shell entrypoints.
- Job `171ad5b5-5c5` completed successfully.
- At 96.875% sparsity, ordinary sparse attention had relative MSE 0.1854 and quality retention 0.8436 against full attention.
- Re-ttention had relative MSE 0.00587 and quality retention 0.9942, reducing sparse-attention error by 96.8% under the same mask.
- Job `318d05ca-078` repeated the packaged run on a one-GPU test node and passed `python validate.py --compare` with identical scores.
- Final packaged job `bd6f6db3-3c6` passed `python validate.py --compare`. The reproduced core score is `attention_statistical_reshape/rettention`: `relative_mse` 0.00584, `quality_retention` 0.99419, `mse_reduction_vs_sparse` 0.96848 at 96.875% sparsity.
- The tiny PixArt diagnostic is not claimed as reproduced: after cache-period tuning to 2, Re-ttention improved over the previous visual run but still underperformed plain sparse attention (`latent_relative_mse` 0.0909 vs. 0.0373; `image_relative_mse` 0.0100 vs. 0.00426).
- Validation follow-up: removed the tiny PixArt diagnostic from `scoring/reference.json`, `scoring/TARGETS.md`, and `scoring/scores.json` because the paper does not report numbers for the tiny checkpoint. The diagnostic is written to `scoring/diagnostics.json`; paper consistency is checked only against the attention-level reference.
- Job `f711a57c-179` completed the patched packaged run and passed `python validate.py --compare`. With the clamped sparse window and cache accounting metrics, the reproduced core score is `attention_statistical_reshape/rettention`: `relative_mse` 0.005844, `quality_retention` 0.994190, and `mse_reduction_vs_sparse` 0.968474 at 96.875% sparsity.
- The same run records the constraint metrics needed for the paper's claim: Re-ttention uses full attention on 25% of steps and sparse corrected attention on 75% of steps, while the sparse baseline uses sparse attention on 100% of steps.
- Packaging follow-up: `scripts/run.sh` now regenerates the sparse baseline and Re-ttention artifacts before evaluation, so scheduled validation does not depend on stale ignored `outputs/` files. A login-node smoke run was not completed because the host Python lacks NumPy; NumPy is installed through `environment/setup.sh` for the compute container.
- New pending coverage improvement: the attention benchmark now defaults to three independent denoising trajectories (`13,29,47`) instead of one. Cache and sparse-step accounting are aggregated over all trajectories. This is intended to test whether the same Re-ttention computation remains stable across more than one generated attention sequence; it is not claimed as `core_claim_plus` until the scheduled job finishes and validates.

## Remaining

- Immediate next step is to run the multi-trajectory benchmark in the compute container and refresh `scoring/scores.json`, `scores_train.json`, and `scores_test.json`.
- Higher milestones require either successful multi-setting validation for `core_claim_plus` or making the real visual-generation path improve over sparse attention on `tiny_pixart_visual`, then scaling to paper-like PixArt/CogVideoX/Hunyuan benchmarks.
- A stronger next step would replace the global PyTorch SDPA patch with module-scoped attention processors so Re-ttention cache entries are tied to actual transformer layers in larger DiT pipelines.

## Issues

- Previous workspace contained no real method, baseline, reference scoring file, or evaluator.
- First scheduled job failed with `ModuleNotFoundError: No module named 'data'` from `baseline/run_sparse_benchmark.py`; the scripts now export the workspace root on `PYTHONPATH`.
- The inherited denominator-ratio calculation used separately shifted softmax denominators, which makes the sparse/full ratio incorrect when sparse and full row maxima differ. Fixed the implementation to return stable log-denominators and compute the paper's rho as `exp(log_sparse_denom - log_full_denom)`.
- Job `a286b818-d60` completed the corrected attention benchmark but failed before the visual experiment because PixArt resolution binning rejects the tiny model's `sample_size=8`. Fixed the tiny PixArt run to pass `use_resolution_binning=False`.
- Job `77935a93-1eb` failed in the intermediate attention-only evaluation because a stale empty `outputs/pixart_tiny/` directory existed without `images.npz`. Fixed the evaluator to include `tiny_pixart_visual` only when the image artifact exists.
- Job `eb22eec8-2c5` generated full and sparse tiny PixArt images, then failed while Re-ttention's global attention patch was still active in VAE decoding. Fixed the run to patch only denoising, request latent output, and decode latents after restoring standard attention.
- Job `095be8b7-0e7` completed the packaged reproduction and validation scripts. The attention-level result still strongly supports the core Re-ttention computation, but the tiny PixArt decoded-image metric was too easy: sparse and Re-ttention both remained within about 0.4% relative MSE of full attention, and Re-ttention was slightly worse. Added latent-output metrics and increased the tiny PixArt run from 6 to 12 denoising steps so the visual smoke test measures transformer-denoising drift more directly.
- Job `b7caf443-1e8` completed with 12-step latent metrics. The visual smoke test became informative but Re-ttention was worse than plain sparse attention (`latent_relative_mse` 0.1138 vs. 0.0373), indicating the five-step cache period is too stale for this short tiny-model schedule. Reduced the tiny PixArt cache period to 2 for the next validation while keeping the Re-ttention computation unchanged.
- The host Python environment does not include NumPy, so local execution of `scripts/baseline.sh` fails before running the benchmark. This is not moved into runtime installation; dependencies remain captured in `environment/setup.sh`.

## Deviations from Paper

- The paper evaluates full image/video diffusion models such as CogVideoX, PixArt, and Hunyuan on visual benchmarks. This reproduction initially scales the experiment to synthetic DiT-like attention trajectories to validate the paper's central computation without running multi-billion-parameter generation. The algorithm itself is not replaced: the implementation still performs sparse attention, denominator-ratio reshape, ramp-up, and residual caching.
- The added visual experiment uses `hf-internal-testing/tiny-pixart-alpha-pipe` instead of PixArt-alpha/Sigma full checkpoints to keep the smoke test within the available compute budget. It preserves the paper's procedure at small scale: same denoising pipeline, same prompt/seed across full, sparse, and Re-ttention attention modes.
- `scoring/reference.json` now includes paper-reported CogVideoX and PixArt-Sigma targets, plus the runnable scaled attention benchmark target needed by the automated evaluator. The scaled benchmark is not a paper table; it is the feasible core-claim reproduction used in this workspace.
