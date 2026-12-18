# Progress

## Current State (final hardening iteration)

- **Task.** The gym scores attention *policies* inside a frozen class-conditional DiT: CIFAR-10 32×32, 256 tokens, 6 blocks × 4 heads, 20-step DDIM, CFG 3.
  - The evaluator (`eval/train`, `eval/test`) owns the model, the instances, the dense-call budget, the 8-of-256 key limit, the full-attention references and the metrics.
  - Submissions are `outputs/<name>/submission.json` plus a policy file, run in a sandboxed subprocess.
- **Hidden test.** It samples from a second DiT that only `eval/test/` holds (same architecture and recipe, hidden seed), on 64 hidden instances.
- **Reference.** `method/rettention_policy.py` implements Eqs. 8-10 plus the ramp, with a 1-D band mask and the paper's PixArt schedule. λ is calibrated on train from the paper's grid and chooses 0.04.
- **Baselines.** `baseline/policies.py`: plain sparse window, sparse with no dense calls, DiTFastAttn residual sharing, output caching.

## Results (hidden test, PSNR dB: main / short warm-up)

- Re-ttention: 23.19 / 22.67 (train 22.98 / 22.82)
- DiTFastAttn residual: 22.04 / 22.03 (SSIM 0.770 vs 0.885 for the reference)
- Output caching: 19.07 / 18.96
- Plain sparse window: 9.72 / 9.38; no dense calls: 8.31
- Better variants (audit): top-k keys at dense calls +1.62 / +1.60 dB; 2-D window +0.89 / +0.77 dB

## History

- Earlier iterations built a synthetic attention-level benchmark scored from method-written arrays. `REDTEAM.md` showed that its shortcuts paid more than real improvements. It was replaced in the hardening iteration; see `HARDENING.md`.

## Deviations from Paper

- Scaled model and data: a 4.2M-parameter DiT on CIFAR-10 instead of CogVideoX, PixArt or Hunyuan.
- Metrics: PSNR and SSIM against full-attention generations only. No LPIPS, VBench, GenEval or HPSv2.
- Kept from the paper: sparsity level, step count, dense warm-up and refresh schedule, the method's equations, and the baselines' fair-comparison schedule.
