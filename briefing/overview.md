# Overview

- **Paper ID:** 2505.22918
- **Title:** Re-ttention: Ultra Sparse Visual Generation via Attention Statistical Reshape
- **Domain:** Efficient generative vision / diffusion transformers
- **TL;DR:** The paper makes diffusion-transformer attention extremely sparse without training: it corrects sparse softmax statistics using denominator ratios and residuals cached at occasional full-attention steps.

## Short Summary

Diffusion transformers produce high-quality images and videos, but global attention becomes expensive at high resolutions and long video lengths. Ordinary sparse attention becomes unstable at very high sparsity because it changes the softmax normalization statistics. Re-ttention periodically caches full-attention statistics, rescales sparse attention by the cached denominator ratio, and adds a residual cache. The paper reports strong text-to-video and text-to-image quality at about 96.9% sparsity.

## Key Results (paper)

- **Video.** On CogVideoX-2B at 96.9% sparsity, Re-ttention reports PSNR 27.96, SSIM 0.894 and LPIPS 0.059 against full attention. DiTFastAttn reports 27.93 / 0.865 / 0.098, and plain sparse attention (SVG, MInference) falls to 9–10 dB.
- **Images.** On PixArt-α/Σ and Hunyuan-DiT, Re-ttention outperforms sparse baselines on GenEval, HPSv2, LPIPS, ImageReward and CLIP score.

## This Gym (scaled)

- **Model and protocol.** A frozen 4.2M-parameter class-conditional DiT generates CIFAR-10 32×32 images: 256 tokens, 6 blocks × 4 heads, 20-step DDIM with CFG. The settings follow the paper's PixArt protocol: 96.875% sparsity (8 of 256 keys per query), 20 steps, and dense attention on 8 of them (a 5-step warm-up plus refreshes every 5 steps).
- **Measurement.** PSNR and SSIM of the generated image against the full-attention image from the same noise and label, on hidden instances. The hidden test uses a separately trained DiT that submissions never see.
- **Second experiment.** A tighter budget of only 5 dense steps.
- **Reproduced ordering.** Re-ttention > DiTFastAttn residual sharing > output caching ≫ plain sparse attention: about 23 / 22 / 19 / 10 dB PSNR on the hidden test. This matches the paper's direction. The paper's own numbers are kept in `scoring/reference.json` under `_paper_reported`; they are not on this gym's scale.
