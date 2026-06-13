# Overview

- **Paper ID:** 2505.22918
- **Title:** Re-ttention: Ultra Sparse Visual Generation via Attention Statistical Reshape
- **Domain:** Efficient generative vision / diffusion transformers
- **TL;DR:** The paper proposes a training-free way to make diffusion-transformer attention extremely sparse by correcting sparse softmax statistics with cached denominator ratios and residuals.

## Short Summary

Diffusion transformers produce high-quality images and videos, but global attention becomes expensive at high resolutions and long video lengths. Ordinary sparse attention becomes unstable at very high sparsity because it changes the softmax normalization statistics. Re-ttention periodically caches full-attention statistics, rescales sparse attention with the cached denominator ratio, and adds a residual cache. The paper reports strong text-to-video and text-to-image quality at around 96.9% sparsity.

## Key Results

- On CogVideoX-2B video generation, Re-ttention at 96.9% sparsity reports PSNR 27.96, SSIM 0.894, and LPIPS 0.059 versus full attention.
- On PixArt and Hunyuan image generation, Re-ttention outperforms sparse baselines across GenEval, HPSv2, LPIPS, ImageReward, and CLIP score in the reported tables.
