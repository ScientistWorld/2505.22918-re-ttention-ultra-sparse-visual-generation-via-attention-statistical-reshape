# Experiment Overview

## attention_statistical_reshape

Tests whether an inference-time sparse-attention system can closely preserve full-attention outputs while using only a small fraction of attention pairs. The experiment compares against an ordinary sparse-attention baseline under the same high-sparsity setting, so success requires both output fidelity and retained sparsity.

The reference file also records the paper's full-scale CogVideoX and PixArt-Sigma table targets. Those experiments are not produced by the scaled job unless a future agent adds the corresponding full visual-generation runs.

## tiny_pixart_visual

Diagnostic in `scoring/diagnostics.json` for a real visual diffusion denoising run on a tiny PixArt model. The experiment keeps prompt, random seed, resolution, and denoising steps fixed, then compares each accelerated final latent and decoded image to a full-attention reference. Current Re-ttention settings do not beat the plain sparse baseline here, so this is a useful next-improvement target rather than part of the claimed reproduced core result.
