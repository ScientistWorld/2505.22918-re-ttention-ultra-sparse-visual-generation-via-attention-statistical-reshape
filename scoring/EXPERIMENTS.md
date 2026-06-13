# Experiment Overview

## attention_statistical_reshape

Tests whether an inference-time sparse-attention system can closely preserve full-attention outputs while using only a small fraction of attention pairs. The experiment compares against an ordinary sparse-attention baseline under the same high-sparsity setting, so success requires both output fidelity and retained sparsity.

The paper's full-scale CogVideoX, PixArt-Sigma, and Hunyuan table results are documented in the briefing and progress notes, but they are not part of the automated scoring surface until a future agent adds those full visual-generation runs.

## tiny_pixart_visual

Diagnostic in `scoring/diagnostics.json` for a real visual diffusion denoising run on a tiny PixArt model. The experiment keeps prompt, random seed, resolution, and denoising steps fixed, then compares each accelerated final latent and decoded image to a full-attention reference. The current accelerated candidate does not beat the plain sparse baseline here, so this is a useful next-improvement target rather than part of the claimed reproduced core result.
