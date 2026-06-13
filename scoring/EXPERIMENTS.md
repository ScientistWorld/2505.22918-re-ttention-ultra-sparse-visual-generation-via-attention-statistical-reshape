# Experiment Overview

## attention_statistical_reshape

Tests whether an inference-time sparse-attention system can closely preserve full-attention outputs while using only a small fraction of attention pairs. The experiment compares against an ordinary sparse-attention baseline under the same high-sparsity setting, so success requires both output fidelity and retained sparsity.

## tiny_pixart_visual

Tests whether the sparse-attention system also preserves a real visual diffusion denoising run on a tiny PixArt model. The experiment keeps prompt, random seed, resolution, and denoising steps fixed, then compares each accelerated final latent and decoded image to a full-attention reference.
