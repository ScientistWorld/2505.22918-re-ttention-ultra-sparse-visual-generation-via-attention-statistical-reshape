# Evaluation Targets

## Primary: attention_statistical_reshape
Tests whether an accelerated attention method preserves full-attention outputs under a high-sparsity mask across correlated denoising steps.
- **Metric**: `quality_retention` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: attention_statistical_reshape
Tests whether output preservation is achieved while retaining high attention sparsity rather than falling back to dense attention.
- **Metric**: `sparsity` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Ablation: attention_statistical_reshape
Tests whether the accelerated method improves over ordinary pre-softmax sparse attention under the same mask and data.
- **Metric**: `mse_reduction_vs_sparse` (higher is better)
- **Run**: `bash scripts/reproduce.sh`

## Diagnostic: tiny_pixart_visual
Tests whether the same high-sparsity attention method preserves an actual tiny PixArtAlphaPipeline denoising trajectory relative to a full-attention run with the same prompt, seed, and denoising schedule. This is a near-zero-weight smoke test because the tiny checkpoint is not a paper-reported benchmark and current Re-ttention settings do not beat plain sparse attention on it.
- **Metric**: `latent_quality_retention` (higher is better)
- **Run**: `bash scripts/reproduce.sh`

## Diagnostic: tiny_pixart_visual_image
Tests whether latent preservation also survives VAE decoding into the final generated image.
- **Metric**: `image_quality_retention` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: tiny_pixart_visual
Tests whether the visual preservation is achieved while keeping the local sparse attention mask rather than falling back to dense attention.
- **Metric**: `sparsity` (higher is better)
- **Run**: `bash scripts/evaluate.sh`
