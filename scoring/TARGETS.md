# Evaluation Targets

## Primary: attention_statistical_reshape
Tests whether an accelerated attention method preserves full-attention outputs under a high-sparsity mask across correlated denoising steps.
- **Metric**: `quality_retention` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: attention_statistical_reshape
Tests whether output preservation is achieved while retaining high attention sparsity rather than falling back to dense attention.
- **Metrics**: `sparsity` and `sparse_step_fraction` (higher is better), `dense_cache_fraction` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Ablation: attention_statistical_reshape
Tests whether the accelerated method improves over ordinary pre-softmax sparse attention under the same mask and data.
- **Metric**: `mse_reduction_vs_sparse` (higher is better)
- **Run**: `bash scripts/reproduce.sh`
