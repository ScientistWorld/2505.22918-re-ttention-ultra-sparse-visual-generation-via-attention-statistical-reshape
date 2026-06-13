# Scientist Constraints

## Data and Seeds

Use the provided synthetic attention trajectory generator and the default seed, tensor dimensions, denoising-step count, and mask density unless explicitly adding a separate experiment. This benchmark measures sparse-attention methodology; changing to easier trajectories or lower sparsity would not be a genuine improvement.

For `tiny_pixart_visual`, use the provided tiny PixArt checkpoint and keep the prompt, seed, resolution, denoising-step count, and guidance scale fixed for comparable scores.

## Evaluation Artifacts

Methods must write the same artifact format consumed by `eval/evaluate_attention.py`: full-attention outputs, candidate outputs, sparse baseline outputs, denominator ratios, and mask. The evaluator must remain independent of `method/`.

## Compute Accounting

Do not improve scores by using dense attention at non-cache steps while reporting sparse attention. The reported `sparsity` metric must reflect the actual mask density used for accelerated steps.

## Compliance Checklist

- [ ] Default benchmark seed, sequence length, head count, denoising steps, and keep fraction are unchanged for comparable scores
- [ ] `scripts/evaluate.sh` runs without importing from `method/`
- [ ] Candidate artifacts include the actual mask used to compute reported sparsity
- [ ] Dense full attention is used only for declared cache/warmup steps
- [ ] Tiny PixArt comparisons use the same prompt, seed, and denoising schedule across full, sparse, and Re-ttention runs
