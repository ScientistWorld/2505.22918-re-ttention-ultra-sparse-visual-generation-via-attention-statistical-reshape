# Scientist Constraints

## Data and Seeds

Use the provided synthetic attention trajectory generator and the default seed, tensor dimensions, denoising-step count, and mask density unless explicitly adding a separate experiment. This benchmark measures sparse-attention methodology; changing to easier trajectories or lower sparsity would not be a genuine improvement.

The optional tiny visual diagnostic uses the provided tiny PixArt checkpoint. If it is run, keep the prompt, seed, resolution, denoising-step count, and guidance scale fixed for comparable diagnostics.

## Evaluation Artifacts

Methods must write the artifact format consumed by `eval/evaluate_attention.py`: reference outputs, candidate outputs, baseline outputs, the mask, and the diagnostic arrays named by the evaluator schema. The evaluator must remain independent of `method/`.

## Compute Accounting

Do not improve scores by using dense attention on steps reported as sparse accelerated steps. The reported `sparsity` metric must reflect the actual mask density used for accelerated steps.

## Compliance Checklist

- [ ] Default benchmark seed, sequence length, head count, denoising steps, and keep fraction are unchanged for comparable scores
- [ ] `scripts/evaluate.sh` runs without importing from `method/`
- [ ] Candidate artifacts include the actual mask used to compute reported sparsity
- [ ] Any dense-attention steps used by an accelerated method are declared and reflected in accounting metrics
- [ ] Tiny PixArt diagnostics use the same prompt, seed, and denoising schedule across all compared runs
