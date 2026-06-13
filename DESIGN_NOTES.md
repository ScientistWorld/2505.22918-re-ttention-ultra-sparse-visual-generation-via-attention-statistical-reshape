# Train/Test Evaluation Design Notes

## Checked

- Read the paper context for the core claim: Re-ttention should preserve full-attention behavior at very high sparsity by reshaping sparse attention statistics across denoising steps.
- Checked `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train entrypoint invokes `eval/train/` and writes `scoring/scores_train.json`; the test entrypoint invokes `eval/test/` and writes `scoring/scores_test.json`.
- Checked that `eval/train/` and `eval/test/` do not import each other. The held-out evaluator duplicates the train evaluator to keep the test path independent.
- Checked that the evaluators read saved method artifacts from `outputs/*/attention_outputs.npz` and do not import `method/`, so future method changes can affect scores through the artifact interface.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` are absent.

## Changed

- Added per-step robustness metrics to both train and test evaluators:
  - `median_step_quality_retention`
  - `worst_step_quality_retention`
  - `late_step_quality_retention`
  - `quality_retention_std`
- Kept the temporal parity split: train scores even denoising steps, test scores odd denoising steps. This directly probes whether a method generalizes across the neighboring denoising-step redundancy used by the paper.
- Rewrote `scoring/reference.json` so the active scoring schema matches the train/test evaluators instead of advertising non-computed paper-table experiments.
- Added required `higher_is_better`, `coefficient`, and `description` fields for every active metric in `scoring/reference.json`.
- Increased constraint pressure on avoiding dense fallback by strengthening `dense_cache_fraction`, `sparse_step_fraction`, and `sparsity` coefficients.

## Fixed Problems

- Fixed a coverage mismatch: `reference.json` previously listed full CogVideoX/PixArt table experiments that the train/test evaluators did not compute.
- Fixed weak metric triangulation: the prior split mostly scored aggregate fidelity, which could hide trajectory-local failures. The added median, worst-step, late-step, and stability metrics make train/test gaps more visible for shortcut methods.
- Removed ambiguous held-out evaluator wording that mentioned the train path literally, keeping leakage greps cleaner.

## Runtime Concerns For Next Iteration

- The next runner should regenerate `scoring/scores_train.json` and `scoring/scores_test.json` so the new per-step metrics are populated.
- The temporal parity split is calibrated and cheap, but it is still based on one synthetic attention trajectory. If future scores saturate near 1.0 on both train and test, the next design pass should add multiple artifact trajectories or a harder held-out mask/seed.
- `evaluate_test.py` filters to methods present in `scoring/scores_train.json` when that file exists. This is intentional for final held-out scoring after a visible train run, but the runner should execute train before test when comparing slices.
