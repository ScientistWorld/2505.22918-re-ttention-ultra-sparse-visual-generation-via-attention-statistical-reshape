# Evaluation Targets

The hidden-test values below come from `scoring/scores_test.json` (`scripts/evaluate_test.sh`). The visible-instance values come from `scoring/scores_train.json` (`scripts/evaluate_train.sh`).

## Primary: dit_sparse_generation

Fidelity of extreme-sparsity generation to full-attention generation, at the paper's dense-step budget.
- **Metric:** `psnr_db` (higher is better)
- **Run:** `bash scripts/reproduce.sh`, or `bash scripts/evaluate_test.sh` for an existing `outputs/`

## Secondary: dit_sparse_generation

Structure and worst-case fidelity at the same operating point.
- **Metrics:** `ssim` and `worst_decile_psnr_db` (higher is better)
- **Run:** `bash scripts/evaluate_test.sh`

## Primary: dit_sparse_generation_short_warmup

The same fidelity question with 5 instead of 8 dense steps' worth of calls per sample.
- **Metrics:** `psnr_db` (primary), `ssim`, `worst_decile_psnr_db` (higher is better)
- **Run:** `bash scripts/evaluate_test.sh`

## Constraint: both experiments (hard gates)

The fidelity must be reached at the stated compute:
- at most 48 or 30 dense calls per sample;
- at most 8 distinct keys per query on every other call (96.875% sparsity);
- finite outputs of the right shape;
- the frozen model unchanged (SHA-256 pinned).

A run that breaks any of these gets the worst value (0) in every metric of the experiment. These are not separate scores: they gate the fidelity metrics.
- **Check:** `status`, `dense_calls_max`, `max_keys_per_query` and `sparsity_of_sparse_calls` in `scoring/diagnostics_test.json`

## Baseline comparison: both experiments

The paper's ordering against prior approaches is evaluated under the same mask, budget and instances:
- plain sparse attention (`sparse_window`);
- no dense calls at all (`sparse_no_dense`);
- residual sharing as in DiTFastAttn (`ditfastattn_residual`);
- attention-output caching (`output_cache`).

The reference should score clearly above all four.
- **Metrics:** the same three metrics for every baseline entry in `scoring/scores_test.json`
- **Run:** `bash scripts/baseline.sh && bash scripts/evaluate_test.sh`
