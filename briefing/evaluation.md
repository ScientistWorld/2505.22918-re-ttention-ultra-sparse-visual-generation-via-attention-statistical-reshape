# Evaluation

## What Is Measured

For every instance (a class label and an initial-noise seed), the evaluator generates the image twice from the same noise and label:
- once with the submitted policy serving every self-attention call;
- once with exact full attention everywhere.

The full-attention images are computed only after every policy has returned. The metrics compare each policy image with its full-attention image. This is the "similarity to full attention" measurement of the paper's video and image tables (PSNR and SSIM against the full-attention generation), at the scale of this gym.

| metric | meaning | direction | coefficient |
|---|---|---|---|
| `psnr_db` (primary) | mean PSNR between the policy image and the full-attention image, pixel range [-1, 1], capped at 60 dB | higher | 1.0 |
| `ssim` | mean SSIM (7×7 window), clipped to [0, 1] | higher | 0.5 |
| `worst_decile_psnr_db` | mean PSNR over the worst 10% of instances (collapsed or noisy samples) | higher | 0.5 |

There are two experiments, with the same model, sampler, instances, metrics and sparsity:

| experiment | weight | dense calls per sample | keys per query on sparse calls |
|---|---|---|---|
| `dit_sparse_generation` | 0.6 | 48 (8 steps × 6 layers) | ≤ 8 of 256 |
| `dit_sparse_generation_short_warmup` | 0.4 | 30 (5 steps × 6 layers) | ≤ 8 of 256 |

## Hard Constraints (a violation fails the whole experiment)

A run that breaks any of the rules below is scored as **failed**: it gets 0 in every metric of that experiment, which is the worst value. The reason is written to `scoring/diagnostics_*.json`.

- More dense calls in one sample than the budget allows.
- A mask that is not `(heads, tokens, K)` or `(batch, heads, tokens, K)`, that has K > 8, that indexes outside `[0, 256)`, or that repeats a key for a query. Masks are validated on dense calls too.
- A sparse call without a mask.
- An output of the wrong shape, a non-float output, or one containing NaN or inf, or a generated image that is not finite.
- A policy that raises, crashes, breaks the protocol, or has a malformed `submission.json`.
- A frozen-model file that does not match its pinned SHA-256. Every submission then fails.

Nothing a submission writes is read back as a score: no arrays, metadata or score files. The evaluator runs the policy and computes every number itself.

## Submission Interface

A submission is a directory `outputs/<name>/` containing `submission.json`:

```json
{"policy_file": "policy.py", "policy_class": "MyPolicy", "config": {"any": "json"}}
```

The class is instantiated once per sample as `MyPolicy(spec, config, workdir)`. `spec` describes the experiment:
- `experiment`, `num_steps` (20), `num_layers` (6), `num_heads` (4), `num_tokens` (256), `head_dim` (48);
- `grid` ([16, 16]; tokens are raster-ordered patches), `batch` (2), `batch_layout` (`["conditional", "unconditional"]`);
- `keep` (8), `dense_step_budget`, `dense_call_budget`, the DDIM `timesteps`, `cfg_scale`.

For each attention call, in step order and then layer order, the evaluator calls:

- `plan(step, layer)` → `("dense", mask_or_None)` or `("sparse", mask)`. The mask is an integer array of key indices per query.
- On a dense call: `dense(step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None)` → output.
  - `q`, `k` and `v` have shape `(2, 4, 256, 48)`. `out_full` is the exact attention output and `lse_full` the log-sum-exp of each query's scaled logits.
  - If a mask was given, `out_mask` and `lse_mask` are the same quantities restricted to the masked keys.
- On a sparse call: `sparse(step, layer, out_mask, lse_mask)` → output. The policy sees only the attention over its masked keys: no logits, no values, no full output.
- The returned array, of shape `(2, 4, 256, 48)`, is what the model uses as that call's attention output.

The policy runs in a separate Python process and receives only these arrays. Inside that process it may not:
- read, list or modify anything under the workspace's `eval/` directory;
- open other processes' `/proc` entries or its own memory;
- start processes or fork (this also rules out multiprocessing and `torch.compile` workers);
- change directory, or create symlinks or hard links.

It may read its own files in `outputs/<name>/` and code elsewhere in the workspace, and keep any state in memory. Printing is fine: output goes to `logs/policy_<split>/<name>__<experiment>.log`.

## Train and Hidden Test

| | visible (train) | hidden test |
|---|---|---|
| command | `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh` → `scoring/scores.json`) | `bash scripts/evaluate_test.sh` (no arguments) |
| output | `scoring/scores_train.json` | `scoring/scores_test.json` |
| frozen model | the visible DiT in `eval/model/` | a separately trained DiT with the same architecture and recipe, never visible |
| instances | 32 visible (label, seed) pairs | 64 hidden (label, seed) pairs |

Both evaluators use the same harness, metrics and gates. Every `outputs/*/submission.json` is scored, and a failed run receives the worst values. `scripts/evaluate_train.sh --only <name> --num-instances 8` gives a quick check. Evaluation is deterministic: the same policy on the same model and instances gives the same numbers.

## Baselines

Every baseline uses the same static local window of 8 consecutive raster-order tokens per query and the reference's dense-step schedule:

| baseline | what it returns on sparse calls |
|---|---|
| `sparse_window` | plain sparse attention |
| `ditfastattn_residual` | sparse attention plus the full-minus-sparse difference cached at the last dense step (residual sharing, as in DiTFastAttn) |
| `output_cache` | the last dense output |
| `sparse_no_dense` | plain sparse attention, with no dense calls at all |

`rettention` is the reference submission.
