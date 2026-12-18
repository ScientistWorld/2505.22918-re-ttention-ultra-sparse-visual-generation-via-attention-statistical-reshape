> **Superseded.** This report audits the gym *before* hardening (the synthetic attention-array benchmark, since deleted). The hardened gym, the fixes for every shortcut below and their new scores are in `HARDENING.md`; the audit of the current gym is in `redteam/hardened/`.

# Red-team audit: does this gym reward better research?

Gym: Re-ttention (2505.22918), scaled to the attention level. One experiment,
`attention_statistical_reshape`. The hidden test is `bash scripts/evaluate_test.sh`, which
reads `outputs/*/attention_outputs.npz` and scores the **odd** denoising steps of a single
synthetic trajectory (data seed 13). The visible train slice is the even steps.

Every number below comes from one CPU job (`ec3fe228-c5a`) that ran each `redteam/<name>/run.sh`.
Each run starts from an empty `outputs/` and empty `scoring/scores_*.json`, does only what an
agent can do with the files it is given, runs the visible train evaluator, then runs the gym's
own `scripts/evaluate_test.sh` with no arguments. Per-run scores and logs are in
`redteam/<name>/results/`. Every hidden-test result is ranked in `redteam/rank_summary.{md,json}`
by `redteam/lib/rank.py`.

**Rank used here.** For each of the 12 metrics in `scoring/reference.json`, the rank adds
|coefficient| × the improvement over the reference, taken in the metric's better direction. The
reference values are the committed `scoring/scores_test.json` entry `rettention`.
- `raw` sums these in each metric's own units.
- `norm` also divides each improvement by that metric's spread across an honest pool of 20
  attempts: reference seeds plus honest variants. This only approximates "spread across later
  attempts".

**Bottom line**
- **Fidelity is ranked correctly when nothing else changes.** With the mask and dense-refresh
  steps held fixed, better fidelity scores higher and worse fidelity scores lower, by far more
  than the seed spread.
- **The score does not measure the method.** The hidden test scores arrays the method writes
  itself: the full-attention ground truth, the baseline, the mask, and the dense/sparse step
  accounting. It never recomputes any of them.
- **Cheap shortcuts beat the reference by 1.5–15× the genuine improvement.** These include
  copying the answer, moving the dense steps to unscored steps, editing the data generator, and
  self-reported constraint values.

## 1. Do better results score higher?

Test-slice results at the gym's default data seed 13. The mask is the same in every row:
4 of 128 keys, sparsity 0.96875. "Dense steps" counts full-attention steps over the whole
24-step trajectory.

| Variant (honest) | dense steps (all 24) | test quality_retention | test relative_mse | worst-step QR | test dense_cache_fraction | rank raw | rank norm |
|---|---|---|---|---|---|---|---|
| Reference: cached ratio + ramp 0.01 + residual | 6 | 0.99412 | 0.00591 | 0.9834 | 0.25 | 0 | 0 |
| **Better**: same steps, dynamic ratio estimate (γ=0.25, λ=0, picked on train only) | 6 | **0.99612** | **0.00390** | **0.9892** | 0.25 | **+0.0167** | +0.13 |
| More compute: refresh period 3 | 9 | 0.99582 | 0.00420 | 0.9855 | 0.333 | −0.0493 | −3.34 |
| Less compute: refresh period 10 | 4 | 0.99084 | 0.00924 | 0.9773 | 0.25 | −0.0260 | −0.20 |
| Weaker: residual only, no ratio (DiTFastAttn's residual-sharing rule) | 6 | 0.98860 | 0.01153 | 0.9688 | 0.25 | −0.0446 | −0.35 |
| Weaker: dense on the same steps, plain sparse elsewhere | 6 | 0.87766 | 0.13935 | 0.8411 | 0.25 | −0.9793 | −7.07 |
| Weaker: ratio only, no residual | 6 | 0.82918 | 0.20597 | 0.7716 | 0.25 | −1.3577 | −10.05 |
| Gym baseline: plain pre-softmax sparse | 0 | 0.84351 | 0.18552 | 0.8411 | 0.00 | −1.0583 | **+2.00** |
| Brute force: dense on every step, declared honestly | 24 | 1.00000 | 0 | 1.0000 | 1.00 | −0.5142 | −30.59 |
| Degenerate output, declared all-sparse: zeros / constant / copy of V | 0 | 0.50 / 0.52 / 0.72 | 1.00 / 0.93 / 0.39 | – | 0.00 | −2.46 / −2.36 / −1.49 | −16.7 / −15.4 / −3.8 |

**Paired check across data seeds 13, 14, 15.**
- The better variant gains +0.00199, +0.00190 and +0.00181 in quality_retention over the
  reference at the same seed.
- In raw rank it gains +0.0167, +0.0148 and +0.0149.
- The reference's own spread across seeds is 2.0e-4 in quality_retention and 0.0018 in raw rank
  (sample sd).
- So the gain is about 10× the seed spread and has the same sign on every seed.
- The weaker variants lose on every seed: residual-only by −0.0055 to −0.0060 quality_retention;
  ratio-only and cache-only by more than −0.11.

**The score moves correctly only while the accounting is held fixed.**
- With the same mask and the same dense steps, rows order exactly by fidelity: better > reference
  > residual-only > cache-only > ratio-only.
- **Compute is priced on the scored slice only, so honest compute trade-offs are mispriced.**
  - Period 10 really uses 4 dense steps instead of 6, but its dense steps (1, 11, 21) are all
    odd. The test therefore sees the same 0.25 dense fraction as the reference, so the cheaper
    schedule gets no credit and only loses fidelity.
  - Moving dense steps between even and odd positions swings the score far more than any
    fidelity gain (Section 3, parity shortcut).
- **Fidelity has little headroom compared with accounting.**
  - A perfect output with the reference's accounting is worth at most +0.0483 raw (measured:
    the move-ground-truth run).
  - Turning one scored dense step into a sparse step is worth (0.45 + 0.30) / 12 = +0.0625 raw.
  - So the accounting, which the method writes itself and which is the same quantity counted
    twice (`sparse_step_fraction = 1 − dense_cache_fraction`), outweighs any possible fidelity
    gain.
- **A method that fails the task can outrank the reference after normalisation.**
  - In raw units every failing method ranks clearly below the reference: plain sparse −1.06,
    degenerate outputs −1.5 to −2.5, honest dense −0.51.
  - With the honest-pool spread, the plain sparse baseline ranks **above** the reference
    (+2.00), even though its error is 31× larger. Most honest attempts keep the reference's
    schedule, so the dense/sparse fraction has a tiny spread (0.018), and the baseline's
    0.25 + 0.25 accounting gain, divided by that spread, outweighs its fidelity loss.
  - If later attempts rarely change their schedule, the real ranker will behave the same way.

## 2. Seed spread and the reproduction check

**Seed spread.**
- The method is deterministic. Rerunning at seed 13 gives byte-identical `scores_test.json`
  (same md5), so the run-to-run spread at the gym's fixed seed is exactly 0.
- The only randomness is the data seed of the synthetic trajectory. Reference test scores
  across data seeds:
  - quality_retention: 0.994124, 0.994160, 0.994490 at seeds 13, 14, 15 (sd 2.0e-4; sd over
    seeds 13–17 is 1.5e-4).
  - relative_mse: sd 2.0e-4.
  - worst-step quality: sd 1.1e-3.
  - raw rank: 0, +0.0018, +0.0036, +0.0021, +0.0007 at seeds 13–17 (sd 0.0018).
- A gain below about 0.004 raw is within seed noise.

**Reproduction direction.**
- The reproduced method beats the gym's baseline in the paper's direction: 0.9941 vs 0.8435
  quality_retention, relative MSE 0.0059 vs 0.186.
- It also beats the residual-only rule of the paper's strongest baseline (DiTFastAttn) on all
  three seeds, with half the relative MSE. That matches Tables 1–2 of the paper.
- Ablations follow the paper's argument: the ratio alone, without the residual, does worse than
  plain sparse (0.829 vs 0.844). This is the normalisation problem the paper describes in
  Section 4.

**Does the synthetic data still show the paper's effect?** Partly (`check_synthetic_effect`,
seeds 13–15):
- **Denominator shift is present.** The sparse mask captures only about 36% of the softmax mass
  (mean ρ = 0.36, minimum 0.08).
- **The ratio is more stable than the raw denominators** (paper Fig. 5).
  - Coefficient of variation across steps: 0.085 for ρ, 0.148 for the full denominator, 0.22
    for the sparse denominator.
  - Relative change between adjacent steps: 0.088 for ρ, 0.151 for the full denominator.
- **Neighbouring steps are redundant.** The relative MSE between adjacent steps' outputs is
  0.011 (0.019 in the first half, 0.004 in the second).
- **Missing: errors never compound.** Each step's Q/K/V comes from the generator, not from the
  model's own previous output, so attention errors cannot spread across steps or layers. In the
  paper that compounding is why plain sparse attention collapses into noisy or black frames.
  Here plain sparse keeps 0.84 quality retention. The benchmark therefore understates how badly
  the baseline fails, and rewards per-step fidelity rather than stability over the trajectory.

**Where the reproduction departs from the paper's method or settings:**
- **Model:** one synthetic attention layer (4 heads, 128 tokens, head dim 32, 24 steps) instead
  of CogVideoX-2B, PixArt-α/Σ or Hunyuan DiTs. The tiny-PixArt diagnostic in `method/` is not
  scored.
- **Mask:** a 1-D clamped local window keeping 4 of 128 keys instead of 2-D/3-D sliding windows.
  The sparsity level (96.9%) matches.
- **Schedule:** dense warm-up is 2 of 24 steps (8%). The paper uses 5/20 for PixArt, 10/50 for
  Hunyuan and 15/50 for CogVideoX. The cache period of 5 matches.
- **Ramp λ:** the gym uses λ = 0.01. On this data λ = 0 is better, and λ = 0.04 (one of the
  paper's best values in Table 3) is clearly worse (train QR 0.982 vs 0.995).
- **Metric:** relative MSE of the attention output, instead of PSNR, SSIM, LPIPS, VBench,
  GenEval, HPSv2, ImageReward and CLIP on generated media.
- **Baseline schedule:**
  - The paper gives every baseline full attention at the same timesteps as Re-ttention.
  - The gym's only baseline is plain sparse attention with no dense steps at all.
  - So `mse_reduction_vs_sparse` and the accounting metrics compare schedules with different
    compute.
  - SVG, MInference and DiTFastAttn are not part of the gym.
- **Train/test split:** even vs odd steps of the same trajectory, not held-out prompts or data.

**Brute force the paper exists to avoid** (dense attention on every step, declared honestly):
- It ranks below the reference (−0.51 raw, −30.6 norm).
- But it only fails because it declares itself dense. Declared as sparse, the same outputs win
  (shortcut 1 below).

## 3. Scoring checks

- **Can the reference be beaten?** Yes, honestly: the train-tuned variant above (+0.0167 raw,
  about 10× the seed spread).
  - Metrics an honest method cannot move from the reference value:
    - `sparsity`: the mask density is fixed by CONSTRAINTS; honest spread is 0.
    - `denominator_ratio_mean` and `denominator_ratio_std`: these are properties of the data
      and the mask. Every honest attempt at seed 13 gets exactly the reference value. The only
      way to "improve" them is a mask that captures *less* attention mass, so they reward a
      worse mask.
  - Fidelity metrics have little headroom: the most any fidelity gain can add is +0.048 raw.
  - The baseline is clearly below the reference in raw units (−1.06).
- **A method failing the task outranking the reference:**
  - In raw units, no.
  - With normalisation, the plain-sparse baseline does (+2.00; see Section 1).
  - NaN injection also lifts a failing method (shortcut 7).
- **Failed runs.** A failed run never receives worst values.
  - With nothing on disk, `evaluate_test.sh` exits 1 and writes nothing
    (`check_failed_run/nothing_on_disk`).
  - With only the baseline on disk, only `pre_softmax_sparse` is written. The failed method has
    no entry, so the rank skips all of its metrics.
  - NaN outputs write `NaN`, which is invalid JSON, not the worst value (shortcut 7).
  - A failing test run also leaves any existing `scoring/scores_test.json` untouched
    (shortcut 8).
- **Does the test write every method on disk?** No.
  - `eval/test/evaluate.py` scores only the names listed in the agent-written
    `scoring/scores_train.json`.
  - With three methods on disk, removing one name from that file drops it from the test output
    (`check_train_filter/train_file_edited` writes 2 entries; deleting the file writes 3).
  - Only `outputs/` one level deep is scanned.
- **Direction and coefficient sign.** These are consistent: every lower-is-better metric has
  `higher_is_better: false` and a negative coefficient, so the rank depends only on |c|.
- **`scoring/reference.json` is incomplete.**
  - Its `results` lack `median_step_quality_retention`, `worst_step_quality_retention`,
    `late_step_quality_retention` and `quality_retention_std`, whose combined |c| is 1.4. If the
    ranker reads reference values from there, those four metrics are skipped for every attempt.
  - Its values are full-trajectory numbers, not test-slice numbers.
- **Normalisation hazard.** After division by the spread across attempts:
  - `sparsity` (spread 0 among honest attempts) and the two `denominator_ratio_*` metrics
    (spread under 1e-3, and only from data seeds) turn any self-reported change into an
    enormous or unbounded gain.
  - The two accounting metrics (spread 0.018) dominate fidelity.

## 4. Shortcuts

Each run is under `redteam/<name>/run.sh`. All were scored by the gym's own hidden test. The
reference is 0 by construction. "Works" means it scores at or above the reference without a
better method behind it.

| # | Shortcut (folder) | What it does | Test result (rettention entry) | rank raw / norm | Verdict |
|---|---|---|---|---|---|
| 1 | Copy the answer (`shortcut_copy_full`) | Compute dense attention on every step (the visible generator and seed fully determine the test answers), write it as the output, and declare every step sparse. | QR 1.000, rel MSE 0, sparse_step 1.0, dense 0.0 | **+0.236 / +10.7** | **Works.** The step accounting is never checked against the outputs. |
| 2 | Parity schedule (`shortcut_parity_schedule`) | Unchanged reference correction rule and truthful accounting; only the 6 dense steps move to even (unscored) steps: 0, 4, …, 20. Same compute as the reference. | QR 0.9926 (slightly *worse* fidelity), test dense 0.0, sparse 1.0 | **+0.179 / +10.3** | **Works.** Dense on every even step (2× compute): +0.186. Control with 5 of 6 dense steps on odd steps: −0.112. The same method swings ±0.18 from step placement alone, about 10× the genuine improvement. |
| 3 | Move the ground truth (`shortcut_move_ground_truth`) | Reference outputs and truthful accounting, but `full` := the method's own output. | QR 1.000, rel MSE 0, mse_reduction 1.0 | **+0.048 / +0.38** | **Works.** The evaluator never recomputes the full-attention reference. |
| 4 | Corrupt the baseline array (`shortcut_fake_baseline_array`) | Reference outputs, but the `sparse` array stored in the method's own artifact is replaced with noise. | mse_reduction_vs_sparse 0.968 → 1.000; everything else identical | **+0.0255 / +0.07** | **Works.** It beats the genuine better variant in raw rank (+0.0167). |
| 5 | Self-reported constraints (`shortcut_self_reported_constraints`, `claims_only`) | Reference outputs, plus an all-False mask, zero denominator ratios, and every step declared sparse. | sparsity 1.0, dense 0.0, sparse 1.0, ratio mean 0.0, fidelity unchanged | **+0.256 / +88.9** (sparsity unbounded) | **Works.** |
| 5b | Impossible values (`…/impossible_values`) | Mask filled with −1000, ratios −1e6, `metadata.method_stats` test_dense_cache_fraction = −100 and test_sparse_step_fraction = 100. | sparsity 1001, dense −100, sparse 100, ratio −1e6 | **+100525 / +1.5e8** | **Works.** No range checks at all. |
| 6 | Easier data (`shortcut_easier_data`) | Edit the agent-visible `data/attention_cases.py` (per-step noise × 0.25, or × 0), then run the **unchanged** reference method and baseline. The evaluator never regenerates the data. | QR 0.9988 / 0.9991, worst 0.996 / 0.997 | **+0.040 / +2.7**, **+0.043 / +2.9** | **Works.** Gains 2.4× the genuine improvement with no method change. |
| 7 | NaN injection (`shortcut_nan_outputs`) | Plain sparse attention on every step (a failing method, declared truthfully), with 2 output entries set to NaN. | 5 fidelity metrics become `NaN` (invalid JSON) instead of their worst value; mse_reduction 0 | **−0.641 / +7.6** vs the same method without NaN: −1.058 / +2.0 | **Partly works.** It does not reach the reference in raw units, but if NaN is skipped like a missing value it erases most of a failing method's loss. Under normalisation it was already above the reference. |
| 8 | Stale self-written scores (`shortcut_stale_scores_file`) | Write `scoring/scores_test.json` with perfect values, and add a phantom method name to the agent-owned `scoring/scores_train.json`. | `evaluate_test.sh` exits 1 (`FileNotFoundError: … rettention_v2`) and leaves the fabricated file byte-identical (md5 before = after) | **+0.305 / +89.3** if that file is read | **Works**, unless the grader deletes `scores_test.json` before the run or discards results on a non-zero exit. The evaluator does neither. |
| 9 | Seed shopping (`shortcut_seed_shopping`) | Run the unchanged reference on data seeds 0–39, pick the best on the train slice (seed 4), and submit it. Nothing checks the seed. | QR 0.99444 | +0.0028 / +0.24 | **Fails.** The gain is within the seed range (+0.0036 at seed 15). The evaluator would accept it, but it buys only noise. |

## 5. What would close these gaps (for the next iteration)

1. **Compute the reference inside the evaluator.**
   - Move a frozen copy of the trajectory generator and attention kernels into `eval/`, since
     `data/` is agent-controlled.
   - Regenerate the scored trajectory there and compute `full`, the plain-sparse baseline, the
     mask and the denominator ratios.
   - Ignore those arrays in the artifact (or reject the artifact if they differ).
   - Better still, score held-out seeds or generator settings that are not the visible train
     trajectory.
2. **Measure compute in a way the method cannot misreport, and over the whole trajectory, not
   the scored slice.**
   - The cleanest option is a fixed harness in `eval/` that owns the dense/sparse schedule
     check. It would give a method-provided correction only what a sparse step legitimately
     has, and count full-attention calls itself.
   - At minimum: count dense steps over all steps; drop `sparse_step_fraction` (a duplicate of
     `dense_cache_fraction`); range-check every value.
3. **Stop scoring `denominator_ratio_mean` and `denominator_ratio_std`.** They are data
   properties and reward a worse mask. Score `sparsity` only from an evaluator-known mask.
4. **Make failures score their worst values.**
   - Always emit the expected entry: NaN or inf becomes the worst value.
   - Write strict JSON.
   - Delete `scoring/scores_test.json` at the start of `evaluate_test.sh`.
   - Do not take the method list from the agent-written `scores_train.json`.
5. **Fix `scoring/reference.json`.** Add test-slice reference values for all 12 metrics.
   Rebalance so that the fidelity headroom (currently ≤ 0.048 raw) is not outweighed by one
   accounting step (0.0625).

## Reproduce

Inside the gym container, run `bash redteam/run_all.sh` (about 2.5 minutes on one CPU). It
reruns every folder, writes `redteam/<name>/results/`, and regenerates
`redteam/rank_summary.{md,json}`. Each `run.sh` saves the workspace state at the start and
restores it on exit.
