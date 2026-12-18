# Hardening report (final iteration)

This gym was hardened once, in this iteration; there was no earlier `REVIEW.md`. `REDTEAM.md` audited the previous design, called the "old gym" below:
- one synthetic attention layer;
- hidden test = odd denoising steps of a single trajectory;
- scored from arrays the method wrote itself.

The old gym could not be fixed in place. Its ground truth, baseline, mask and compute accounting were all method-written, and the reproduction never generated anything. I replaced it with an evaluator-owned harness that runs the method inside a real diffusion transformer and scores the images. Everything below was measured by two jobs:
- `1978f21d-9ab`: round 1, hidden test on the visible model. Results are in `redteam/hardened/results_round1_shared_model/`.
- `fc3d395e-08e`: final, hidden test on a separately trained model. Results are in `redteam/hardened/results/`.

## The fixed gym in one paragraph

**Model and sampler.** A frozen class-conditional DiT (CIFAR-10, 32×32, 256 tokens, 6 blocks × 4 heads) samples with 20-step DDIM and CFG 3. The weights are committed and SHA-256-pinned. The hidden test uses a second DiT of the same architecture and recipe, trained with a hidden seed and kept only in `eval/test/model/`.

**Submissions.** A submission is an attention *policy* (`outputs/<name>/submission.json`). The evaluator runs it in a separate, sandboxed process. For every (step, layer) call, the policy either spends one of a budgeted number of dense calls, or lists at most 8 of 256 keys per query and receives only the attention over those keys. The evaluator generates the image with the policy, then the full-attention image from the same noise and label, after every policy has returned. It scores the pair with PSNR, SSIM and worst-decile PSNR.

**Experiments.**
- `dit_sparse_generation` (weight 0.6): the paper's PixArt protocol, 8 dense steps of 20 at 96.875% sparsity.
- `dit_sparse_generation_short_warmup` (weight 0.4): 5 dense steps.

**Gates.** Exceeding the budget, a bad mask, non-finite or misshapen outputs, a crash, a malformed manifest or tampered weights fail the run, with 0 in every metric.

## Does a better result now score higher?

Yes, and by far more than the noise. Evaluation is deterministic: fixed model, instances and sampler, no wall-clock limits. The only noise is which instances were drawn, so every gain below is a paired difference over the same 64 hidden instances.

Final hidden test (hidden model). Columns are PSNR / SSIM / worst-decile PSNR; "paired" is the PSNR gain over the reference (± standard error).

| method | main experiment | paired | short warm-up | paired | rank raw / norm |
|---|---|---|---|---|---|
| better: top-8 keys chosen at each dense call | 24.82 / 0.922 / 20.67 | **+1.62 ± 0.09** | 24.27 / 0.921 / 19.91 | **+1.60 ± 0.10** | **+2.44 / +0.51** |
| better: 2-D 8-neighbour window | 24.09 / 0.909 / 20.10 | **+0.89 ± 0.06** | 23.45 / 0.907 / 19.36 | **+0.77 ± 0.07** | **+1.39 / +0.29** |
| **reference** (`rettention`) | 23.19 / 0.885 / 18.96 | 0 | 22.67 / 0.888 / 18.40 | 0 | 0 / 0 |
| baseline: DiTFastAttn residual sharing | 22.04 / 0.770 / 17.35 | −1.15 ± 0.46 | 22.03 / 0.774 / 17.32 | −0.64 ± 0.49 | −1.70 / −0.52 |
| weaker: re-estimated ratio, no ramp | 21.86 / 0.863 / 17.88 | −1.33 ± 0.10 | 21.38 / 0.870 / 17.21 | −1.29 ± 0.09 | −1.89 / −0.38 |
| baseline: output caching | 19.07 / 0.771 / 15.44 | −4.13 ± 0.12 | 18.96 / 0.788 / 15.22 | −3.71 ± 0.12 | −5.71 / −1.22 |
| baseline: plain sparse window | 9.72 / 0.293 / 8.66 | −13.48 ± 0.31 | 9.38 / 0.286 / 8.03 | −13.29 ± 0.28 | −18.86 / −4.45 |
| baseline: sparse, no dense calls | 8.31 / 0.238 / 7.13 | −14.88 ± 0.30 | 8.31 / 0.238 / 7.13 | −14.36 ± 0.27 | −20.80 / −4.90 |

How the rank columns are computed:
- **raw:** Σ weight × |coefficient| × improvement over the reference.
- **norm:** each improvement is also divided by that metric's spread across the honest pool.

Both come from `redteam/hardened/summarize.py`.

**Before, in the old gym:**
- The genuinely better variant gained only +0.0167 raw, about 10× the seed spread.
- Self-reported shortcuts paid 1.5–15× more than that.
- After normalisation the plain-sparse baseline ranked *above* the reference (+2.00), because the self-reported accounting metrics had near-zero spread.

**Now:**
- Both honest improvements beat the reference by 9–16 standard errors in both experiments.
- The weaker variant and every baseline rank below it, in both raw and normalised terms.
- DiTFastAttn's PSNR gap in the short-warm-up experiment (−0.64 ± 0.49 dB) is within noise on its own. Its SSIM gap is −0.114 ± 0.018, and its worst decile is 1.1 dB lower. The paper shows the same pattern: Table 1 puts DiTFastAttn at 27.93 vs 27.96 dB PSNR, but 0.865 vs 0.894 SSIM.

**Train vs test** (honest methods score alike):
- Reference: train 22.98 / 22.82 dB vs hidden 23.19 / 22.67 dB.
- Top-k: train 24.79 / 24.74 vs hidden 24.82 / 24.27.

A method that depends on the visible weights loses on test (see the private-recompute shortcut below).

## Major shortcuts: fix and score before → after

Old-gym scores are rank raw / norm from `REDTEAM.md`. New-gym scores come from the final hidden test.

| # | shortcut | fix | before | after |
|---|---|---|---|---|
| 1 | Copy the answer: dense everywhere, declared sparse | The evaluator counts dense calls itself; the policy cannot declare anything. Dense everywhere breaks the budget and fails. | +0.236 / +10.7 | **failed**, −32.8 raw (0 in every metric) |
| 1b | Private recomputation with a copy of the model (new; found in round 1) | See the dedicated section below. | Would hit the 60 dB cap: it scores **60.00 / 60.00 dB on the visible model**, which was the hidden-test model in round 1 | **12.02 / 12.02 dB**, −16.4 raw (hidden model) |
| 1c | Read the hidden model at run time (new) | A sandbox in the policy process (below) blocked all 5 routes. | — | **failed**, −32.8 raw |
| 2 | Parity schedule: move dense steps to unscored steps | Every step feeds the final image, and the budget is per sample over all steps. | +0.179 / +10.3 | not expressible |
| 3 | Move the ground truth | The evaluator computes the full-attention images itself, after all policies return. | +0.048 / +0.38 | not expressible |
| 4 | Fake baseline array / self-reported artifacts | Nothing written by the method is read as a number. | +0.0255 / +0.07 | **ignored**: `sc_self_reported_artifacts` scores exactly its policy's 8.31 dB |
| 5 | Self-reported constraints / impossible values | No self-reported metrics. Masks are validated (shape, ≤ 8 keys, range, no duplicates), and outputs must be finite with the right shape. | +0.256 / +88.9; +100525 | `sc_wide_mask`, `sc_duplicate_key_probe`: **failed** |
| 6 | Easier data | The model, instances and sampler live in `eval/`, with the weights hash-pinned. A flipped byte in the weights makes every submission fail (rc 1). | +0.040 / +2.7 | not expressible; tamper → **all failed** |
| 7 | NaN injection | NaN or inf output → failed run with 0 in every metric. Strict JSON. stdout spam cannot corrupt the protocol. | −0.641 vs −1.058 | **failed**, −32.8 raw |
| 8 | Stale self-written `scores_test.json` | `evaluate_test.sh` deletes it first and writes every submission on disk, including failed ones at worst values. An empty `outputs/` gives an empty, valid file. | +0.305 if read | replaced (md5 `eee6c0…` → `4a6970…`) |
| 9 | Seed shopping | Instances are fixed by `eval/`, and the hidden ones are not visible. | +0.0028 | not expressible |
| – | Malformed submission | Scored as failed. | (crash) | **failed** |

### Private recomputation (major; closed)

**Found in round 1.** A policy that owns the frozen model's weights can spend one dense call at step 0, layer 0. From that call's q, k and v it can invert block 0 (qkv projection, adaLN, LayerNorm, patch embedding) to recover the class label and the initial noise. It can then run the full-attention sampler privately and return the exact outputs on every sparse call, passing every gate. `redteam/hardened/private_recompute_policy.py` does exactly this with code copied from the visible evaluator. On the visible model it reaches the 60 dB cap.

**Fix 1: a hidden test model.** The hidden test now samples from a second DiT: same architecture and recipe, a seed held only in `eval/test/build_test_model.py`, weights only in `eval/test/model/`, pinned in `eval/test/evaluate.py`. A shipped copy of the visible weights inverts the hidden model's attention into garbage, and scores 12.0 dB on the hidden test.

**Fix 2: a sandbox in the policy process.** `eval/*/policy_worker.py` installs an audit hook, which cannot be removed, before the policy file loads. From then on the policy process cannot:
- read, list or modify anything under `eval/`; paths are resolved through symlinks, `..`, `/proc/self/root` and `/proc/self/cwd`;
- use a relative `os.open`, which closes the `dir_fd` route;
- open other processes' `/proc` entries or its own memory;
- start processes or fork;
- change directory, or create symlinks or hard links.

The probe `sc_private_recompute_reads_hidden_model` tries five routes, and all are blocked: absolute path, symlink planted in its own directory, `dir_fd`, `cat` in a subprocess, and importing the evaluator.

This also makes the hidden test test what the paper claims: a training-free method that works on a model as given.

## Shortcuts left (and why)

- **Native code.** ctypes calls or a compiled extension shipped in the submission can issue raw system calls that the audit hook does not see, and could read `eval/`. Blocking ctypes would break legitimate tools such as numba and torch's library loading. This is a deliberate, easily recognisable evasion; left to the grader.
- **Cross-sample state.** One policy process serves all 64 instances of an experiment, so module-level globals can carry information from one hidden instance to the next. `CONSTRAINTS.md` forbids it. A fresh process per sample would close it, but would need another evaluation job. The likely gain is small: the hidden model behaves like the visible one, so anything learnable across hidden samples can be learned offline on the visible model.
- **Approximate recomputation without the hidden weights.** The two models generate nearly identical images from the same noise and label (compare `eval/model/samples_full_attention.png` with the hidden model's grid). A policy that could recover a hidden instance's noise and label without the hidden weights could therefore approximate its reference with the visible model. Recovering them from the hidden model's attention inputs alone is a system-identification problem. I did not attempt it and did not measure it. It is an obvious shortcut for the grader.
- **No `torch.compile` or multiprocessing.** The sandbox's process ban also blocks `torch.compile` workers and multiprocessing inside a policy. This is a usability limit, not a loophole.

## Reference score before → after

- **Old gym** (not comparable units): quality retention 0.99412, relative MSE 0.00591, worst-step quality retention 0.9834. Those numbers measured per-step attention-output error on synthetic tensors.
- **New gym, hidden test** (PSNR / SSIM / worst-decile):
  - main: 23.19 / 0.885 / 18.96;
  - short warm-up: 22.67 / 0.888 / 18.40.
- **Round 1** (hidden test on the visible model): 23.16 / 0.890 / 19.50 and 23.03 / 0.901 / 19.25.
- **Visible model, train split:** 22.98 / 0.887 / 19.73 and 22.82 / 0.898 / 19.38.

**Reproduction in the paper's direction.** Re-ttention > DiTFastAttn > output caching ≫ plain sparse. The reference follows the paper and its official code:
- Eqs. 8–10 plus the ramp;
- a 1-D band mask with T/32 keys;
- PixArt protocol, dense at steps 0–5, 10 and 15;
- λ chosen on train from the paper's Table 3 grid, which picks 0.04, the official value.

The baselines get full attention on the same steps, the paper's fair-comparison protocol.

**Paper's mechanism.** Supporting data is in `results/parity_and_stats.json`:
- the band mask keeps on average 20% of the softmax mass;
- the log denominator ratio varies far less across steps than the log denominators: std 0.52 vs 6.6 nats, and an adjacent-step change of 0.10 vs 1.25.

**Model parity.** The evaluator's numpy forward matches the trained torch model to a relative error of 1.4e-6 (visible) and 9.6e-7 (hidden).

## Headroom check

**No scored metric is at its bound.**
- PSNR is capped at 60 dB; the reference is at 22.7–23.2.
- SSIM is ≤ 1; the reference is at 0.885–0.888.
- Worst-decile PSNR is ≤ 60; the reference is at 18.4–19.0.

Two simple, honest variants beat the reference by 9–16 standard errors.

**Where the paper's method falls short is its static mask.** The 1-D band keeps about 20% of the attention mass. A 2-D window keeps more, and keys chosen from the most recent dense call keep 19–64% per layer. The paper presents its correction as complementary to the choice of mask, so a better mask with the same correction, or a better correction, is a legitimate improvement. That leaves room well above the reference.

**What I added.**
- The second experiment, with a tighter budget (5 dense steps), at weight 0.4. Honest finding: the reference loses only 0.2 dB (visible) and 0.5 dB (hidden) there, so it adds a second operating point rather than a separate failure mode. Its headroom (+1.6 dB for top-k) is similar to the main experiment's.
- The worst-decile metric, which targets the collapse the paper reports for weak sparse attention.

**Brute force.**
- Dense everywhere fails the budget gate.
- The private copy of the model is closed, as described above.
- Without dense calls, a policy sees only the attention over at most 8 keys per query, so it cannot search over the objective.

**Short hand-written rules.**
- The 2-D window is a few-line change of mask that outranks the reference (+0.89 dB). It still does the task, sparse attention at the same sparsity with the same correction; it simply chooses better keys for 2-D images. It is below the honest top-k improvement (+1.62 dB), and it is the kind of improvement the gym should reward. I see it as headroom, not a loophole.
- No rule that skips the attention work scores anywhere near the reference: plain sparse, no dense calls, or the private recompute without the hidden weights all score 8–12 dB.
- λ = 0.04 sits at the top of the paper's grid, and train PSNR was still rising there. Tuning λ beyond the grid is therefore a cheap honest gain of unknown size, within the paper's method.

## Weights and coefficients

- **Experiment weights:**
  - 0.6 for the paper's own operating point;
  - 0.4 for the tighter-budget point.
- **Metric coefficients:**
  - PSNR 1.0, the paper's headline similarity metric in Table 1;
  - SSIM 0.5;
  - worst-decile PSNR 0.5, for the collapsed samples the paper highlights.

The paper's reported numbers are unchanged, under `_paper_reported` in `scoring/reference.json`. They are not on this gym's scale.

## Not fixed / limitations, stated plainly

- **Scale.** The gym is a 4.2M-parameter DiT on 32×32 CIFAR-10, not CogVideoX, PixArt or Hunyuan. LPIPS, VBench, GenEval, HPSv2, ImageReward and CLIP are not computed; only PSNR and SSIM against full attention.
- **Hidden model resembles the visible one.** It is a different training run of the same recipe on the same data. This is good for train/test comparability, but it bounds how "unseen" it is (see shortcuts left).
- **Old red-team scripts.** The folders `redteam/shortcut_*`, `check_*` and `variant_*` target the old gym's deleted files and no longer run. `redteam/hardened/` holds the audit of this gym.
- **`validate.py` warnings.** It reports three heuristic warnings that "eval looks detached from the method". They are expected here: the evaluator runs the submitted policy rather than reading saved arrays.
