# Experiment Overview

Both experiments ask the same question. When almost every self-attention call of a frozen diffusion transformer may score only 8 of 256 keys per query, how close can the generated images stay to the images full attention would produce from the same noise and label? The hidden test asks it on a model and on instances the submission has never seen.

Each experiment reports three numbers:
- `psnr_db`, the primary metric;
- `ssim`;
- `worst_decile_psnr_db`, which captures samples that collapse.

Breaking a compute or validity rule (dense-call budget, keys per query, finite outputs) fails the experiment with the worst value in every metric. The constraint side of the claim is therefore enforced, not traded against fidelity.

## dit_sparse_generation (weight 0.6)

This is the paper's operating point: 20 denoising steps with 8 steps' worth of dense calls per sample, and 96.875% sparsity on every other call. It establishes whether a sparse-attention policy can keep extreme-sparsity generation faithful to full attention. The comparison points are:
- plain sparse attention, which collapses to about 8–10 dB;
- simple reuse of dense results (about 19–21 dB);
- the reference.

## dit_sparse_generation_short_warmup (weight 0.4)

The same task with only 5 steps' worth of dense calls per sample. It establishes whether faithfulness holds when the expensive calls become scarcer, so that more of the early, fast-changing high-noise steps must also be served sparsely. It is not a table in the paper. It is an extra operating point that rewards policies that spend a smaller dense budget well.
