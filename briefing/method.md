# Paper's Method

## Key Contribution

Re-ttention is a training-free sparse attention method for diffusion transformers. It aims to run above 95% sparsity without the severe quality collapse that ordinary sparse attention shows there.

## Approach

Pre-softmax sparse attention changes the softmax denominator, and therefore shifts the attention probabilities. Re-ttention corrects for this across denoising steps.
- **Cache steps.** It computes full attention on a few steps: warm-up steps plus a refresh every few steps. On these it caches, per query, the ratio ρ of the sparse to the full softmax denominator (Eq. 8). It also caches the residual R = full output − ρ · sparse output (Eq. 10).
- **Sparse steps.** It multiplies the sparse attention output by the cached ratio and adds the cached residual: ρ · O_sparse + R (Eq. 9).
- **Ramp.** It optionally ramps ρ upward by λ after each sparse step (Sec. 4.3).

The sparse pattern itself is a static local window. In the official PixArt code this is a band over the raster-ordered token sequence.

## Main Claims

- **Primary.** The statistical reshape lets visual-generation attention run at extreme sparsity while its outputs stay close to full attention.
- **Secondary.**
  - The method is training-free.
  - It adds negligible overhead over sparse attention at the same density.
  - It outperforms contemporaneous sparse-attention baselines (DiTFastAttn, SVG, MInference) on text-to-video and text-to-image benchmarks.

## Reference Implementation in This Gym

- **Policy.** `method/rettention_policy.py` implements Eqs. 8–10 and the ramp, using the band mask with 8 keys per query.
  - Main experiment: dense steps 0–5, 10 and 15, the paper's PixArt protocol.
  - Short-warm-up experiment: dense steps 0, 1, 6, 11 and 16.
- **Ramp calibration.** `method/calibrate_rettention.py` chooses λ on the visible instances from the paper's ablation grid {0, 0.01, 0.02, 0.04}. It picks 0.04 in both experiments, the value in the official code.
- **Building the submission.** `bash scripts/method.sh` writes `outputs/rettention/`.
