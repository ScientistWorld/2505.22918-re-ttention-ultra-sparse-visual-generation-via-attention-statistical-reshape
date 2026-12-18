# Problem Definition

## Research Question

Can the self-attention of a pretrained diffusion transformer run at extremely high sparsity, with each query scoring only 1/32 of the keys (96.875% sparsity), on almost every denoising step, while the generated images stay close to the images that full attention would generate from the same noise and label?

## Why It Matters

The cost of self-attention grows quadratically with the number of image or video tokens. If almost every attention call could score only a small fraction of query-key pairs without retraining and without visible drift from the original model's outputs, high-resolution image and long-video generation would become much cheaper. Ordinary sparse attention at this level of sparsity drifts badly from the full-attention result: images turn noisy or collapse.

## Setting in This Gym

- **Model.** A frozen class-conditional diffusion transformer (DiT) generates 32×32 CIFAR-10-style images. Each image is cut into 2×2 patches, giving 256 tokens. The model has 6 transformer blocks with 4 heads each (head dim 48) and adaLN conditioning on timestep and class.
- **Sampler.** Deterministic 20-step DDIM with classifier-free guidance (scale 3). Every model call runs a batch of two rows, `[conditional, unconditional]`, so each sample makes 20 steps × 6 layers = 120 self-attention calls.
- **What a submission controls.** A submission is an attention *policy*. For every self-attention call (denoising step, layer), it either:
  - spends one **dense call**: the evaluator computes full attention and shows the policy the full-attention inputs and outputs for that call, and the policy returns the output to use; or
  - makes a **sparse call**: the policy lists at most 8 keys for every query, the evaluator computes softmax attention over only those keys, and the policy returns the output to use, which may be a correction of what it received.
- **Budget.** Dense calls are capped per sample. One experiment allows 8 steps' worth (48 calls), the other 5 steps' worth (30 calls). The policy chooses which (step, layer) calls are dense.
- **Training-free and model-agnostic.** The frozen model is never updated. The hidden test samples from a model of the same architecture and training recipe that the submission has never seen, so a policy must work on a DiT as given, not on one particular set of weights.

## Success Criteria

A successful policy keeps every call within the budget and the per-query key limit, and generates images whose pixels match the full-attention images closely. Success is measured on average, on the worst instances, and in structure (SSIM). The bar is set by three things:
- how far plain sparse attention drifts (about 8–10 dB PSNR);
- how well simple ways of reusing cached dense results do (about 19–21 dB);
- the reference submission (about 23 dB on the visible model).

Nothing in the setting is at its ceiling: the cap is 60 dB PSNR, and variants that keep better keys score well above the reference.
