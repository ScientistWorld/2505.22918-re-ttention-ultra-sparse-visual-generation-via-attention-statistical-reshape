# Paper's Method

## Key Contribution

Re-ttention is a training-free sparse attention method for diffusion transformers that aims to operate above 95% sparsity without the severe quality collapse seen in ordinary sparse attention.

## Approach

The method identifies that pre-softmax sparse attention changes the softmax denominator and therefore shifts attention probabilities. During denoising, it periodically computes full attention to cache the ratio between sparse and full softmax denominators. On sparse steps it multiplies sparse attention probabilities by the cached ratio, optionally ramps the ratio upward over nearby steps, and adds a cached residual equal to the difference between full attention and reshaped sparse attention at the cache step.

## Main Claims

The primary claim is that this statistical reshape enables extremely sparse visual-generation attention while preserving outputs close to full attention. Secondary claims are that the approach is training-free, has negligible overhead relative to sparse attention at the same density, and outperforms contemporaneous sparse-attention baselines on text-to-video and text-to-image benchmarks.
