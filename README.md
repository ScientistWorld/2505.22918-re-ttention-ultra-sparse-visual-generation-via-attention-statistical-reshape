# Re-ttention: Ultra Sparse Visual Generation via Attention Statistical Reshape

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.22918"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.22918-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.22918](https://arxiv.org/abs/2505.22918) |
|:---|:---|
| **Domain** | Efficient generative vision / diffusion transformers |
| **TL;DR** | The paper proposes a training-free way to make diffusion-transformer attention extremely sparse by correcting sparse softmax statistics with cached denominator ratios and residuals. |

## Summary

Diffusion transformers produce high-quality images and videos, but global attention becomes expensive at high resolutions and long video lengths. Ordinary sparse attention becomes unstable at very high sparsity because it changes the softmax normalization statistics. Re-ttention periodically caches full-attention statistics, rescales sparse attention with the cached denominator ratio, and adds a residual cache. The paper reports strong text-to-video and text-to-image quality at around 96.9% sparsity.

## Problem

Can visual diffusion transformers reduce self-attention computation at extremely high sparsity while preserving the outputs and downstream generation quality of full attention?

## The paper's method

Re-ttention is a training-free sparse attention method for diffusion transformers that aims to operate above 95% sparsity without the severe quality collapse seen in ordinary sparse attention.

## Key results of the paper

- On CogVideoX-2B video generation, Re-ttention at 96.9% sparsity reports PSNR 27.96, SSIM 0.894, and LPIPS 0.059 versus full attention.
- On PixArt and Hunyuan image generation, Re-ttention outperforms sparse baselines across GenEval, HPSv2, LPIPS, ImageReward, and CLIP score in the reported tables.

## Run it

```bash
pip install sciworld
sw research 2505.22918 --mode innovate --agent claude-code
sw evaluate 2505.22918
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

