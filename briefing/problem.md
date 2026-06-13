# Problem Definition

## Research Question

Can visual diffusion transformers reduce self-attention computation at extremely high sparsity while preserving the outputs and downstream generation quality of full attention?

## Why It Matters

Self-attention cost grows quadratically with image or video token count. A successful solution would make high-resolution image and long-video generation cheaper without retraining the underlying generative model or visibly degrading outputs.

## Success Criteria

A successful system should run during inference on a pretrained visual transformer, use only a small fraction of query-key pairs, closely match full-attention outputs, and maintain image/video quality metrics under fixed model, prompt, and sampling settings.
