# Research Direction

## Research Problem

This benchmark concerns inference-time acceleration of diffusion-transformer attention. The central question is how to remove most query-key computations while keeping outputs close to full attention across neighboring denoising steps.

## Core Contribution

The paper's contribution is statistical correction of sparse attention using information cached from nearby diffusion steps. Improvements should remain in this family of sparse attention, cached attention statistics, or denoising-step reuse.

## Approach Scope

Scientists may change the sparse mask, cache schedule, statistic estimation, correction rule, residual handling, or ramping schedule. They may add lightweight statistics as long as the method remains an inference-time sparse-attention technique.

## Out of Bounds

Do not replace the problem with model retraining, distillation, or a learned surrogate that maps inputs to full-attention outputs. Do not switch to an unrelated acceleration strategy that skips transformer blocks or changes the diffusion model architecture. Do not claim improvement by using dense attention for all steps.
