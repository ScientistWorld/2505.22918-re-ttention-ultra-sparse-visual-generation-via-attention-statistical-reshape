# Research Direction

## Research Problem

This benchmark concerns inference-time acceleration of diffusion-transformer attention. The central question is how to remove most query-key computations while keeping outputs close to full attention across neighboring denoising steps.

## Allowed Direction

Improvements should remain within inference-time sparse attention for diffusion-transformer denoising. A valid proposal may change how sparse attention is selected, scheduled, corrected, or accounted for, as long as it still produces accelerated attention outputs for the same frozen model and denoising inputs.

## Approach Scope

Scientists may adjust attention sparsity patterns, step schedules, lightweight correction signals, or comparable inference-only mechanisms. The method should operate on the attention computation itself rather than relying on retraining or replacing the generator.

## Out of Bounds

Do not replace the problem with model retraining, distillation, or a learned surrogate that maps inputs to full-attention outputs. Do not switch to an unrelated acceleration strategy that skips transformer blocks or changes the diffusion model architecture. Do not claim improvement by using dense attention for all steps.
