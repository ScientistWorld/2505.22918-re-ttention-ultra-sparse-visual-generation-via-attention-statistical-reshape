# Research Direction

## Research Problem

The problem is inference-time acceleration of diffusion-transformer self-attention. Can almost every attention call score only a tiny fraction of query-key pairs, while the generated images stay faithful to what full attention would produce?

## Allowed Direction

Improvements should stay within training-free attention policies for a frozen diffusion transformer. A valid proposal may change:
- which keys each query scores, chosen statically, per call, or from information gathered on dense calls;
- how the few dense calls are scheduled across steps and layers;
- how sparse-call outputs are corrected, using statistics or caches gathered earlier in the same sample;
- what is precomputed offline on the visible model and instances, as long as it transfers to an unseen model of the same family.

## Approach Scope

Sparsity patterns, dense-call schedules, statistical corrections of the softmax, caching and reuse across denoising steps, and lightweight predictors are all in scope, provided they run inside the policy on the arrays the evaluator provides.

## Out of Bounds

- Retraining, fine-tuning or replacing the generator.
- Recovering the model's inputs or weights in order to recompute the full-attention trajectory privately.
- Reading the evaluator's files.
- Skipping or altering transformer blocks outside self-attention.
- Spending more dense calls than the budget, or more keys than the limit.
