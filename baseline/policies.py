"""Baseline attention policies for the gym harness.

All baselines use the same static sliding-window mask (T/32 keys per query) and,
following the paper's fair-comparison protocol, full attention at the same
denoising steps as Re-ttention. They differ only in what they return on
sparse steps:

* SparseWindowPolicy      plain pre-softmax sparse attention (Eq. 5) on sparse steps.
* ResidualSharingPolicy   DiTFastAttn's window attention with residual sharing:
                          sparse output + (full - sparse) cached at the last
                          full-attention step (no denominator reshape).
* OutputCachePolicy       reuse the last full-attention output (attention-output
                          caching across steps); ignores the sparse result.
* SparseOnlyPolicy        plain sparse attention on every step, no dense step.
"""

from __future__ import annotations

import numpy as np


def band_mask(heads: int, tokens: int, keep: int) -> np.ndarray:
    left = keep // 2
    idx = np.empty((tokens, keep), dtype=np.int64)
    for i in range(tokens):
        start = min(max(0, i - left), tokens - keep)
        idx[i] = np.arange(start, start + keep)
    return np.ascontiguousarray(np.broadcast_to(idx, (heads, tokens, keep)))


def dense_schedule(num_steps: int, warmup: int, period: int) -> set[int]:
    dense = set(range(min(warmup, num_steps)))
    step = warmup
    while step < num_steps:
        dense.add(step)
        step += period
    return dense


class _Base:
    use_dense = True

    def __init__(self, spec: dict, config: dict, workdir: str):
        exp_cfg = {"warmup": 5, "period": 5}
        exp_cfg.update(config.get("experiments", {}).get(spec["experiment"], {}))
        self.dense_steps = (
            dense_schedule(spec["num_steps"], int(exp_cfg["warmup"]), int(exp_cfg["period"])) if self.use_dense else set()
        )
        if len(self.dense_steps) > spec["dense_step_budget"]:
            raise ValueError("schedule exceeds the dense-step budget")
        self.mask = band_mask(spec["num_heads"], spec["num_tokens"], spec["keep"])
        self.cache: list[np.ndarray | None] = [None] * spec["num_layers"]

    def plan(self, step: int, layer: int):
        return ("dense" if step in self.dense_steps else "sparse", self.mask)


class SparseWindowPolicy(_Base):
    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        return out_full

    def sparse(self, step, layer, out_mask, lse_mask):
        return out_mask


class ResidualSharingPolicy(_Base):
    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        self.cache[layer] = (out_full - out_mask).astype(np.float32)
        return out_full

    def sparse(self, step, layer, out_mask, lse_mask):
        return (out_mask + self.cache[layer]).astype(np.float32)


class OutputCachePolicy(_Base):
    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        self.cache[layer] = np.array(out_full, dtype=np.float32)
        return out_full

    def sparse(self, step, layer, out_mask, lse_mask):
        return self.cache[layer]


class SparseOnlyPolicy(SparseWindowPolicy):
    use_dense = False
