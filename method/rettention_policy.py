"""Re-ttention (Chen et al., 2505.22918) as an attention policy for the gym harness.

Implements the paper's computational steps, following the official
PixArt processor (method/official_rettention/module/pixart_processor.py):

* static sliding-window mask over the raster-ordered token sequence
  (Longformer-style local window; here exactly `keep` = T/32 keys per query,
  clamped at the sequence ends);
* full attention on the warm-up steps and on the cache-refresh steps
  (paper: first 5 of 20 steps for PixArt, refresh period 5 -> steps 0-5, 10, 15);
* at every full-attention call, cache the denominator ratio
  rho = sum_{j in S} exp(a_ij) / sum_j exp(a_ij)                       (Eq. 8)
  and the residual R = FullAttention - rho * SparseAttention            (Eq. 10);
* on sparse steps, reshape the sparse softmax by the cached ratio and add the
  cached residual: out = rho * SparseAttention + R                      (Eq. 9);
* ramp-up: after each sparse step rho <- rho + lambda (rho kept <= 1, the
  paper's stated range 0 < rho <= 1).

Everything is cached per layer and per (batch element, head, query row).
"""

from __future__ import annotations

import numpy as np


def band_mask(heads: int, tokens: int, keep: int) -> np.ndarray:
    """Clamped 1-D sliding window over the flattened token sequence."""
    left = keep // 2
    idx = np.empty((tokens, keep), dtype=np.int64)
    for i in range(tokens):
        start = min(max(0, i - left), tokens - keep)
        idx[i] = np.arange(start, start + keep)
    return np.ascontiguousarray(np.broadcast_to(idx, (heads, tokens, keep)))


def dense_schedule(num_steps: int, warmup: int, period: int) -> set[int]:
    """Warm-up steps plus a cache refresh every `period` steps after warm-up."""
    dense = set(range(min(warmup, num_steps)))
    step = warmup
    while step < num_steps:
        dense.add(step)
        step += period
    return dense


DEFAULTS = {"warmup": 5, "period": 5, "ramp": 0.04}


class RettentionPolicy:
    def __init__(self, spec: dict, config: dict, workdir: str):
        exp_cfg = dict(DEFAULTS)
        exp_cfg.update(config.get("experiments", {}).get(spec["experiment"], {}))
        self.ramp = float(exp_cfg["ramp"])
        self.dense_steps = dense_schedule(spec["num_steps"], int(exp_cfg["warmup"]), int(exp_cfg["period"]))
        if len(self.dense_steps) > spec["dense_step_budget"]:
            raise ValueError(
                f"schedule uses {len(self.dense_steps)} dense steps; budget is {spec['dense_step_budget']}"
            )
        self.mask = band_mask(spec["num_heads"], spec["num_tokens"], spec["keep"])
        layers = spec["num_layers"]
        self.rho: list[np.ndarray | None] = [None] * layers
        self.residual: list[np.ndarray | None] = [None] * layers
        self.sparse_since_cache = [0] * layers

    def plan(self, step: int, layer: int):
        return ("dense" if step in self.dense_steps else "sparse", self.mask)

    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        rho = np.minimum(np.exp(lse_mask - lse_full), 1.0)
        self.rho[layer] = rho.astype(np.float32)
        self.residual[layer] = (out_full - rho[..., None] * out_mask).astype(np.float32)
        self.sparse_since_cache[layer] = 0
        return out_full

    def sparse(self, step, layer, out_mask, lse_mask):
        if self.rho[layer] is None:
            raise RuntimeError("sparse step before any cached full-attention statistics")
        rho = np.minimum(self.rho[layer] + self.ramp * self.sparse_since_cache[layer], 1.0)
        self.sparse_since_cache[layer] += 1
        return (rho[..., None] * out_mask + self.residual[layer]).astype(np.float32)
