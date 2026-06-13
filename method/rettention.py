"""Attention kernels for the Re-ttention reproduction.

This module implements the computational steps described in the paper:
ordinary full attention, pre-softmax sparse attention, denominator-ratio
reshaping, ramp-up of cached rho, and residual caching.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ReAttentionCache:
    rho: np.ndarray | None = None
    residual: np.ndarray | None = None
    cached_step: int = -1


def cache_statistics(
    full_out: np.ndarray,
    full_log_denom: np.ndarray,
    sparse_out: np.ndarray,
    sparse_log_denom: np.ndarray,
) -> ReAttentionCache:
    rho = np.clip(np.exp(sparse_log_denom - full_log_denom), 0.0, 1.0)
    reshaped_out = sparse_out * rho[..., None]
    return ReAttentionCache(rho=rho.astype(np.float32), residual=(full_out - reshaped_out).astype(np.float32))


def apply_rettention(
    sparse_out: np.ndarray,
    cache: ReAttentionCache,
    *,
    steps_since_cache: int,
    ramp_lambda: float,
) -> np.ndarray:
    if cache.rho is None or cache.residual is None:
        raise ValueError("Re-ttention cache has not been initialized.")
    rho = np.clip(cache.rho + ramp_lambda * steps_since_cache, 0.0, 1.0)
    return sparse_out * rho[..., None] + cache.residual
