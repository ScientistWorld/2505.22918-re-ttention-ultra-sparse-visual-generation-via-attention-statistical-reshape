"""PyTorch Re-ttention patch for Diffusers attention calls."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def _local_mask(seq_len: int, keep_fraction: float, device: torch.device) -> torch.Tensor:
    keep = max(1, int(round(seq_len * keep_fraction)))
    half_left = keep // 2
    half_right = keep - half_left
    mask = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    for row in range(seq_len):
        start = max(0, row - half_left)
        end = min(seq_len, row + half_right)
        if end - start < keep:
            if start == 0:
                end = min(seq_len, keep)
            else:
                start = max(0, seq_len - keep)
        mask[row, start:end] = True
    return mask


def _manual_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = query.shape[-1] ** -0.5
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    log_denom = torch.logsumexp(scores, dim=-1)
    return torch.matmul(probs, value), log_denom


@dataclass
class _SlotCache:
    rho: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    cached_step: int = -1


@dataclass
class ReAttentionSDPA(AbstractContextManager):
    """Patch `scaled_dot_product_attention` for self-attention in a DiT pipeline.

    The patch leaves cross-attention and masked/causal attention untouched. For
    self-attention calls it applies the same static local sparse mask used by
    the scaled benchmark, periodically refreshes full-attention statistics, and
    reuses cached denominator ratios plus residuals between refreshes.
    """

    mode: str
    keep_fraction: float = 1.0 / 32.0
    cache_period: int = 5
    warmup_steps: int = 1
    ramp_lambda: float = 0.01
    self_attention_slots: int = 2
    original: object | None = None
    call_index: int = 0
    applied_calls: int = 0
    cache: dict[int, _SlotCache] = field(default_factory=dict)

    def __enter__(self) -> "ReAttentionSDPA":
        self.original = F.scaled_dot_product_attention

        def patched(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
            enable_gqa=False,
        ):
            if (
                self.mode == "full"
                or attn_mask is not None
                or is_causal
                or dropout_p != 0.0
                or scale is not None
                or enable_gqa
                or query.shape[-2] != key.shape[-2]
            ):
                kwargs = {
                    "attn_mask": attn_mask,
                    "dropout_p": dropout_p,
                    "is_causal": is_causal,
                    "scale": scale,
                }
                if enable_gqa:
                    kwargs["enable_gqa"] = enable_gqa
                try:
                    return self.original(query, key, value, **kwargs)
                except TypeError:
                    kwargs.pop("enable_gqa", None)
                    return self.original(query, key, value, **kwargs)

            seq_len = query.shape[-2]
            slot = self.call_index % self.self_attention_slots
            step = self.call_index // self.self_attention_slots
            self.call_index += 1
            self.applied_calls += 1
            mask = _local_mask(seq_len, self.keep_fraction, query.device)
            while mask.ndim < query.ndim:
                mask = mask.unsqueeze(0)

            sparse_out, sparse_log = _manual_attention(query, key, value, mask=mask)
            if self.mode == "sparse":
                return sparse_out

            slot_cache = self.cache.setdefault(slot, _SlotCache())
            refresh = step < self.warmup_steps or (step - slot_cache.cached_step) >= self.cache_period
            if refresh or slot_cache.rho is None or slot_cache.residual is None:
                full_out, full_log = _manual_attention(query, key, value)
                rho = torch.exp(sparse_log - full_log).clamp(0.0, 1.0)
                slot_cache.rho = rho.detach()
                slot_cache.residual = (full_out - sparse_out * rho.unsqueeze(-1)).detach()
                slot_cache.cached_step = step

            rho = (slot_cache.rho + self.ramp_lambda * max(0, step - slot_cache.cached_step)).clamp(0.0, 1.0)
            return sparse_out * rho.unsqueeze(-1) + slot_cache.residual

        F.scaled_dot_product_attention = patched
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.original is not None:
            F.scaled_dot_product_attention = self.original
        return False
