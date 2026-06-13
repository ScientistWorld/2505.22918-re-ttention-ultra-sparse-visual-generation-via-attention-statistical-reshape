"""Synthetic DiT-like attention trajectories for Re-ttention experiments.

The paper evaluates image/video diffusion transformers, but the central
algorithmic claim is about sparse attention statistics across neighboring
denoising steps. This generator creates correlated Q/K/V trajectories with a
static locality mask so the attention-level computation can be tested without
downloading multi-GB diffusion checkpoints for every smoke test.
"""

from __future__ import annotations

import numpy as np


def sliding_window_mask(num_heads: int, seq_len: int, keep_fraction: float) -> np.ndarray:
    """Return a static clamped local-attention mask with the requested density."""
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0, 1].")
    keep = max(1, int(round(seq_len * keep_fraction)))
    half_left = keep // 2
    half_right = keep - half_left
    mask = np.zeros((num_heads, seq_len, seq_len), dtype=bool)
    for row in range(seq_len):
        start = max(0, row - half_left)
        end = min(seq_len, row + half_right)
        if end - start < keep:
            if start == 0:
                end = min(seq_len, keep)
            else:
                start = max(0, seq_len - keep)
        mask[:, row, start:end] = True
    return mask


def make_attention_trajectory(
    *,
    steps: int = 24,
    heads: int = 4,
    seq_len: int = 128,
    head_dim: int = 32,
    keep_fraction: float = 1.0 / 32.0,
    seed: int = 0,
) -> dict[str, np.ndarray | float | int]:
    """Create correlated Q/K/V tensors and the static sparse mask.

    The latent content changes smoothly over `steps`, matching the denoising
    redundancy assumption used by the paper. A spatially smooth base signal
    makes nearby tokens more likely to matter, so a local sparse mask is
    non-trivial but not random-noise impossible.
    """
    rng = np.random.default_rng(seed)
    token_pos = np.linspace(0.0, 2.0 * np.pi, seq_len, endpoint=False)
    freqs = np.arange(1, head_dim + 1, dtype=np.float32)[None, :]
    smooth = np.sin(token_pos[:, None] * (freqs / 5.0))
    smooth += 0.5 * np.cos(token_pos[:, None] * (freqs / 9.0))
    smooth = smooth.astype(np.float32)

    qkv = []
    head_bias = rng.normal(0.0, 0.25, size=(heads, 1, head_dim)).astype(np.float32)
    base = smooth[None, :, :] + head_bias
    drift = rng.normal(0.0, 0.04, size=(heads, seq_len, head_dim)).astype(np.float32)
    value_phase = rng.normal(0.0, 0.35, size=(heads, seq_len, head_dim)).astype(np.float32)

    for step in range(steps):
        phase = step / max(1, steps - 1)
        denoise_scale = 0.22 * (1.0 - phase) + 0.035
        shared_noise = rng.normal(0.0, denoise_scale, size=(heads, seq_len, head_dim)).astype(np.float32)
        local_state = base + phase * drift + shared_noise
        q = local_state + rng.normal(0.0, denoise_scale * 0.45, local_state.shape).astype(np.float32)
        k = local_state + rng.normal(0.0, denoise_scale * 0.45, local_state.shape).astype(np.float32)
        v = np.tanh(local_state + value_phase)
        qkv.append(np.stack([q, k, v], axis=0))

    return {
        "qkv": np.stack(qkv, axis=0).astype(np.float32),
        "mask": sliding_window_mask(heads, seq_len, keep_fraction),
        "keep_fraction": float(keep_fraction),
        "seed": int(seed),
    }
