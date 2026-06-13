"""Shared attention operations for data generation, baselines, and methods."""

from __future__ import annotations

import numpy as np

NEG_INF = -1.0e9


def logsumexp(scores: np.ndarray) -> np.ndarray:
    """Stable row-wise log(sum(exp(scores)))."""
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    return (np.log(np.sum(exp_scores, axis=-1, keepdims=True)) + np.max(scores, axis=-1, keepdims=True))[..., 0]


def softmax(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    return exp_scores / denom, logsumexp(scores)


def full_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(q.shape[-1])
    probs, denom = softmax(scores)
    return np.matmul(probs, v), probs, denom


def sparse_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(q.shape[-1])
    masked_scores = np.where(mask, scores, NEG_INF)
    sparse_probs, sparse_denom = softmax(masked_scores)
    sparse_probs = np.where(mask, sparse_probs, 0.0)
    return np.matmul(sparse_probs, v), sparse_probs, sparse_denom
