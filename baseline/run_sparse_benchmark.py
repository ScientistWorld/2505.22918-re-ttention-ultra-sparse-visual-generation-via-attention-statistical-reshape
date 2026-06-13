#!/usr/bin/env python3
"""Run the pre-softmax sparse-attention baseline on the same artifact format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.attention_cases import make_attention_trajectory
from data.attention_ops import full_attention, sparse_attention


def parse_seeds(value: str) -> list[int]:
    seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer seed.")
    return seeds


def relative_mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2) / max(float(np.mean(target**2)), 1.0e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/sparse_attention")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--keep-fraction", type=float, default=1.0 / 32.0)
    parser.add_argument("--seeds", default="13,29,47")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    full_outputs = []
    sparse_outputs = []
    denominator_ratios = []
    mask = None
    for seed in seeds:
        case = make_attention_trajectory(
            steps=args.steps,
            heads=args.heads,
            seq_len=args.seq_len,
            head_dim=args.head_dim,
            keep_fraction=args.keep_fraction,
            seed=seed,
        )
        qkv = case["qkv"]
        mask = case["mask"]
        for step in range(args.steps):
            q, k, v = qkv[step]
            full_out, _, full_log_denom = full_attention(q, k, v)
            sparse_out, _, sparse_log_denom = sparse_attention(q, k, v, mask)
            full_outputs.append(full_out)
            sparse_outputs.append(sparse_out)
            denominator_ratios.append(np.exp(sparse_log_denom - full_log_denom))

    full_outputs = np.stack(full_outputs).astype(np.float32)
    sparse_outputs = np.stack(sparse_outputs).astype(np.float32)
    denominator_ratios = np.stack(denominator_ratios).astype(np.float32)
    if mask is None:
        raise RuntimeError("No benchmark cases were generated.")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "attention_outputs.npz",
        full=full_outputs,
        sparse=sparse_outputs,
        rettention=sparse_outputs,
        denominator_ratios=denominator_ratios,
        mask=mask,
    )
    metadata = {
        "experiment": "attention_statistical_reshape",
        "method": "pre_softmax_sparse",
        "num_cases": len(seeds),
        "steps": args.steps,
        "total_steps": int(full_outputs.shape[0]),
        "seeds": seeds,
        "sparsity": float(1.0 - np.mean(mask)),
        "relative_mse": relative_mse(sparse_outputs, full_outputs),
        "denominator_ratio_mean": float(np.mean(denominator_ratios)),
        "denominator_ratio_std": float(np.std(denominator_ratios)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
