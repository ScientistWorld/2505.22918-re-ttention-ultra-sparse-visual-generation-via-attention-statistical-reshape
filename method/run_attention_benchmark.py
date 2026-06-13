#!/usr/bin/env python3
"""Run a scaled Re-ttention benchmark and save artifacts for eval/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.attention_cases import make_attention_trajectory
from data.attention_ops import full_attention, sparse_attention
from method.rettention import ReAttentionCache, apply_rettention, cache_statistics


def relative_mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2) / max(float(np.mean(target**2)), 1.0e-12))


def run(args: argparse.Namespace) -> None:
    case = make_attention_trajectory(
        steps=args.steps,
        heads=args.heads,
        seq_len=args.seq_len,
        head_dim=args.head_dim,
        keep_fraction=args.keep_fraction,
        seed=args.seed,
    )
    qkv = case["qkv"]
    mask = case["mask"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_outputs = []
    sparse_outputs = []
    rettention_outputs = []
    rho_means = []
    effective_rho_means = []
    denominator_ratios = []
    cache_steps = []
    rettention_sparse_steps = []
    cache = ReAttentionCache()
    last_cache_step = -1

    for step in range(args.steps):
        q, k, v = qkv[step]
        full_out, _, full_log_denom = full_attention(q, k, v)
        sparse_out, _, sparse_log_denom = sparse_attention(q, k, v, mask)
        should_refresh = step < args.warmup_steps or (step - last_cache_step) >= args.cache_period
        if should_refresh:
            cache = cache_statistics(full_out, full_log_denom, sparse_out, sparse_log_denom)
            cache.cached_step = step
            last_cache_step = step
            cache_steps.append(step)
        else:
            rettention_sparse_steps.append(step)
        steps_since_cache = step - last_cache_step
        re_out = apply_rettention(
            sparse_out,
            cache,
            steps_since_cache=steps_since_cache,
            ramp_lambda=args.ramp_lambda,
        )
        full_outputs.append(full_out)
        sparse_outputs.append(sparse_out)
        rettention_outputs.append(re_out)
        current_ratio = np.exp(sparse_log_denom - full_log_denom)
        denominator_ratios.append(current_ratio)
        rho_means.append(float(np.mean(cache.rho)))
        effective_rho = np.clip(cache.rho + args.ramp_lambda * steps_since_cache, 0.0, 1.0)
        effective_rho_means.append(float(np.mean(effective_rho)))

    full_outputs = np.stack(full_outputs).astype(np.float32)
    sparse_outputs = np.stack(sparse_outputs).astype(np.float32)
    rettention_outputs = np.stack(rettention_outputs).astype(np.float32)
    denominator_ratios = np.stack(denominator_ratios).astype(np.float32)

    metadata = {
        "experiment": "attention_statistical_reshape",
        "steps": args.steps,
        "heads": args.heads,
        "seq_len": args.seq_len,
        "head_dim": args.head_dim,
        "keep_fraction": args.keep_fraction,
        "sparsity": float(1.0 - np.mean(mask)),
        "warmup_steps": args.warmup_steps,
        "cache_period": args.cache_period,
        "ramp_lambda": args.ramp_lambda,
        "seed": args.seed,
        "cache_steps": cache_steps,
        "rettention_sparse_steps": rettention_sparse_steps,
        "full_attention_step_fraction": float(len(cache_steps) / args.steps),
        "sparse_rettention_step_fraction": float(len(rettention_sparse_steps) / args.steps),
        "sparse_relative_mse": relative_mse(sparse_outputs, full_outputs),
        "rettention_relative_mse": relative_mse(rettention_outputs, full_outputs),
        "rho_mean": float(np.mean(rho_means)),
        "effective_rho_mean": float(np.mean(effective_rho_means)),
        "denominator_ratio_mean": float(np.mean(denominator_ratios)),
        "denominator_ratio_std": float(np.std(denominator_ratios)),
    }
    np.savez_compressed(
        out_dir / "attention_outputs.npz",
        full=full_outputs,
        sparse=sparse_outputs,
        rettention=rettention_outputs,
        denominator_ratios=denominator_ratios,
        cache_steps=np.array(cache_steps, dtype=np.int32),
        rettention_sparse_steps=np.array(rettention_sparse_steps, dtype=np.int32),
        mask=mask,
    )
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/rettention_attention")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--keep-fraction", type=float, default=1.0 / 32.0)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--cache-period", type=int, default=5)
    parser.add_argument("--ramp-lambda", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
