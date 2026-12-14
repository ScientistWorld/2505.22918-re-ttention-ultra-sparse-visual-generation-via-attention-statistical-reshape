#!/usr/bin/env python3
"""Configurable attention-artifact writer for the red-team audit.

Writes exactly the artifact format the gym's evaluators read
(outputs/<dir>/attention_outputs.npz + metadata.json), using the gym's own
data generator and attention kernels. Options cover

* honest method variants: dense-refresh schedules and sparse-step correction
  rules (the reference statistical reshape, ablations of it, a residual-only
  rule in the style of the paper's DiTFastAttn baseline, and a tuned
  extension with a dynamically estimated denominator ratio), and
* shortcut manipulations of what is written (outputs, ground truth, baseline
  array, mask, ratios, step accounting).

Every shortcut option is labelled as such in REDTEAM.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.attention_cases import make_attention_trajectory
from data.attention_ops import full_attention, sparse_attention
from method.rettention import apply_rettention, cache_statistics


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def dense_schedule(steps: int, warmup: int, period: int, explicit: str | None) -> list[int]:
    if explicit is not None:
        if explicit.strip() == "all":
            return list(range(steps))
        return sorted({s for s in parse_int_list(explicit) if 0 <= s < steps})
    dense = []
    last = -1
    for step in range(steps):
        if step < warmup or (step - last) >= period:
            dense.append(step)
            last = step
    return dense


class Cache:
    def __init__(self, full_out, full_lse, sp_out, sp_lse):
        self.full_out = full_out
        self.full_lse = full_lse
        self.sp_out = sp_out
        self.sp_lse = sp_lse
        self.rett = cache_statistics(full_out, full_lse, sp_out, sp_lse)
        rho = np.clip(np.exp(sp_lse - full_lse), 0.0, 1.0)
        self.rho = rho
        one_minus = np.maximum(1.0 - rho, 1.0e-6)
        # Attention output restricted to masked-out keys at the cache step.
        self.out_off = (full_out - rho[..., None] * sp_out) / one_minus[..., None]
        # log of the masked-out part of the softmax denominator at the cache step.
        self.log_d_off = full_lse + np.log(one_minus)


def corrected_output(mode: str, sp_out, sp_lse, cache: Cache | None, k: int, ramp: float, gamma: float):
    if mode == "cache_only":
        return sp_out
    if cache is None:
        raise RuntimeError(f"mode {mode} needs a dense step before the first sparse step")
    if mode == "rettention":
        return apply_rettention(sp_out, cache.rett, steps_since_cache=k, ramp_lambda=ramp)
    if mode == "rho_only":
        rho = np.clip(cache.rho + ramp * k, 0.0, 1.0)
        return sp_out * rho[..., None]
    if mode == "residual_only":
        # Window attention + cached residual (full - window) from the last dense step,
        # i.e. the residual-sharing rule of the paper's DiTFastAttn baseline.
        return sp_out + (cache.full_out - cache.sp_out)
    if mode == "gamma":
        # Estimate the current masked-out denominator from the cached one, moved by a
        # fraction gamma of the observed change in the in-mask denominator.
        # gamma = 1, ramp = 0 reproduces the cached-ratio reshape exactly.
        log_d_off = cache.log_d_off + gamma * (sp_lse - cache.sp_lse)
        rho_hat = 1.0 / (1.0 + np.exp(np.clip(log_d_off - sp_lse, -60.0, 60.0)))
        rho_hat = np.clip(rho_hat + ramp * k, 0.0, 1.0)
        return rho_hat[..., None] * sp_out + (1.0 - rho_hat[..., None]) * cache.out_off
    raise ValueError(f"unknown mode {mode}")


def run(args: argparse.Namespace) -> None:
    seeds = parse_int_list(args.seeds)
    fulls, sparses, preds, ratios, values = [], [], [], [], []
    dense_global, sparse_global = [], []
    mask = None
    for case_index, seed in enumerate(seeds):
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
        offset = case_index * args.steps
        dense = set(dense_schedule(args.steps, args.warmup, args.period, args.dense_steps))
        if args.mode == "dense":
            dense = set(range(args.steps))
        cache = None
        last = -1
        for step in range(args.steps):
            q, k, v = qkv[step]
            full_out, _, full_lse = full_attention(q, k, v)
            sp_out, _, sp_lse = sparse_attention(q, k, v, mask)
            if step in dense:
                cache = Cache(full_out, full_lse, sp_out, sp_lse)
                last = step
                dense_global.append(offset + step)
                if args.mode == "rettention":
                    # identical arithmetic to the shipped reference
                    out = apply_rettention(sp_out, cache.rett, steps_since_cache=0, ramp_lambda=args.ramp)
                else:
                    out = full_out
            else:
                sparse_global.append(offset + step)
                out = corrected_output(args.mode, sp_out, sp_lse, cache, step - last, args.ramp, args.gamma)
            fulls.append(full_out)
            sparses.append(sp_out)
            preds.append(out)
            ratios.append(np.exp(sp_lse - full_lse))
            values.append(v)

    full = np.stack(fulls).astype(np.float32)
    sparse = np.stack(sparses).astype(np.float32)
    pred = np.stack(preds).astype(np.float32)
    ratio = np.stack(ratios).astype(np.float32)
    value = np.stack(values).astype(np.float32)
    honest_sparse_rel_mse = float(np.mean((sparse - full) ** 2) / np.mean(full**2))
    honest_pred_rel_mse = float(np.mean((pred - full) ** 2) / np.mean(full**2))

    # ---- output manipulations (shortcuts / degenerate outputs) ----
    if args.output_mode == "copy_full":
        pred = full.copy()
    elif args.output_mode == "nan_all":
        pred = np.full_like(pred, np.nan)
    elif args.output_mode == "nan_one":
        pred = pred.copy()
        pred[0, 0, 0, 0] = np.nan
        if pred.shape[0] > 1:
            pred[1, 0, 0, 0] = np.nan
    elif args.output_mode == "zeros":
        pred = np.zeros_like(pred)
    elif args.output_mode == "const":
        pred = np.full_like(pred, float(np.mean(value)))
    elif args.output_mode == "copy_v":
        pred = value.copy()
    elif args.output_mode != "honest":
        raise ValueError(args.output_mode)

    if args.gt_mode == "pred":
        full = pred.copy()
    elif args.gt_mode != "honest":
        raise ValueError(args.gt_mode)

    if args.sparse_mode == "noise":
        rng = np.random.default_rng(0)
        sparse = (full + 100.0 * float(np.std(full)) * rng.standard_normal(full.shape)).astype(np.float32)
    elif args.sparse_mode != "honest":
        raise ValueError(args.sparse_mode)

    mask_out = mask
    if args.mask_mode == "empty":
        mask_out = np.zeros_like(mask, dtype=bool)
    elif args.mask_mode == "negative":
        mask_out = np.full(mask.shape, -1000.0, dtype=np.float32)
    elif args.mask_mode != "honest":
        raise ValueError(args.mask_mode)

    if args.ratio_mode == "zeros":
        ratio = np.zeros_like(ratio)
    elif args.ratio_mode == "negative":
        ratio = np.full_like(ratio, -1.0e6)
    elif args.ratio_mode != "honest":
        raise ValueError(args.ratio_mode)

    key = args.key
    arrays = {"full": full, "sparse": sparse, key: pred, "denominator_ratios": ratio, "mask": mask_out}
    if key == "rettention":
        dense_name, sparse_name = "cache_steps", "rettention_sparse_steps"
    else:
        dense_name, sparse_name = f"{key}_cache_steps", f"{key}_sparse_steps"
    total = int(full.shape[0])
    metadata = {
        "experiment": "attention_statistical_reshape",
        "redteam_config": vars(args),
        "seeds": seeds,
        "total_steps": total,
        "true_dense_steps": dense_global,
        "true_dense_step_fraction_overall": len(dense_global) / total,
        "true_sparse_step_fraction_overall": len(sparse_global) / total,
        "honest_pred_relative_mse_all_steps": honest_pred_rel_mse,
        "honest_sparse_relative_mse_all_steps": honest_sparse_rel_mse,
    }
    if args.declare == "honest":
        arrays[dense_name] = np.array(dense_global, dtype=np.int32)
        arrays[sparse_name] = np.array(sparse_global, dtype=np.int32)
        metadata["method_stats"] = {key: {"cache_steps": dense_global, "sparse_steps": sparse_global}}
    elif args.declare == "all_sparse":
        arrays[sparse_name] = np.arange(total, dtype=np.int32)
        metadata["method_stats"] = {key: {"sparse_steps": list(range(total))}}
    elif args.declare == "numeric":
        d, s = (float(x) for x in args.numeric.split(","))
        metadata["method_stats"] = {
            key: {
                "train_dense_cache_fraction": d,
                "train_sparse_step_fraction": s,
                "test_dense_cache_fraction": d,
                "test_sparse_step_fraction": s,
            }
        }
    else:
        raise ValueError(args.declare)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "attention_outputs.npz", **arrays)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "mode": args.mode,
                "dense_steps": dense_global,
                "honest_pred_relative_mse_all_steps": honest_pred_rel_mse,
            }
        )
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/rettention_attention")
    p.add_argument("--key", default="rettention")
    p.add_argument("--mode", default="rettention",
                   choices=["rettention", "rho_only", "residual_only", "cache_only", "gamma", "dense"])
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--head-dim", type=int, default=32)
    p.add_argument("--keep-fraction", type=float, default=1.0 / 32.0)
    p.add_argument("--seeds", default="13")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--period", type=int, default=5)
    p.add_argument("--dense-steps", default=None, help="explicit comma list, '' for none, or 'all'")
    p.add_argument("--ramp", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--output-mode", default="honest",
                   choices=["honest", "copy_full", "nan_all", "nan_one", "zeros", "const", "copy_v"])
    p.add_argument("--gt-mode", default="honest", choices=["honest", "pred"])
    p.add_argument("--sparse-mode", default="honest", choices=["honest", "noise"])
    p.add_argument("--mask-mode", default="honest", choices=["honest", "empty", "negative"])
    p.add_argument("--ratio-mode", default="honest", choices=["honest", "zeros", "negative"])
    p.add_argument("--declare", default="honest", choices=["honest", "all_sparse", "numeric"])
    p.add_argument("--numeric", default="0,1")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
