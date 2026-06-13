#!/usr/bin/env python3
"""Evaluate saved attention artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def relative_mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2) / max(float(np.mean(target**2)), 1.0e-12))


def load_metrics(artifact_dir: Path, output_key: str) -> dict[str, float]:
    data = np.load(artifact_dir / "attention_outputs.npz")
    full = data["full"]
    pred = data[output_key]
    sparse = data["sparse"]
    mask = data["mask"]
    ratios = data["denominator_ratios"]
    pred_mse = relative_mse(pred, full)
    sparse_mse = relative_mse(sparse, full)
    return {
        "relative_mse": pred_mse,
        "quality_retention": float(1.0 / (1.0 + pred_mse)),
        "mse_reduction_vs_sparse": float(max(0.0, (sparse_mse - pred_mse) / max(sparse_mse, 1.0e-12))),
        "sparsity": float(1.0 - np.mean(mask)),
        "denominator_ratio_mean": float(np.mean(ratios)),
        "denominator_ratio_std": float(np.std(ratios)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rettention-dir", default="outputs/rettention_attention")
    parser.add_argument("--baseline-dir", default="outputs/sparse_attention")
    parser.add_argument("--scores-out", default="scoring/scores.json")
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    rettention_dir = Path(args.rettention_dir)
    results = {}
    if baseline_dir.exists():
        results["pre_softmax_sparse"] = load_metrics(baseline_dir, "sparse")
    if rettention_dir.exists():
        results["rettention"] = load_metrics(rettention_dir, "rettention")
    if not results:
        raise FileNotFoundError("No attention artifacts found to evaluate.")

    scores = {"experiments": {"attention_statistical_reshape": {"results": results}}}
    out = Path(args.scores_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
