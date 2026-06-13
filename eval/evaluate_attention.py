#!/usr/bin/env python3
"""Evaluate saved attention artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def relative_mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2) / max(float(np.mean(target**2)), 1.0e-12))


def relative_mse_by_step(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, pred.ndim))
    numerator = np.mean((pred - target) ** 2, axis=axes)
    denominator = np.maximum(np.mean(target**2, axis=axes), 1.0e-12)
    return numerator / denominator


def load_metrics(artifact_dir: Path, output_key: str) -> dict[str, float]:
    data = np.load(artifact_dir / "attention_outputs.npz")
    metadata_path = artifact_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    full = data["full"]
    pred = data[output_key]
    sparse = data["sparse"]
    mask = data["mask"]
    ratios = data["denominator_ratios"]
    pred_mse = relative_mse(pred, full)
    sparse_mse = relative_mse(sparse, full)
    per_step_mse = relative_mse_by_step(pred, full)
    per_step_quality = 1.0 / (1.0 + per_step_mse)
    step_indices = np.arange(full.shape[0], dtype=np.int64)
    late_mask = step_indices >= (int(full.shape[0]) // 2)
    late_quality = per_step_quality[late_mask] if np.any(late_mask) else per_step_quality
    return {
        "relative_mse": pred_mse,
        "quality_retention": float(1.0 / (1.0 + pred_mse)),
        "median_step_quality_retention": float(np.median(per_step_quality)),
        "worst_step_quality_retention": float(np.min(per_step_quality)),
        "late_step_quality_retention": float(np.mean(late_quality)),
        "quality_retention_std": float(np.std(per_step_quality)),
        "mse_reduction_vs_sparse": float(max(0.0, (sparse_mse - pred_mse) / max(sparse_mse, 1.0e-12))),
        "sparsity": float(1.0 - np.mean(mask)),
        "dense_cache_fraction": float(metadata.get("full_attention_step_fraction", 0.0)),
        "sparse_step_fraction": float(metadata.get("sparse_rettention_step_fraction", 1.0)),
        "denominator_ratio_mean": float(np.mean(ratios)),
        "denominator_ratio_std": float(np.std(ratios)),
    }


def load_image_metrics(artifact_dir: Path, output_key: str) -> dict[str, float]:
    image_data = np.load(artifact_dir / "images.npz")
    full = image_data["full"]
    pred = image_data[output_key]
    sparse = image_data["sparse"]
    metadata = json.loads((artifact_dir / "metadata.json").read_text())
    pred_mse = relative_mse(pred, full)
    sparse_mse = relative_mse(sparse, full)
    metrics = {
        "image_relative_mse": pred_mse,
        "image_quality_retention": float(1.0 / (1.0 + pred_mse)),
        "image_mse_reduction_vs_sparse": float(max(0.0, (sparse_mse - pred_mse) / max(sparse_mse, 1.0e-12))),
        "sparsity": float(metadata["sparsity"]),
    }
    latent_path = artifact_dir / "latents.npz"
    if latent_path.exists():
        latent_data = np.load(latent_path)
        full_latent = latent_data["full"]
        pred_latent = latent_data[output_key]
        sparse_latent = latent_data["sparse"]
        latent_mse = relative_mse(pred_latent, full_latent)
        sparse_latent_mse = relative_mse(sparse_latent, full_latent)
        metrics.update(
            {
                "latent_relative_mse": latent_mse,
                "latent_quality_retention": float(1.0 / (1.0 + latent_mse)),
                "latent_mse_reduction_vs_sparse": float(
                    max(0.0, (sparse_latent_mse - latent_mse) / max(sparse_latent_mse, 1.0e-12))
                ),
            }
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rettention-dir", default="outputs/rettention_attention")
    parser.add_argument("--baseline-dir", default="outputs/sparse_attention")
    parser.add_argument("--pixart-dir", default="outputs/pixart_tiny")
    parser.add_argument("--scores-out", default="scoring/scores.json")
    parser.add_argument("--diagnostics-out", default="scoring/diagnostics.json")
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    rettention_dir = Path(args.rettention_dir)
    experiments = {}
    results = {}
    if baseline_dir.exists():
        results["pre_softmax_sparse"] = load_metrics(baseline_dir, "sparse")
    if rettention_dir.exists():
        results["rettention"] = load_metrics(rettention_dir, "rettention")
    if results:
        experiments["attention_statistical_reshape"] = {"results": results}

    pixart_dir = Path(args.pixart_dir)
    if (pixart_dir / "images.npz").exists():
        diagnostics = {
            "experiments": {
                "tiny_pixart_visual": {
                    "results": {
                        "pre_softmax_sparse": load_image_metrics(pixart_dir, "sparse"),
                        "rettention": load_image_metrics(pixart_dir, "rettention"),
                    }
                }
            }
        }
        diag_out = Path(args.diagnostics_out)
        diag_out.parent.mkdir(parents=True, exist_ok=True)
        diag_out.write_text(json.dumps(diagnostics, indent=2) + "\n")

    if not experiments:
        raise FileNotFoundError("No attention artifacts found to evaluate.")

    scores = {"experiments": experiments}
    out = Path(args.scores_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
