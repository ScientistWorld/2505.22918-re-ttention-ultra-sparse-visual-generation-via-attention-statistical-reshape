#!/usr/bin/env python3
"""Held-out test-slice evaluator for saved attention artifacts.

This file deliberately duplicates the train-slice evaluator instead of
importing it, keeping the held-out path independent.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np


SLICE_NAME = "test"
EXPERIMENT = "attention_statistical_reshape"
EXCLUDED_ARRAYS = {
    "full",
    "mask",
    "denominator_ratios",
    "cache_steps",
    "rettention_sparse_steps",
}
LEGACY_RESULT_ALIASES = {
    ("sparse_attention", "sparse"): "pre_softmax_sparse",
    ("rettention_attention", "rettention"): "rettention",
}


def relative_mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2) / max(float(np.mean(target**2)), 1.0e-12))


def relative_mse_by_step(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, pred.ndim))
    numerator = np.mean((pred - target) ** 2, axis=axes)
    denominator = np.maximum(np.mean(target**2, axis=axes), 1.0e-12)
    return numerator / denominator


def sanitize_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("._-") or "method"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def slice_indices(num_steps: int) -> np.ndarray:
    if num_steps < 2:
        raise ValueError("Train/test slicing requires at least two denoising steps.")
    return np.arange(1, num_steps, 2, dtype=np.int64)


def as_int_steps(value: object) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, np.ndarray):
        return {int(x) for x in value.tolist()}
    if isinstance(value, list):
        return {int(x) for x in value}
    return set()


def candidate_dirs(args: argparse.Namespace) -> list[Path]:
    roots: list[Path] = [Path(args.baseline_dir), Path(args.rettention_dir)]
    outputs_root = Path("outputs")
    if outputs_root.exists():
        roots.extend(path for path in outputs_root.iterdir() if path.is_dir())

    seen: set[Path] = set()
    dirs: list[Path] = []
    for path in roots:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (path / "attention_outputs.npz").exists():
            dirs.append(path)
    return dirs


def output_keys(data: np.lib.npyio.NpzFile, *, baseline_artifact: bool) -> list[str]:
    if "full" not in data:
        return []
    full_shape = data["full"].shape
    if baseline_artifact:
        if "sparse" in data and data["sparse"].shape == full_shape:
            return ["sparse"]
        return []

    keys = []
    for key in data.files:
        if key in EXCLUDED_ARRAYS:
            continue
        if key == "sparse":
            continue
        if data[key].shape == full_shape:
            keys.append(key)
    return sorted(keys)


def result_name(artifact_dir: Path, key: str, keys_in_dir: Iterable[str]) -> str:
    alias = LEGACY_RESULT_ALIASES.get((artifact_dir.name, key))
    if alias:
        return alias
    keys = list(keys_in_dir)
    if len(keys) == 1:
        return sanitize_name(artifact_dir.name)
    return f"{sanitize_name(artifact_dir.name)}__{sanitize_name(key)}"


def method_step_fractions(
    data: np.lib.npyio.NpzFile,
    metadata: dict,
    output_key: str,
    indices: np.ndarray,
) -> tuple[float, float]:
    if output_key == "sparse":
        return 0.0, 1.0

    dense_steps = as_int_steps(data[f"{output_key}_cache_steps"]) if f"{output_key}_cache_steps" in data else set()
    sparse_steps = as_int_steps(data[f"{output_key}_sparse_steps"]) if f"{output_key}_sparse_steps" in data else set()

    method_stats = metadata.get("method_stats", {}).get(output_key, {})
    dense_steps |= as_int_steps(method_stats.get("cache_steps"))
    dense_steps |= as_int_steps(method_stats.get("dense_steps"))
    sparse_steps |= as_int_steps(method_stats.get("sparse_steps"))

    if output_key == "rettention":
        dense_steps |= as_int_steps(data["cache_steps"]) if "cache_steps" in data else set()
        sparse_steps |= as_int_steps(data["rettention_sparse_steps"]) if "rettention_sparse_steps" in data else set()
        dense_steps |= as_int_steps(metadata.get("cache_steps"))
        sparse_steps |= as_int_steps(metadata.get("rettention_sparse_steps"))

    if not dense_steps and not sparse_steps:
        dense_fraction = method_stats.get(f"{SLICE_NAME}_dense_cache_fraction")
        sparse_fraction = method_stats.get(f"{SLICE_NAME}_sparse_step_fraction")
        if dense_fraction is not None and sparse_fraction is not None:
            return float(dense_fraction), float(sparse_fraction)
        return 1.0, 0.0

    selected = {int(i) for i in indices.tolist()}
    dense_count = len(selected & dense_steps)
    sparse_count = len(selected & sparse_steps)
    accounted = dense_count + sparse_count
    if accounted < len(selected):
        dense_count += len(selected) - accounted
    total = max(len(selected), 1)
    return float(dense_count / total), float(sparse_count / total)


def load_metrics(artifact_dir: Path, output_key: str, indices: np.ndarray) -> dict[str, float]:
    data = np.load(artifact_dir / "attention_outputs.npz")
    metadata = load_json(artifact_dir / "metadata.json")

    full = data["full"][indices]
    pred = data[output_key][indices]
    sparse = data["sparse"][indices] if "sparse" in data else pred
    pred_mse = relative_mse(pred, full)
    sparse_mse = relative_mse(sparse, full)
    per_step_mse = relative_mse_by_step(pred, full)
    per_step_quality = 1.0 / (1.0 + per_step_mse)
    late_mask = indices >= (int(data["full"].shape[0]) // 2)
    late_quality = per_step_quality[late_mask] if np.any(late_mask) else per_step_quality

    if "mask" in data:
        sparsity = float(1.0 - np.mean(data["mask"]))
    else:
        sparsity = float(metadata.get("sparsity", 0.0))

    ratios = data["denominator_ratios"][indices] if "denominator_ratios" in data else np.array([1.0], dtype=np.float32)
    dense_fraction, sparse_fraction = method_step_fractions(data, metadata, output_key, indices)

    return {
        "relative_mse": pred_mse,
        "quality_retention": float(1.0 / (1.0 + pred_mse)),
        "median_step_quality_retention": float(np.median(per_step_quality)),
        "worst_step_quality_retention": float(np.min(per_step_quality)),
        "late_step_quality_retention": float(np.mean(late_quality)),
        "quality_retention_std": float(np.std(per_step_quality)),
        "mse_reduction_vs_sparse": float(max(0.0, (sparse_mse - pred_mse) / max(sparse_mse, 1.0e-12))),
        "sparsity": sparsity,
        "dense_cache_fraction": dense_fraction,
        "sparse_step_fraction": sparse_fraction,
        "denominator_ratio_mean": float(np.mean(ratios)),
        "denominator_ratio_std": float(np.std(ratios)),
    }


def train_method_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    scores = json.loads(path.read_text())
    return set(scores.get("experiments", {}).get(EXPERIMENT, {}).get("results", {}).keys())


def evaluate(args: argparse.Namespace) -> dict:
    expected_methods = train_method_names(Path(args.train_scores))
    results: dict[str, dict[str, float]] = {}
    baseline_dir = Path(args.baseline_dir).resolve()
    for artifact_dir in candidate_dirs(args):
        data = np.load(artifact_dir / "attention_outputs.npz")
        keys = output_keys(data, baseline_artifact=artifact_dir.resolve() == baseline_dir)
        if not keys:
            continue
        indices = slice_indices(data["full"].shape[0])
        for key in keys:
            name = result_name(artifact_dir, key, keys)
            if name in results:
                name = f"{sanitize_name(artifact_dir.name)}__{sanitize_name(key)}"
            if expected_methods and name not in expected_methods:
                continue
            results[name] = load_metrics(artifact_dir, key, indices)

    missing = expected_methods - set(results)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise FileNotFoundError(f"Could not find held-out artifacts for train-scored methods: {missing_list}")
    if not results:
        raise FileNotFoundError("No attention artifacts found to evaluate.")

    return {"experiments": {EXPERIMENT: {"results": results}}}


def write_diagnostics(scores: dict, path: Path) -> None:
    diagnostics = {"slice": SLICE_NAME, "experiments": scores["experiments"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(diagnostics, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rettention-dir", default="outputs/rettention_attention")
    parser.add_argument("--baseline-dir", default="outputs/sparse_attention")
    parser.add_argument("--pixart-dir", default="outputs/pixart_tiny")
    parser.add_argument("--scores-out", default="scoring/scores_test.json")
    parser.add_argument("--diagnostics-out", default="scoring/diagnostics_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores = evaluate(args)
    out = Path(args.scores_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    write_diagnostics(scores, Path(args.diagnostics_out))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
