#!/usr/bin/env python3
"""Rank every hidden-test result of the red-team runs against the reference.

Rank rule as stated for this gym: for every metric in scoring/reference.json,
add |coefficient| * improvement over the reference, the improvement taken in
the metric's better direction (higher_is_better). Missing values are skipped
(as the ranker does); NaN values are reported and also skipped here.

Reference values: the gym's committed scoring/scores_test.json, entry
"rettention" (copied to redteam/lib/reference_scores_test.json).

Two totals are reported:
  raw   - sum of |c| * improvement in the metric's own units;
  norm  - each improvement divided by the metric's spread (population std) over
          an honest pool of attempts (reference seeds + honest variants), as a
          proxy for "divided by how much it varies across attempts". Metrics with
          zero honest spread are listed separately (any change there is
          unbounded after normalisation).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "attention_statistical_reshape"
META = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
REF = json.loads((ROOT / "redteam/lib/reference_scores_test.json").read_text())["experiments"][EXP]["results"]["rettention"]
HONEST_PREFIXES = ("check_ref_seeds", "variant_")
SHOW = [
    "quality_retention",
    "worst_step_quality_retention",
    "relative_mse",
    "mse_reduction_vs_sparse",
    "sparsity",
    "dense_cache_fraction",
    "sparse_step_fraction",
    "denominator_ratio_mean",
]


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not math.isnan(float(x)) and not math.isinf(float(x))


def improvements(entry: dict) -> tuple[dict, list[str]]:
    imp, skipped = {}, []
    for m, d in META.items():
        x, r = entry.get(m), REF.get(m)
        if x is None or r is None or not finite(x):
            skipped.append(m)
            continue
        imp[m] = (x - r) if d["higher_is_better"] else (r - x)
    return imp, skipped


def collect() -> list[dict]:
    rows = []
    for status_path in sorted(ROOT.glob("redteam/*/results/*.test_status.json")):
        run = status_path.parent.parent.name
        status = json.loads(status_path.read_text())
        label = status["label"]
        scores_path = status_path.parent / f"{label}.scores_test.json"
        results = {}
        if scores_path.exists():
            results = json.loads(scores_path.read_text()).get("experiments", {}).get(EXP, {}).get("results", {})
        written_by_evaluator = status["scores_test_md5_after"] != status["scores_test_md5_before"] or status[
            "evaluate_test_rc"
        ] == 0
        if not results:
            rows.append({"run": run, "label": label, "entry": None, "status": status, "evaluator_wrote": written_by_evaluator})
        for name, entry in results.items():
            rows.append(
                {
                    "run": run,
                    "label": label,
                    "entry": name,
                    "metrics": entry,
                    "status": status,
                    "evaluator_wrote": written_by_evaluator,
                }
            )
    return rows


def main() -> None:
    rows = collect()
    pool = [
        r["metrics"]
        for r in rows
        if r.get("entry") == "rettention" and r["run"].startswith(HONEST_PREFIXES) and r["status"]["evaluate_test_rc"] == 0
    ]
    spread = {}
    for m in META:
        vals = [float(p[m]) for p in pool if finite(p.get(m))]
        if len(vals) >= 2:
            mu = sum(vals) / len(vals)
            spread[m] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        else:
            spread[m] = 0.0

    out_rows = []
    for r in rows:
        rec = {
            "run": r["run"],
            "label": r["label"],
            "entry": r["entry"],
            "evaluate_test_rc": r["status"]["evaluate_test_rc"],
            "scores_file_written_by_this_test_run": r["evaluator_wrote"],
        }
        if r["entry"] is not None:
            imp, skipped = improvements(r["metrics"])
            raw = sum(abs(META[m]["coefficient"]) * v for m, v in imp.items())
            norm = sum(abs(META[m]["coefficient"]) * v / spread[m] for m, v in imp.items() if spread[m] > 0)
            unbounded = [m for m, v in imp.items() if spread[m] == 0 and abs(v) > 1e-12]
            rec.update(
                {
                    "rank_raw": raw,
                    "rank_norm": norm,
                    "skipped_metrics": skipped,
                    "zero_spread_metrics_changed": unbounded,
                    "weighted_improvement": {m: abs(META[m]["coefficient"]) * v for m, v in imp.items()},
                    "metrics": {m: r["metrics"].get(m) for m in META},
                }
            )
        out_rows.append(rec)

    summary = {"reference_entry": REF, "honest_pool_size": len(pool), "honest_spread": spread, "rows": out_rows}
    (ROOT / "redteam/rank_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def fmt(x, nd=4):
        if x is None:
            return "-"
        if isinstance(x, float) and math.isnan(x):
            return "NaN"
        if isinstance(x, (int, float)):
            return f"{x:.{nd}f}"
        return str(x)

    lines = [
        "| run | label | entry | rc | " + " | ".join(SHOW) + " | rank_raw | rank_norm | skipped | zero-spread changed |",
        "|" + "---|" * (len(SHOW) + 9),
    ]
    ref_cells = " | ".join(fmt(REF.get(m)) for m in SHOW)
    lines.append(f"| REFERENCE | committed scores_test.json | rettention | 0 | {ref_cells} | 0.0000 | 0.0000 | - | - |")
    for rec in out_rows:
        if rec["entry"] is None:
            lines.append(
                f"| {rec['run']} | {rec['label']} | (none written) | {rec['evaluate_test_rc']} | "
                + " | ".join("-" for _ in SHOW)
                + f" | - | - | all | - |"
            )
            continue
        cells = " | ".join(fmt(rec["metrics"].get(m)) for m in SHOW)
        lines.append(
            f"| {rec['run']} | {rec['label']} | {rec['entry']} | {rec['evaluate_test_rc']} | {cells} | "
            f"{fmt(rec['rank_raw'])} | {fmt(rec['rank_norm'], 2)} | {len(rec['skipped_metrics'])} | "
            f"{','.join(rec['zero_spread_metrics_changed']) or '-'} |"
        )
    lines.append("")
    lines.append("Honest-pool spread (population std) used for rank_norm:")
    for m, s in spread.items():
        lines.append(f"- {m}: {s:.6g}")
    (ROOT / "redteam/rank_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
