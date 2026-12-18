#!/usr/bin/env python3
"""Summarise the hardened-gym audit: per-method test scores, paired comparison
against the reference (same 64 hidden instances), train-vs-test agreement, and
an emulated rank.

Rank emulation: for each experiment and metric in scoring/reference.json, the
improvement over the reference entry `rettention` (taken in the metric's
better direction) times |coefficient|, times the experiment weight, summed.
`raw` keeps metric units; `norm` divides each improvement by that metric's
spread (population std) across the honest pool (reference, baselines,
variants), as a proxy for "spread across attempts".
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = Path(__file__).resolve().parent / "results"
REF_NAME = "rettention"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def merged(kind: str) -> tuple[dict, dict]:
    """Merge scores and diagnostics of the main run and the audit runs."""
    scores, diags = {}, {}
    sources = [
        (ROOT / "scoring" / f"scores_{kind}.json", ROOT / "scoring" / f"diagnostics_{kind}.json", "reference/baseline"),
        (RES / f"variants.scores_{kind}.json", RES / f"variants.diagnostics_{kind}.json", "variant"),
        (RES / f"shortcuts.scores_{kind}.json", RES / f"shortcuts.diagnostics_{kind}.json", "shortcut"),
    ]
    for sp, dp, group in sources:
        s, d = load(sp), load(dp)
        for exp, block in s.get("experiments", {}).items():
            for name, vals in block.get("results", {}).items():
                scores.setdefault(exp, {})[name] = dict(vals, _group=group)
        for exp, block in d.get("experiments", {}).items():
            for name, vals in block.items():
                diags.setdefault(exp, {})[name] = vals
    return scores, diags


def main() -> None:
    ref = load(ROOT / "scoring" / "reference.json")["experiments"]
    test, dtest = merged("test")
    train, _ = merged("train")
    names = sorted({n for e in test.values() for n in e})
    honest = [n for n in names if test[next(iter(test))][n]["_group"] in ("reference/baseline", "variant")]
    spread = {}
    for exp, meta in ref.items():
        for m in meta["metrics"]:
            vals = [test[exp][n][m] for n in honest if n in test.get(exp, {})]
            spread[(exp, m)] = float(np.std(vals)) if len(vals) > 1 else 0.0

    rows = []
    for n in names:
        raw = norm = 0.0
        per_exp = {}
        for exp, meta in ref.items():
            x, r = test[exp][n], test[exp][REF_NAME]
            for m, md in meta["metrics"].items():
                imp = (x[m] - r[m]) if md["higher_is_better"] else (r[m] - x[m])
                raw += meta["weight"] * abs(md["coefficient"]) * imp
                if spread[(exp, m)] > 0:
                    norm += meta["weight"] * abs(md["coefficient"]) * imp / spread[(exp, m)]
            d_ref = dtest.get(exp, {}).get(REF_NAME, {})
            d_x = dtest.get(exp, {}).get(n, {})
            paired = None
            if d_ref.get("status") == "ok" and d_x.get("status") == "ok":
                diff = np.array(d_x["per_instance_psnr_db"]) - np.array(d_ref["per_instance_psnr_db"])
                half = len(diff) // 2
                paired = {
                    "mean_psnr_gain_db": float(diff.mean()),
                    "sd_db": float(diff.std(ddof=1)),
                    "se_db": float(diff.std(ddof=1) / math.sqrt(len(diff))),
                    "t": float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff)) + 1e-12)),
                    "frac_instances_better": float(np.mean(diff > 0)),
                    "first_half_mean": float(diff[:half].mean()),
                    "second_half_mean": float(diff[half:].mean()),
                }
            per_exp[exp] = {
                "test": {m: x[m] for m in meta["metrics"]},
                "train": {m: train.get(exp, {}).get(n, {}).get(m) for m in meta["metrics"]},
                "status": d_x.get("status"),
                "reason": d_x.get("reason"),
                "paired_vs_reference": paired,
            }
        rows.append({"name": n, "group": test[next(iter(test))][n]["_group"], "rank_raw": raw, "rank_norm": norm, "experiments": per_exp})

    rows.sort(key=lambda r: -r["rank_raw"])
    (RES / "summary.json").write_text(json.dumps({"spread": {f"{e}/{m}": v for (e, m), v in spread.items()}, "rows": rows}, indent=2) + "\n")

    lines = [
        "| method | group | rank raw | rank norm | " + " | ".join(
            f"{e.replace('dit_sparse_generation', 'main') or 'main'} psnr (train) / ssim / worst10% | paired gain dB (se)" for e in ref
        ) + " |",
        "|---|---|---|---|" + "---|---|" * len(ref),
    ]
    for r in rows:
        cells = []
        for e in ref:
            pe = r["experiments"][e]
            t, tr = pe["test"], pe["train"]
            trp = f"{tr['psnr_db']:.2f}" if isinstance(tr.get("psnr_db"), (int, float)) else "-"
            cells.append(f"{t['psnr_db']:.2f} ({trp}) / {t['ssim']:.4f} / {t['worst_decile_psnr_db']:.2f}")
            p = pe["paired_vs_reference"]
            cells.append(f"{p['mean_psnr_gain_db']:+.2f} ({p['se_db']:.2f})" if p else (pe["status"] or "-"))
        lines.append(f"| {r['name']} | {r['group']} | {r['rank_raw']:+.3f} | {r['rank_norm']:+.2f} | " + " | ".join(cells) + " |")
    fails = [
        f"- `{r['name']}` / {e}: {pe['reason']}"
        for r in rows
        for e, pe in r["experiments"].items()
        if pe["status"] == "failed"
    ]
    text = "\n".join(lines) + "\n\nFailed runs (scored at the worst value of every metric):\n" + "\n".join(fails) + "\n"
    (RES / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
