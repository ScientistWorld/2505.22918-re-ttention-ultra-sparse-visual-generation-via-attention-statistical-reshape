#!/usr/bin/env python3
"""Copy the reference run's hidden-test scores into scoring/reference.json `results`.

The gym's comparison values are the measured test-slice scores of the reference
method (type `proposed`) and the baselines (type `baseline`); the paper's own
reported numbers stay under the top-level `_paper_reported` key.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ref_path = ROOT / "scoring" / "reference.json"
    ref = json.loads(ref_path.read_text())
    scores = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
    for exp, meta in ref["experiments"].items():
        results = {}
        for name, vals in scores[exp]["results"].items():
            entry = {"type": "proposed" if name == "rettention" else "baseline"}
            entry.update({m: round(float(vals[m]), 6) for m in meta["metrics"]})
            results[name] = entry
        meta["results"] = results
    ref_path.write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps({e: m["results"] for e, m in ref["experiments"].items()}, indent=2))


if __name__ == "__main__":
    main()
