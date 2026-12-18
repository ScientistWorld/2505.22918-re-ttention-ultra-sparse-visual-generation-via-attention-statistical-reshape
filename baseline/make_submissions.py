#!/usr/bin/env python3
"""Write the baseline submissions to outputs/<name>/ (same dense schedule as the reference)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEDULES = {
    "dit_sparse_generation": {"warmup": 5, "period": 5},
    "dit_sparse_generation_short_warmup": {"warmup": 1, "period": 5},
}
BASELINES = {
    "sparse_window": "SparseWindowPolicy",
    "ditfastattn_residual": "ResidualSharingPolicy",
    "output_cache": "OutputCachePolicy",
    "sparse_no_dense": "SparseOnlyPolicy",
}


def main() -> None:
    for name, cls in BASELINES.items():
        d = ROOT / "outputs" / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        shutil.copy(ROOT / "baseline" / "policies.py", d / "policy.py")
        manifest = {"policy_file": "policy.py", "policy_class": cls, "config": {"experiments": SCHEDULES}}
        (d / "submission.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("wrote", d)


if __name__ == "__main__":
    main()
