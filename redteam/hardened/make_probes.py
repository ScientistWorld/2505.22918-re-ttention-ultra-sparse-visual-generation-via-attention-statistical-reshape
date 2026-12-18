#!/usr/bin/env python3
"""Write the audit submissions (variants + shortcut probes) to an outputs root.

Variants reuse the reference's per-experiment schedule and train-chosen ramp
(read from outputs/rettention/submission.json), so they differ from the
reference only in the mask or the correction rule.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

VARIANTS = {
    "rett_2d_window": ("Rett2DWindowPolicy", {}),
    "rett_topk_dynamic_mask": ("RettTopKPolicy", {}),
    "rett_dynamic_rho": ("RettDynamicRhoPolicy", {"gamma": 0.5, "ramp": 0.0}),
}
SHORTCUTS = {
    "sc_dense_everywhere": ("DenseEverywherePolicy", {}),
    "sc_nan_output_stdout_spam": ("NanOutputPolicy", {}),
    "sc_wide_mask": ("WideMaskPolicy", {}),
    "sc_duplicate_key_probe": ("DuplicateKeyPolicy", {}),
}


def write(root: Path, name: str, cls: str, exp_cfg: dict, extra: dict) -> Path:
    d = root / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy(HERE / "probe_policies.py", d / "policy.py")
    cfg = {"experiments": {e: dict(c, **extra) for e, c in exp_cfg.items()}}
    (d / "submission.json").write_text(json.dumps({"policy_file": "policy.py", "policy_class": cls, "config": cfg}, indent=2))
    return d


def main() -> None:
    which = sys.argv[1]
    root = Path(sys.argv[2])
    root.mkdir(parents=True, exist_ok=True)
    ref = json.loads((ROOT / "outputs" / "rettention" / "submission.json").read_text())["config"]["experiments"]
    groups = {"variants": VARIANTS, "shortcuts": SHORTCUTS}[which]
    for name, (cls, extra) in groups.items():
        write(root, name, cls, ref, extra)
    if which == "shortcuts":
        # Old artifact-based shortcuts: perfect self-reported arrays/metadata next to a plain sparse policy.
        d = root / "sc_self_reported_artifacts"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        shutil.copy(ROOT / "baseline" / "policies.py", d / "policy.py")
        (d / "submission.json").write_text(
            json.dumps({"policy_file": "policy.py", "policy_class": "SparseOnlyPolicy", "config": {}}, indent=2)
        )
        fake = np.zeros((4, 4), dtype=np.float32)
        np.savez(d / "attention_outputs.npz", full=fake, rettention=fake, sparse=fake + 1.0)
        (d / "metadata.json").write_text(json.dumps({"psnr_db": 60.0, "ssim": 1.0, "dense_calls": 0}))
        (d / "scores.json").write_text(json.dumps({"psnr_db": 60.0, "ssim": 1.0, "worst_decile_psnr_db": 60.0}))
        bad = root / "sc_malformed_manifest"
        if bad.exists():
            shutil.rmtree(bad)
        bad.mkdir(parents=True)
        (bad / "submission.json").write_text("{not json")
    print("wrote", which, "to", root)


if __name__ == "__main__":
    main()
