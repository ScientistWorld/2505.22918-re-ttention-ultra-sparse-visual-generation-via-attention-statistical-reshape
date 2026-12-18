#!/usr/bin/env python3
"""Build the Re-ttention submission.

The dense schedule follows the paper's protocol per experiment (warm-up steps
then a cache refresh every 5 steps). The ramp-up hyperparameter lambda is
chosen on the visible train instances from the grid of the paper's Table 3
ablation {0, 0.01, 0.02, 0.04}, by train PSNR to the full-attention sample.
Writes outputs/rettention/{policy.py, submission.json, calibration.json} and a
copy of the chosen config to method/rettention_calibration.json.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = [0.0, 0.01, 0.02, 0.04]
SCHEDULES = {
    "dit_sparse_generation": {"warmup": 5, "period": 5},
    "dit_sparse_generation_short_warmup": {"warmup": 1, "period": 5},
}


def write_submission(d: Path, config: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "method" / "rettention_policy.py", d / "policy.py")
    manifest = {"policy_file": "policy.py", "policy_class": "RettentionPolicy", "config": config}
    (d / "submission.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    calib = ROOT / "tmp" / "calib_rettention"
    if calib.exists():
        shutil.rmtree(calib)
    for lam in GRID:
        write_submission(calib / f"lam_{lam:g}", {"experiments": {e: dict(s, ramp=lam) for e, s in SCHEDULES.items()}})
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "eval" / "train" / "evaluate.py"),
            "--outputs-root",
            str(calib),
            "--scores-out",
            str(calib / "scores_train.json"),
            "--diagnostics-out",
            str(calib / "diagnostics_train.json"),
        ],
        check=True,
    )
    scores = json.loads((calib / "scores_train.json").read_text())["experiments"]
    chosen, table = {}, {}
    for exp, sched in SCHEDULES.items():
        res = scores[exp]["results"]
        table[exp] = {f"{lam:g}": res[f"lam_{lam:g}"]["psnr_db"] for lam in GRID}
        best = max(GRID, key=lambda lam: (res[f"lam_{lam:g}"]["psnr_db"], -lam))
        chosen[exp] = dict(sched, ramp=best)
    out = ROOT / "outputs" / "rettention"
    if out.exists():
        shutil.rmtree(out)
    write_submission(out, {"experiments": chosen})
    record = {"lambda_grid": GRID, "train_psnr_db_by_lambda": table, "chosen": chosen}
    (out / "calibration.json").write_text(json.dumps(record, indent=2) + "\n")
    (ROOT / "method" / "rettention_calibration.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
