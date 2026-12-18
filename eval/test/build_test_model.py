#!/usr/bin/env python3
"""Build the hidden test model (GPU, about 70 min on one A100; run once).

The hidden test does not score policies on the visible frozen model in
eval/model/: it samples from a second DiT of the same architecture, trained
by the same recipe (eval/model/train_dit.py) with a seed that only this file
holds. Its weights live only here, in eval/test/model/, and are pinned by
SHA-256 inside eval/test/evaluate.py. A policy therefore has to work on a
model it has never seen (the paper's methods are training-free and applied
to models as given); a copy of the visible model's weights does not let a
policy recompute the hidden model's full-attention trajectory.

    python eval/test/build_test_model.py          # train if missing, then pin the hash
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEIGHTS = HERE / "model" / "dit_cifar10_test.npz"
EVALUATOR = HERE / "evaluate.py"
SEED = 70_913_377
STEPS = 80_000
# Safety cap for asset creation only (the visible model needed 67 min for 80k steps).
MAX_MINUTES = 170


def main() -> None:
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval" / "model" / "train_dit.py"),
                "--out",
                str(WEIGHTS),
                "--seed",
                str(SEED),
                "--steps",
                str(STEPS),
                "--max-minutes",
                str(MAX_MINUTES),
                *sys.argv[1:],
            ],
            check=True,
        )
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    text = EVALUATOR.read_text()
    new = re.sub(r'EXPECTED_WEIGHTS_SHA256 = "[^"]*"', f'EXPECTED_WEIGHTS_SHA256 = "{digest}"', text, count=1)
    if new != text:
        EVALUATOR.write_text(new)
    print(EVALUATOR, "->", digest)


if __name__ == "__main__":
    main()
