#!/usr/bin/env python3
"""Pin the SHA-256 of a frozen-model weights file inside one evaluator.

    python eval/model/stamp_weights_hash.py [WEIGHTS EVALUATOR]

Default: the visible model eval/model/dit_cifar10.npz into
eval/train/evaluate.py. (The hidden test model is pinned into
eval/test/evaluate.py by eval/test/build_test_model.py.) Replaces the
placeholder or a previous pin, so a different weights file makes every
evaluation fail instead of silently changing the benchmark.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def stamp(weights: Path, evaluator: Path) -> str:
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    text = evaluator.read_text()
    new = re.sub(r'EXPECTED_WEIGHTS_SHA256 = "[^"]*"', f'EXPECTED_WEIGHTS_SHA256 = "{digest}"', text, count=1)
    if new != text:
        evaluator.write_text(new)
    return digest


def main() -> None:
    if len(sys.argv) == 3:
        weights, evaluator = Path(sys.argv[1]), Path(sys.argv[2])
    else:
        weights, evaluator = ROOT / "eval" / "model" / "dit_cifar10.npz", ROOT / "eval" / "train" / "evaluate.py"
    print(evaluator, "->", stamp(weights, evaluator))


if __name__ == "__main__":
    main()
