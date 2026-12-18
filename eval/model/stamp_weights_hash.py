#!/usr/bin/env python3
"""Pin the SHA-256 of eval/model/dit_cifar10.npz inside both evaluators.

Run once after the frozen model is created. Replaces the placeholder (or a
previous pin) so that a different weights file makes every evaluation fail
instead of silently changing the benchmark.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "eval" / "model" / "dit_cifar10.npz"


def main() -> None:
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    for rel in ("eval/train/evaluate.py", "eval/test/evaluate.py"):
        path = ROOT / rel
        text = path.read_text()
        new = re.sub(r'EXPECTED_WEIGHTS_SHA256 = "[^"]*"', f'EXPECTED_WEIGHTS_SHA256 = "{digest}"', text, count=1)
        if new != text:
            path.write_text(new)
        print(rel, "->", digest)


if __name__ == "__main__":
    main()
