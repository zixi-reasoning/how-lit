#!/usr/bin/env python3
"""Count Chinese characters and run the volume-one style checks.

The count is the number of code points in the CJK Unified Ideographs
block, the same measure the book's delivery note uses.

Run:
    python3 scripts/vol1/count_words.py
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

FILES = {
    "导言": "docs/chapter1/index.md",
    "斯密": "docs/chapter1/smith/index.md",
    "李嘉图": "docs/chapter1/ricardo/index.md",
    "马克思": "docs/chapter1/marx/index.md",
    "计算争论": "docs/chapter1/calculation/index.md",
}

CJK = re.compile(r"[\u4e00-\u9fff]")
FORBIDDEN = [chr(0x2192)]


def main() -> int:
    result = {}
    for name, rel in FILES.items():
        path = os.path.join(ROOT, rel)
        text = open(path, encoding="utf-8").read()
        result[name] = {
            "path": rel,
            "cjk": len(CJK.findall(text)),
            "forbidden": {bad: text.count(bad) for bad in FORBIDDEN if bad in text},
        }
    with open(os.path.join(OUT, "word_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
