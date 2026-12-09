#!/usr/bin/env python3
"""Count Chinese characters and run the chapter-2 style checks.

The count is the number of code points in the CJK Unified Ideographs
block.  The checks remove display math, inline math, inline code, URLs and
table separator rows before looking for half-width punctuation, so that
formulas and action labels do not produce false positives.

Run:
    python3 scripts/vol2/count_words.py
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PATH = os.path.join(ROOT, "docs", "chapter2", "index.md")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

CJK = re.compile(r"[\u4e00-\u9fff]")
FORBIDDEN = ["→", "我们", "🚧", "提纲", "待写", "这一章还没写"]


def strip_non_prose(text: str) -> str:
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"\$[^$\n]*\$", "", text)
    text = re.sub(r"`[^`\n]*`", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s*\|?[\s:|-]+\|?\s*$", "", text, flags=re.M)
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)
    return text


def main() -> int:
    text = open(PATH, encoding="utf-8").read()
    prose = strip_non_prose(text)
    half_width = {
        char: prose.count(char)
        for char in ",.;:?!()[]{}"
        if prose.count(char) > 0
    }
    result = {
        "path": os.path.relpath(PATH, ROOT),
        "cjk": len(CJK.findall(text)),
        "forbidden": {bad: text.count(bad) for bad in FORBIDDEN},
        "half_width_in_prose": half_width,
        "lines": text.count("\n") + 1,
    }
    with open(os.path.join(OUT, "word_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
