#!/usr/bin/env python3
"""Count the Chinese characters in chapter three.

The count uses the CJK Unified Ideographs block (U+4E00 to U+9FFF),
the same rule used for the other volumes.  Headings are counted; code,
tables and punctuation are not.

Run:
    python3 scripts/vol3/count_words.py
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CHAPTER = os.path.join(ROOT, "docs", "chapter3", "index.md")
OUT = os.path.join(HERE, "out")
CJK = re.compile(r"[\u4e00-\u9fff]")


def main() -> int:
    text = open(CHAPTER, encoding="utf-8").read()
    total = len(CJK.findall(text))

    sections = []
    current = "（开头）"
    count = 0
    for line in text.splitlines():
        if line.startswith("## "):
            if count:
                sections.append({"section": current, "cjk": count})
            current = line[3:].strip()
            count = 0
        count += len(CJK.findall(line))
    sections.append({"section": current, "cjk": count})

    os.makedirs(OUT, exist_ok=True)
    payload = {"file": "docs/chapter3/index.md", "cjk_total": total, "sections": sections}
    with open(os.path.join(OUT, "word_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print(f"file: docs/chapter3/index.md")
    print(f"CJK characters: {total}")
    for s in sections:
        print(f"  {s['cjk']:5d}  {s['section']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
