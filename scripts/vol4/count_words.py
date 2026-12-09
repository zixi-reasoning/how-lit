#!/usr/bin/env python3
"""Count Chinese characters and run the chapter-four style checks.

The count is the number of code points in the CJK Unified Ideographs block,
the same measure used in the volume-one delivery note.  The style check
ignores math, inline code, fenced code, table syntax and URLs; it then looks
for half-width punctuation in the remaining prose.

Run:
    python3 scripts/vol4/count_words.py
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

PATH = os.path.join(ROOT, "docs", "chapter4", "index.md")
CJK = re.compile(r"[\u4e00-\u9fff]")
ARROW = "\u2192"

# Characters that are punctuation in running Chinese prose.  A few ASCII
# characters are allowed as units or inside English compounds; they are
# removed before the scan.
BAD = re.compile(r"""[,.!?;:()\[\]{}<>"'*/\\|~@#$^&_=]""")


def strip_markup(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"\$[^$\n]*\$", "", text)
    text = re.sub(r"`[^`\n]*`", "", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)

    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^\|[\s:|-]+\|$", stripped):
            continue
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            kept.extend(c for c in cells if c)
            continue
        if stripped.startswith("#"):
            kept.append(re.sub(r"^#+\s*", "", stripped))
            continue
        if stripped.startswith(">"):
            kept.append(re.sub(r"^>\s*", "", stripped))
            continue
        kept.append(line)
    return "\n".join(kept)


def main() -> int:
    text = open(PATH, encoding="utf-8").read()
    plain = strip_markup(text)

    # Numbers, units and English compounds are not Chinese punctuation.
    prose = re.sub(r"(?<=\d)\.(?=\d)", "", plain)
    prose = re.sub(r"(?<=\d),(?=\d)", "", prose)
    prose = prose.replace("%", "")
    prose = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", prose)
    prose = re.sub(r"(?<=[A-Za-z])'(?=[A-Za-z])", "", prose)
    prose = re.sub(r"(?<=[\s（(])-(?=\d)", "", prose)
    prose = prose.replace("+", "")

    hits = []
    for lineno, line in enumerate(prose.splitlines(), 1):
        for match in BAD.finditer(line):
            hits.append({
                "line": lineno,
                "char": match.group(0),
                "context": line[max(0, match.start() - 18):match.start() + 18],
            })

    result = {
        "path": os.path.relpath(PATH, ROOT),
        "cjk": len(CJK.findall(text)),
        "we": text.count("我们"),
        "arrow": text.count(ARROW),
        "construction": {
            "🚧": text.count("🚧"),
            "提纲": text.count("提纲"),
            "待写": text.count("待写"),
        },
        "half_width_hits": hits,
        "half_width_count": len(hits),
    }
    with open(os.path.join(OUT, "word_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items()
                      if k != "half_width_hits"}, ensure_ascii=False, indent=2))
    if hits:
        print("\nfirst half-width hits:")
        for h in hits[:60]:
            print(h["line"], repr(h["char"]), h["context"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
