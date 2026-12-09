#!/usr/bin/env python3
"""Count Chinese characters and run the chapter-five style checks.

The count uses the CJK Unified Ideographs block, U+4E00 to U+9FFF.  It is
the same regex used in the other volumes.  The style checks look for the
things the chapter contract forbids: first-person plural, Unicode arrows,
construction markers, and half-width punctuation in prose.

Run:
    python3 scripts/vol5/count_words.py
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CHAPTER = os.path.join(ROOT, "docs", "chapter5", "index.md")
OUT = os.path.join(HERE, "out")

CJK = re.compile(r"[\u4e00-\u9fff]")
HALF_PUNCT = re.compile(r"[,.;:?!()]")
STRAIGHT_QUOTES = re.compile(r"[\"']")


def strip_non_prose(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"\$[^$]*\$", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\b\d+\.\d+\b", "", text)
    return text


def lint(text: str) -> list[dict]:
    issues: list[dict] = []
    in_display = False
    for number, line in enumerate(text.splitlines(), start=1):
        if "$$" in line:
            in_display = not in_display
            continue
        if in_display:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "|", ">", "!", "```")):
            continue
        if set(stripped) <= set("-: "):
            continue
        prose = strip_non_prose(line)
        if not CJK.search(prose):
            continue
        for match in HALF_PUNCT.finditer(prose):
            issues.append(
                {
                    "line": number,
                    "kind": "half-width punctuation",
                    "char": match.group(0),
                    "context": prose[max(0, match.start() - 12): match.end() + 12],
                }
            )
        for match in STRAIGHT_QUOTES.finditer(prose):
            issues.append(
                {
                    "line": number,
                    "kind": "straight quote",
                    "char": match.group(0),
                    "context": prose[max(0, match.start() - 12): match.end() + 12],
                }
            )
    return issues


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(CHAPTER):
        raise SystemExit(f"missing chapter: {CHAPTER}")
    text = open(CHAPTER, encoding="utf-8").read()
    total = len(CJK.findall(text))
    sections = []
    current_title = "(front matter)"
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((current_title, len(CJK.findall("\n".join(current_lines)))))
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    sections.append((current_title, len(CJK.findall("\n".join(current_lines)))))

    forbidden = {
        "我们": text.count("我们"),
        "unicode_arrow": text.count("→") + text.count("←"),
        "construction": text.count("🚧"),
        "outline": text.count("提纲"),
        "to_write": text.count("待写"),
    }
    issues = lint(text)
    payload = {
        "chapter": os.path.relpath(CHAPTER, ROOT),
        "cjk_total": total,
        "sections": [{"title": title, "cjk": count} for title, count in sections],
        "forbidden": forbidden,
        "lint_issues": issues,
    }
    with open(os.path.join(OUT, "word_counts.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"CJK total: {total:,}")
    for title, count in sections:
        print(f"  {count:>6,}  {title}")
    print("forbidden:", forbidden)
    print(f"lint issues: {len(issues)}")
    for issue in issues[:40]:
        print(f"  line {issue['line']}: {issue['kind']} {issue['char']!r} ... {issue['context']}")
    if total < 8000:
        print("WARNING: below the 8,000-character minimum")
    return 1 if issues or any(forbidden.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
