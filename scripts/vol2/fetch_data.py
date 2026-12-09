#!/usr/bin/env python3
"""Download the two public workbooks used in chapter 2.

The raw files are large and are not committed.  They land in raw/ and are
re-used on later runs when the local copy is non-empty.

Run:
    python3 scripts/vol2/fetch_data.py
"""
from __future__ import annotations

import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
os.makedirs(RAW, exist_ok=True)

FILES = {
    "boe-millennium.xlsx": (
        "https://www.bankofengland.co.uk/-/media/boe/files/statistics/"
        "research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx"
    ),
    "farm2002.xls": (
        "https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/"
        "farm2002.xls"
    ),
}


def fetch(name: str, url: str) -> None:
    path = os.path.join(RAW, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[skip] {path} ({os.path.getsize(path):,} bytes)")
        return
    print(f"[get ] {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        data = response.read()
    with open(path, "wb") as handle:
        handle.write(data)
    print(f"[ok  ] {path} ({len(data):,} bytes)")


def main() -> int:
    for name, url in FILES.items():
        fetch(name, url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
