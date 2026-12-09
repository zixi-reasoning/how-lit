#!/usr/bin/env python3
"""Download the public data used by chapter three.

Two files are downloaded:

1. The Bank of England's "A Millennium of Macroeconomic Data for the UK".
   The workbook supplies annual UK GDP, unemployment, government
   consumption, the Bank Rate, the Treasury bill rate, the CPI and the
   quarterly broad money stock (M4).
2. FRED series GDPCA, real GDP for the United States in billions of
   chained 2017 dollars, used only for the cross-country comparison in
   the first figure.

Raw files stay in scripts/vol3/raw/ and are never committed.

Run:
    python3 scripts/vol3/fetch_data.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
ACCESS_DATE = "2026-12-09"

SOURCES = {
    "boe-millennium.xlsx": {
        "url": (
            "https://www.bankofengland.co.uk/-/media/boe/files/"
            "statistics/research-datasets/"
            "a-millennium-of-macroeconomic-data-for-the-uk.xlsx"
        ),
        "publisher": "Bank of England",
        "title": "A Millennium of Macroeconomic Data for the UK",
        "note": "Version 3.1, September 2024",
    },
    "fred-gdpca.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPCA",
        "publisher": "U.S. Bureau of Economic Analysis via FRED",
        "title": "Real Gross Domestic Product, chained 2017 dollars",
        "note": "Annual, 1929 onward",
    },
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, meta: dict) -> None:
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[skip] {name}  {os.path.getsize(path):,} bytes")
        return
    print(f"[get ] {name}")
    req = urllib.request.Request(
        meta["url"],
        headers={"User-Agent": "how-lit-book/1.0"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp, open(path, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    print(f"[ok  ] {name}  {os.path.getsize(path):,} bytes")


def main() -> int:
    for name, meta in SOURCES.items():
        fetch(name, meta)
    print("\nRaw data manifest")
    print(f"access date: {ACCESS_DATE}")
    for name, meta in SOURCES.items():
        path = os.path.join(RAW, name)
        print(f"- {name}")
        print(f"  title: {meta['title']}")
        print(f"  publisher: {meta['publisher']}")
        print(f"  note: {meta['note']}")
        print(f"  url: {meta['url']}")
        print(f"  sha256: {sha256(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
