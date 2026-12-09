#!/usr/bin/env python3
"""Download the raw historical data used by volume one.

Raw files are kept outside the book tree in scripts/vol1/raw/ and are
never committed.  Every URL below is a stable public dataset landing
file, not a generated or synthetic series.

Run:
    python3 scripts/vol1/fetch_data.py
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
    "england-nni-2015.xlsx": {
        "url": (
            "https://faculty.econ.ucdavis.edu/faculty/gclark/"
            "English%20Data/England%20NNI%20-%20Clark%20-%202015.xlsx"
        ),
        "publisher": "Gregory Clark, University of California, Davis",
        "title": (
            "National Income, Prices, Wages, Land Rents, Population, "
            "England, 1209-1869"
        ),
        "note": "Workbook accompanying Clark (2010), Research in Economic History",
    },
    "farm2002.xls": {
        "url": (
            "https://faculty.econ.ucdavis.edu/faculty/gclark/"
            "English%20Data/farm2002.xls"
        ),
        "publisher": "Gregory Clark, University of California, Davis",
        "title": "Prices of 22 domestic farm products, 1500-1914",
        "note": "Workbook accompanying Clark (2004), The Price History of English Agriculture",
    },
    "ons-ioat-2019.xlsx": {
        "url": (
            "https://www.ons.gov.uk/file?uri=%2Feconomy%2Fnationalaccounts"
            "%2Fsupplyandusetables%2Fdatasets"
            "%2Fukinputoutputanalyticaltablesdetailed%2F2019"
            "%2Fnasu1719pr.xlsx"
        ),
        "publisher": "Office for National Statistics",
        "title": "UK Input-Output Analytical Tables, 2019",
        "note": "Consistent with Blue Book 2022 and Pink Book 2022",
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
