#!/usr/bin/env python3
"""Download the raw point-by-point tennis data used by chapter four.

The source is the Match Charting Project (MCP), a crowdsourced archive of
shot-by-shot professional matches.  The raw files are large and are kept in
scripts/vol4/raw/, which is git-ignored; only the aggregated tables produced
by build_dataset.py are committed.

Run:
    python3 scripts/vol4/fetch_data.py
"""
from __future__ import annotations

import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
ACCESS_DATE = "2026-12-09"
BASE = (
    "https://raw.githubusercontent.com/JeffSackmann/"
    "tennis_MatchChartingProject/master/"
)

SOURCES = {
    "charting-m-points-2020s.csv": {
        "url": BASE + "charting-m-points-2020s.csv",
        "title": "Match Charting Project, men's point-by-point data, 2020s",
        "note": "One row per point; serve and return codes in the 1st/2nd columns",
    },
    "charting-m-matches.csv": {
        "url": BASE + "charting-m-matches.csv",
        "title": "Match Charting Project, men's match metadata",
        "note": "Players, date, tournament, surface, handedness",
    },
    "charting-m-stats-ServeDirection.csv": {
        "url": BASE + "charting-m-stats-ServeDirection.csv",
        "title": "Match Charting Project, serve-direction totals",
        "note": "Used only as a cross-check of the parsing",
    },
    "data_dictionary.txt": {
        "url": BASE + "data_dictionary.txt",
        "title": "Match Charting Project, data dictionary",
        "note": "Column definitions for the points files",
    },
}


def main() -> int:
    os.makedirs(RAW, exist_ok=True)
    for name, meta in SOURCES.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"[skip] {name} ({os.path.getsize(path):,} bytes)")
            continue
        print(f"[get ] {name}")
        urllib.request.urlretrieve(meta["url"], path)
        print(f"[ok  ] {name} ({os.path.getsize(path):,} bytes)")
    print(f"access date: {ACCESS_DATE}")
    print("license: CC BY-NC-SA 4.0, Tennis Abstract Match Charting Project")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
