#!/usr/bin/env python3
"""Download the raw data used by chapter five.

Two public sources:

1. BLS Quarterly Census of Employment and Wages (QCEW), annual averages,
   private ownership, NAICS 722 (food services and drinking places), all
   states.  The QCEW API returns one CSV per year and industry.
2. U.S. Department of Labor, Wage and Hour Division, "Changes in Basic
   Minimum Wages in Non-Farm Employment Under State Law: Selected Years
   1968 to 2024".  The page contains the state-by-year table used here.

The BLS edge cache sometimes returns an "Access Denied" HTML page when
requests arrive too quickly.  The script therefore sleeps between requests
and checks for an expected marker in every download.

Run:
    python3 scripts/vol5/fetch_data.py
"""
from __future__ import annotations

import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
ACCESS_DATE = "2026-12-09"

QCEW_YEARS = range(2017, 2026)
QCEW_URL = "https://data.bls.gov/cew/data/api/{year}/a/industry/722.csv"
DOL_URL = "https://www.dol.gov/agencies/whd/state/minimum-wage/history"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/html;q=0.9,*/*;q=0.8",
}


def fetch(url: str, path: str, min_bytes: int, marker: bytes, retries: int = 4) -> bool:
    if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
        with open(path, "rb") as handle:
            existing = handle.read(8192).lower()
        if marker in existing:
            print(f"[skip] {os.path.basename(path)} ({os.path.getsize(path):,} bytes)")
            return False
    last_error = None
    for attempt in range(1, retries + 1):
        print(f"[get ] {url} (attempt {attempt})")
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read()
            if len(payload) < min_bytes:
                raise ValueError(f"file too small: {len(payload)} bytes")
            if marker not in payload[:8192].lower():
                raise ValueError("server returned the wrong page")
            with open(path, "wb") as handle:
                handle.write(payload)
            print(f"[ok  ] {os.path.basename(path)} ({len(payload):,} bytes)")
            return True
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            last_error = error
            print(f"[warn] {error}; sleeping before retry")
            time.sleep(10 * attempt)
    raise RuntimeError(f"could not download {url}: {last_error}")


def main() -> int:
    os.makedirs(RAW, exist_ok=True)
    for year in QCEW_YEARS:
        downloaded = fetch(
            QCEW_URL.format(year=year),
            os.path.join(RAW, f"qcew_722_{year}.csv"),
            min_bytes=100_000,
            marker=b"area_fips",
        )
        if downloaded:
            time.sleep(6)
    fetch(
        DOL_URL,
        os.path.join(RAW, "dol_minwage_history.html"),
        min_bytes=50_000,
        marker=b"minimum wage",
    )
    print(f"access date: {ACCESS_DATE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
