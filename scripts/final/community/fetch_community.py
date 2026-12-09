"""Download the two community profiles used in docs/final/community.

United States
    Census Tract 109.01, Tippecanoe County, Indiana.
    Census Reporter API, ACS 2020-2024 5-year estimates:
    B01001 (age/sex), B11001 (households), B19001 (income brackets),
    B19013 (median household income), B25003 (tenure), B25010 (household size).
    Adult residents are the sum of the 18+ age bins in B01001.

China
   金海园社区, 朝阳街道, 静海区, 天津市.
    Community profile gives 3,701 households and 9,000 residents.
    The page does not publish an age structure; adult residents are estimated
    at 80% of the resident total, a modelling assumption stated in the chapter.
    Tianjin per-capita disposable income (53,581 yuan, 2024) is used only to
    calibrate income tiers.

Run from the repository root:
    python3 scripts/final/community/fetch_community.py
"""

from __future__ import annotations

import csv
import html
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "community"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
ACCESS = "2026-12-09"

US_API = (
    "https://api.censusreporter.org/1.0/data/show/latest"
    "?table_ids=B01001,B11001,B19001,B19013,B25003,B25010"
    "&geo_ids=14000US18157010901"
)
US_PROFILE = "https://censusreporter.org/profiles/14000US18157010901-census-tract-10901-tippecanoe-in/"
CN_COMMUNITY = "https://www.12371.cn/2023/09/19/ARTI1695117019659653.shtml"
CN_INCOME = "https://www.tj.gov.cn/sq/tjgb/202503/t20250324_6890361.html"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as response:
        raw = response.read().decode("utf-8", "ignore")
    name = url.rstrip("/").split("/")[-1].split("?")[0] or "index.html"
    (RAW / name).write_text(raw, encoding="utf-8")
    return raw


def text_of(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def main() -> None:
    raw_us = fetch(US_API)
    us = json.loads(raw_us)
    geo = "14000US18157010901"
    tables = us["data"][geo]
    age = tables["B01001"]["estimate"]
    adults = sum(age[f"B01001{i:03d}"] for i in range(7, 26))
    adults += sum(age[f"B01001{i:03d}"] for i in range(31, 50))

    households = tables["B11001"]["estimate"]["B11001001"]
    income = tables["B19013"]["estimate"]["B19013001"]
    tenure_total = tables["B25003"]["estimate"]["B25003001"]
    owner = tables["B25003"]["estimate"]["B25003002"]
    avg_hh = tables["B25010"]["estimate"]["B25010001"]

    inc = tables["B19001"]["estimate"]
    low = sum(inc[f"B19001{i:03d}"] for i in range(2, 8))
    mid = sum(inc[f"B19001{i:03d}"] for i in range(8, 13))
    high = sum(inc[f"B19001{i:03d}"] for i in range(13, 18))
    total_inc = inc["B19001001"]
    assert abs(low + mid + high - total_inc) < 1

    cn_raw = fetch(CN_COMMUNITY)
    cn_text = text_of(cn_raw)
    cn_pop = int(re.search(r"常住人口\s*(\d+)\s*人", cn_text).group(1))
    cn_hh = int(re.search(r"常住人口\s*(\d+)\s*户", cn_text).group(1))
    cn_income_raw = fetch(CN_INCOME)
    cn_income_text = text_of(cn_income_raw)
    cn_income = int(re.search(r"居民人均可支配收入\s*(\d+)\s*元", cn_income_text).group(1))

    assert (cn_pop, cn_hh, cn_income) == (9000, 3701, 53581)

    rows = [
        {
            "community": "Census Tract 109.01, Tippecanoe County, Indiana",
            "country": "US",
            "year": "2020-2024",
            "population": int(age["B01001001"]),
            "adults": int(adults),
            "sample_balls": 8192,
            "households": int(households),
            "median_household_income": int(income),
            "owner_occupied": int(owner),
            "owner_share_pct": round(owner / tenure_total * 100, 2),
            "average_household_size": avg_hh,
            "low_income_share_pct": round(low / total_inc * 100, 2),
            "mid_income_share_pct": round(mid / total_inc * 100, 2),
            "high_income_share_pct": round(high / total_inc * 100, 2),
            "source": US_PROFILE,
            "api": US_API,
            "access_date": ACCESS,
        },
        {
            "community": "天津市静海区朝阳街道金海园社区",
            "country": "CN",
            "year": "2024",
            "population": cn_pop,
            "adults": round(cn_pop * 0.80),
            "sample_balls": 8192,
            "households": cn_hh,
            "median_household_income": "",
            "owner_occupied": "",
            "owner_share_pct": "",
            "average_household_size": round(cn_pop / cn_hh, 2),
            "low_income_share_pct": 30.0,
            "mid_income_share_pct": 45.0,
            "high_income_share_pct": 25.0,
            "source": CN_COMMUNITY,
            "api": CN_INCOME,
            "access_date": ACCESS,
        },
    ]
    with (DATA / "community.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", DATA / "community.csv")
    print("US adults", adults, "CN adults", rows[1]["adults"])


if __name__ == "__main__":
    main()
