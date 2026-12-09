"""Download the US technology-market series used in docs/final/tech.

Capital expenditure and revenue
    SEC EDGAR companyfacts API, 10-K filings only, fiscal years 2020-2025.
    Tags:
        MSFT, GOOGL, META: PaymentsToAcquirePropertyPlantAndEquipment
        AMZN: PaymentsToAcquireProductiveAssets
        NVDA: PaymentsToAcquireProductiveAssets
    Annual rows are kept only when the XBRL context spans 350-380 days.
    The latest filing for each fiscal year wins (restatements are respected).

Market capitalisation
    CompaniesMarketCap year-end market capitalisation pages.  These are
    secondary aggregations of exchange prices, used only for the market-cap
    panel; the capex and revenue panels come from SEC filings.

Run from the repository root:
    python3 scripts/final/tech/fetch_tech.py
"""

from __future__ import annotations

import csv
import json
import re
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "tech"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "lit-m1 research lizixi@example.com"

SHARE_SOURCES = {
    "nvidia_ai_chip": ("https://www.trendforce.com/presscenter/news/20251030-12762.html", "70%"),
    "tsmc_foundry": ("https://www.trendforce.com/presscenter/news/20260312-12965.html", "70.4%"),
    "tsmc_3nm": ("https://www.trendforce.com/news/2024/04/08/news-tsmcs-advanced-processes-remain-resilient-amid-challenges/", "90%"),
}

COMPANIES = {
    "MSFT": {"cik": "0000789019", "capex": "PaymentsToAcquirePropertyPlantAndEquipment", "slug": "microsoft"},
    "GOOGL": {"cik": "0001652044", "capex": "PaymentsToAcquirePropertyPlantAndEquipment", "slug": "alphabet-google"},
    "AMZN": {"cik": "0001018724", "capex": "PaymentsToAcquireProductiveAssets", "slug": "amazon"},
    "META": {"cik": "0001326801", "capex": "PaymentsToAcquirePropertyPlantAndEquipment", "slug": "meta-platforms"},
    "NVDA": {"cik": "0001045810", "capex": "PaymentsToAcquireProductiveAssets", "slug": "nvidia"},
}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=90) as response:
        data = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            import gzip

            data = gzip.decompress(data)
        return data


def annual_rows(facts: dict, tag: str) -> dict[int, float]:
    rows = facts["facts"]["us-gaap"][tag]["units"]["USD"]
    best: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row.get("form") != "10-K" or not row.get("start") or not row.get("end"):
            continue
        start = date.fromisoformat(row["start"])
        end = date.fromisoformat(row["end"])
        if not (350 <= (end - start).days <= 380):
            continue
        key = (row["start"], row["end"])
        if key not in best or row["filed"] > best[key]["filed"]:
            best[key] = row
    out = {}
    for row in best.values():
        year = int(row["end"][:4])
        if 2020 <= year <= 2025:
            out[year] = row["val"] / 1e9
    return out


def market_caps(slug: str) -> dict[int, float]:
    raw = get(f"https://companiesmarketcap.com/{slug}/marketcap/")
    text = raw.decode("utf-8", "ignore")
    (RAW / f"cmc_{slug}.html").write_text(text, encoding="utf-8")
    found = {}
    for year, value, unit in re.findall(r"<tr><td>(20\d\d)</td><td>\$([0-9.]+) ([TB])</td>", text):
        y = int(year)
        if 2020 <= y <= 2025:
            found[y] = float(value) * (1e12 if unit == "T" else 1e9) / 1e12
    return found


def main() -> None:
    records = []
    for ticker, meta in COMPANIES.items():
        raw = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{meta['cik']}.json")
        (RAW / f"cf_{ticker}.json").write_bytes(raw)
        facts = json.loads(raw)
        capex = annual_rows(facts, meta["capex"])
        revenue_tag = (
            "Revenues"
            if "Revenues" in facts["facts"]["us-gaap"]
            else "RevenueFromContractWithCustomerExcludingAssessedTax"
        )
        revenue = annual_rows(facts, revenue_tag)
        caps = market_caps(meta["slug"])
        for year in range(2020, 2026):
            records.append(
                {
                    "company": ticker,
                    "year": year,
                    "capex_bn_usd": capex.get(year, ""),
                    "revenue_bn_usd": revenue.get(year, ""),
                    "market_cap_tn_usd": caps.get(year, ""),
                }
            )
        print(ticker, "capex", capex)

    share_rows = []
    for key, (url, needle) in SHARE_SOURCES.items():
        raw = get(url)
        text = raw.decode("utf-8", "ignore")
        (RAW / f"share_{key}.html").write_text(text, encoding="utf-8")
        assert needle in text, (key, needle)
        share_rows.append((key, needle, url))
        print(key, "share verified")

    out = DATA / "tech.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["company", "year", "capex_bn_usd", "revenue_bn_usd", "market_cap_tn_usd"],
        )
        writer.writeheader()
        writer.writerows(records)
    with (DATA / "tech_share.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment", "share", "source"])
        writer.writerows(share_rows)
    print("wrote", out, DATA / "tech_share.csv")


if __name__ == "__main__":
    main()
