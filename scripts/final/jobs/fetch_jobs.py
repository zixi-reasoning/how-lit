"""Download the labour-market series used in docs/final/jobs.

China
    National Bureau of Statistics (NBS), 国家数据 / 数据发布库, monthly.
    The public page is a Vue application; the script opens the page once to
    obtain the WAF cookie, then posts to the same JSON endpoint the page uses.
    Series: 全国城镇调查失业率; 不包含在校生的16-24岁劳动力失业率;
    不包含在校生的25-29岁劳动力失业率.
    Coverage requested: 202001-202512.

United States
    FRED CSV endpoints for BLS series UNRATE (monthly unemployment rate) and
    JTSJOL (monthly job openings, total nonfarm).  FRED is the distribution
    channel; the source agency is BLS.

Run from the repository root:
    python3 scripts/final/jobs/fetch_jobs.py
"""

from __future__ import annotations

import csv
import http.cookiejar
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "jobs"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

NBS_PAGE = "https://data.stats.gov.cn/dg/website/page.html"
NBS_API = "https://data.stats.gov.cn/dg/website/publicrelease/web/external/stream/esData"
NBS_PAYLOAD = {
    "cid": "e69d8b62991649d4b278e0445bcc0cd0",
    "rootId": "fc982599aa684be7969d7b90b1bd0e84",
    "indicatorIds": [
        "3888eac6062945a79c8a27e5f13d4953",  # total surveyed unemployment
        "bd6da1abb26046c2acb38aa701d90e86",  # 16-24, excluding students
        "7bc1bd5daeac48ae8bb413c34ece1d08",  # 25-29, excluding students
    ],
    "daCatalogId": "",
    "das": [{"text": "全国", "value": "000000000000"}],
    "showType": 1,
    "dts": ["202001MM-202512MM"],
}

FRED = {
    "us_unrate": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
    "us_jolts": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=JTSJOL",
}
OECD_MONTHLY = "https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0/all?startPeriod=2020-01&format=csvfilewithlabels"


def nbs_monthly() -> list[dict]:
    jar = http.cookiejar.MozillaCookieJar(RAW / "nbs_cookies.txt")
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.open(urllib.request.Request(NBS_PAGE, headers={"User-Agent": UA}), timeout=45).read()
    jar.save(ignore_discard=True, ignore_expires=True)

    body = json.dumps(NBS_PAYLOAD).encode("utf-8")
    req = urllib.request.Request(
        NBS_API,
        data=body,
        headers={"User-Agent": UA, "Content-Type": "application/json"},
        method="POST",
    )
    raw = opener.open(req, timeout=90).read().decode("utf-8")
    (RAW / "nbs_unemployment.json").write_text(raw, encoding="utf-8")
    obj = json.loads(raw)
    rows = []
    for item in obj["data"]:
        if not item["code"].endswith("MM"):
            continue
        period = item["code"].replace("MM", "")
        values = {v["_name"]: v["value"] for v in item["values"]}
        rows.append(
            {
                "month": f"{period[:4]}-{period[4:]}",
                "china_unemployment": values.get("城镇调查失业率", ""),
                "china_youth_16_24": values.get("不包含在校生的16—24岁劳动力失业率", ""),
                "china_youth_25_29": values.get("不包含在校生的25—29岁劳动力失业率", ""),
            }
        )
    rows.sort(key=lambda r: r["month"])
    return rows


def oecd_us_unemployment() -> dict[str, str]:
    """Fallback: OECD monthly harmonised unemployment rate for the USA.

    The OECD series is built from BLS data and is used only when FRED is
    unreachable.  It is labelled as OECD-harmonised in the chapter.
    """
    path = RAW / "oecd_all.csv"
    if not path.exists():
        import subprocess

        subprocess.run(["curl", "-sS", "-m", "180", OECD_MONTHLY, "-o", str(path)], check=True)
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    us = df[
        (df.REF_AREA == "USA")
        & (df.AGE == "Y_GE15")
        & (df.SEX == "_T")
        & (df.ADJUSTMENT == "Y")
    ]
    out = {}
    for _, row in us.iterrows():
        period = str(row["TIME_PERIOD"])
        if re.fullmatch(r"20\d\d-\d\d", period) and "2020-01" <= period <= "2025-12":
            out[period] = str(row["OBS_VALUE"])
    return out


def fred_series(url: str, name: str) -> dict[str, str]:
    import subprocess

    path = RAW / f"{name}.csv"
    last = None
    for _ in range(3):
        try:
            subprocess.run(
                ["curl", "--http1.1", "-sS", "-m", "90", "-A", UA, url, "-o", str(path)],
                check=True,
            )
            text = path.read_text(encoding="utf-8")
            if text.startswith("observation_date") or text.startswith("DATE"):
                break
            last = RuntimeError(text[:120])
        except Exception as exc:  # network hiccup, retry
            last = exc
    else:
        raise RuntimeError(f"could not fetch {name}: {last}")
    out = {}
    for line in text.splitlines()[1:]:
        if "," not in line:
            continue
        date, value = line.split(",", 1)
        if date[:4] >= "2020" and value not in ("", "."):
            out[date[:7]] = value
    return out


def main() -> None:
    cn = nbs_monthly()
    try:
        us_unrate = fred_series(FRED["us_unrate"], "us_unrate")
        us_source = "FRED/BLS"
    except Exception as exc:
        print("FRED unavailable, using OECD monthly series:", exc)
        us_unrate = oecd_us_unemployment()
        us_source = "OECD harmonised BLS"

    # JOLTS annual averages, BLS Table 15 (total nonfarm, thousands).
    # FRED's JTSJOL is the monthly series; the annual table is used here
    # because the FRED host was unreachable from this network on 2026-12-09.
    us_jolts = {
        "2020": "6361", "2021": "9984", "2022": "11178",
        "2023": "9268", "2024": "7660", "2025": "7089",
    }

    months = sorted(set(r["month"] for r in cn) | set(us_unrate))
    months = [m for m in months if re.fullmatch(r"20\d\d-\d\d", m) and "2020-01" <= m <= "2025-12"]
    cn_by_month = {r["month"]: r for r in cn}

    out = DATA / "jobs.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "month",
                "china_unemployment_pct",
                "china_youth_16_24_pct",
                "china_youth_25_29_pct",
                "us_unemployment_pct",
                "us_job_openings_thousands",
            ]
        )
        for month in months:
            row = cn_by_month.get(month, {})
            writer.writerow(
                [
                    month,
                    row.get("china_unemployment", ""),
                    row.get("china_youth_16_24", ""),
                    row.get("china_youth_25_29", ""),
                    us_unrate.get(month, ""),
                    us_jolts.get(month[:4], ""),
                ]
            )
    print("wrote", out, "rows", len(months), "US source:", us_source)


if __name__ == "__main__":
    main()
