"""Download and verify the film-market series used in docs/final/film.

The chapter uses six annual observations, 2020-2025.  Every value below was
read from a page published by the China Film Administration (国家电影局),
Xinhua, or a China Film Administration release reproduced by CCTV.  The
script downloads each page, strips tags, and asserts that the quoted number
still appears on the page.  It writes data/film.csv only when every check
passes; otherwise it raises, so a stale or moved source cannot silently
produce a table.

Run from the repository root:
    python3 scripts/final/film/fetch_film.py
"""

from __future__ import annotations

import csv
import html
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "film"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

# year, box office in 100 million yuan, domestic share in percent,
# admissions in 100 million, screens at year end (None if not published),
# Spring Festival box office in 100 million yuan (None if cinemas closed)
ROWS = [
    ("2020", 204.17, 83.72, 5.48, 75581, None),
    ("2021", 472.58, 84.49, 11.67, 82248, 78.22),
    ("2022", 300.67, 84.85, 7.12, None, 60.35),
    ("2023", 549.15, 83.77, 12.99, 86310, 67.58),
    ("2024", 425.02, 78.68, 10.10, 90968, 80.16),
    ("2025", 518.32, 79.67, 12.38, 93187, 95.10),
]

SOURCES = {
    "2020": "https://www.xinhuanet.com/2021-01/01/c_1126936560.htm",
    "2021": "https://www.chinafilm.gov.cn/xwzx/gzdt/202201/t20220105_441243.html",
    "2022": "https://www.chinafilm.gov.cn/xwzx/gzdt/202301/t20230106_666706.html",
    "2023": "https://www.chinafilm.gov.cn/xwzx/gzdt/202401/t20240102_825148.html",
    "2024": "https://www.chinafilm.gov.cn/xwzx/gzdt/202501/t20250102_879736.html",
    "2025": "https://www.chinafilm.gov.cn/xwzx/gzdt/202601/t20260105_944809.html",
}

SPRING_SOURCES = {
    "2021": "https://news.cctv.com/2021/02/19/ARTInZUvItUa254Ck3Ba3yoB210219.shtml",
    "2022": "https://www.chinafilm.gov.cn/xwzx/gzdt/202202/t20220208_441247.html",
    "2023": "https://www.chinafilm.gov.cn/xwzx/gzdt/202302/t20230222_667400.html",
    "2024": "https://www.chinafilm.gov.cn/xwzx/gzdt/202402/t20240218_832702.html",
    "2025": "https://www.chinafilm.gov.cn/xwzx/gzdt/202502/t20250205_884024.html",
}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as response:
        raw = response.read()
    text = raw.decode("utf-8", "ignore")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text)))


def has(text: str, value: float | int | None, unit: str) -> bool:
    if value is None:
        return True
    candidates = {f"{value:g}", f"{value:.2f}", f"{value:.1f}"}
    return any(c + unit in text for c in candidates) or any(c in text for c in candidates)


def main() -> None:
    for year, *values in ROWS:
        page = fetch(SOURCES[year])
        (RAW / f"{year}.html").write_text(page, encoding="utf-8")
        box, share, admissions, screens, spring = values
        assert has(page, box, "亿"), (year, "box office", box)
        assert has(page, share, "%"), (year, "domestic share", share)
        assert has(page, admissions, "亿"), (year, "admissions", admissions)
        if screens is not None:
            assert has(page, screens, "块"), (year, "screens", screens)
        if spring is not None:
            spring_page = fetch(SPRING_SOURCES[year])
            (RAW / f"{year}-spring.html").write_text(spring_page, encoding="utf-8")
            assert has(spring_page, spring, "亿"), (year, "spring", spring)
        print(year, "verified")

    out = DATA / "film.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "year",
                "box_office_100m_yuan",
                "domestic_share_pct",
                "admissions_100m",
                "screens",
                "spring_festival_100m_yuan",
                "source_url",
                "spring_source_url",
            ]
        )
        for year, box, share, admissions, screens, spring in ROWS:
            writer.writerow(
                [
                    year,
                    box,
                    share,
                    admissions,
                    "" if screens is None else screens,
                    "" if spring is None else spring,
                    SOURCES[year],
                    SPRING_SOURCES.get(year, ""),
                ]
            )
    print("wrote", out)


if __name__ == "__main__":
    main()
