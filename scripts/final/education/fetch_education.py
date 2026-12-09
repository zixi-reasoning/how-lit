"""Download the education series used in docs/final/education.

China
    Ministry of Education annual statistical communiqués, 2020-2025.
    Fields: gross enrolment ratio in higher education; total regular
    undergraduate and vocational-college admissions (普通本科 + 职业本科 +
    高职专科).  The 2020 communiqué reports a single 普通本专科招生 total
    (967.45 万); later communiqués report the components, which are summed.
    Gaokao applicants are from MOE/Xinhua reports.

United States
    NCES Digest of Education Statistics 2025, table 303.70 (total undergraduate
    fall enrolment).  College Board, Trends in College Pricing and Student Aid
    2025, table CP-2 (average published tuition and fees in 2025 dollars).

Run from the repository root:
    python3 scripts/final/education/fetch_education.py
"""

from __future__ import annotations

import csv
import html
import re
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "education"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

MOE = {
    "2020": "https://hudong.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/202108/t20210827_555004.html",
    "2021": "http://www.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/202209/t20220914_660850.html",
    "2022": "https://hudong.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/202307/t20230705_1067278.html",
    "2023": "http://www.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/202410/t20241024_1159002.html",
    "2024": "http://www.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/202506/t20250611_1193760.html",
    "2025": "http://www.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/202607/t20260706_1442870.html",
}

GAOKAO = {
    "2020": ("1071", "https://news.fznews.com.cn/gngj/20250529/57v0kp0pd9.shtml"),
    "2021": ("1078", "http://news.cn/politics/2022-06/01/c_1128702174.htm"),
    "2022": ("1193", "http://news.cn/politics/2022-06/01/c_1128702174.htm"),
    "2023": ("1291", "https://news.fznews.com.cn/gngj/20250529/57v0kp0pd9.shtml"),
    "2024": ("1342", "http://www.moe.gov.cn/jyb_xwfb/xw_zt/moe_357/2025/2025_zt10/mtbd/202506/t20250610_1193607.html"),
    "2025": ("1335", "http://www.moe.gov.cn/jyb_xwfb/xw_zt/moe_357/2025/2025_zt10/mtbd/202506/t20250610_1193607.html"),
}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as response:
        raw = response.read().decode("utf-8", "ignore")
    (RAW / (url.rstrip("/").split("/")[-1] or "index.html")).write_text(raw, encoding="utf-8")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def number(text: str, key: str, pattern: str) -> float:
    match = re.search(pattern, text)
    if not match:
        raise AssertionError(f"{key} not found")
    return float(match.group(1))


def main() -> None:
    records = []
    for year, url in MOE.items():
        page = fetch(url)
        gross = number(page, "gross enrolment", r"高等教育毛入学率[^0-9]{0,20}([0-9.]+)%")
        if year == "2020":
            admissions = number(page, "admissions", r"普通本专科招生([0-9.]+)万人")
        else:
            bachelor = number(page, "bachelor", r"普通本科招生([0-9.]+)万人")
            vocational = number(page, "vocational bachelor", r"职业本科招生([0-9.]+)万人")
            college = number(page, "college", r"高职（专科）招生([0-9.]+)万人")
            admissions = bachelor + vocational + college
        applicants = float(GAOKAO[year][0])
        records.append(
            {
                "year": year,
                "gaokao_applicants_10k": applicants,
                "tertiary_admissions_10k": round(admissions, 2),
                "gross_enrolment_pct": gross,
                "moe_url": url,
                "gaokao_url": GAOKAO[year][1],
            }
        )
        print(year, gross, round(admissions, 2))

    nces_url = "https://nces.ed.gov/programs/digest/d25/tables/dt25_303.70.asp"
    req = urllib.request.Request(nces_url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as response:
        nces_raw = response.read()
    (RAW / "nces30370.html").write_bytes(nces_raw)
    table = pd.read_html(RAW / "nces30370.html")[2]
    us_enrolment = {}
    for _, row in table.iterrows():
        year = str(row.iloc[0])
        if year in {"2020", "2021", "2022", "2023", "2024"} and year not in us_enrolment:
            us_enrolment[year] = int(row.iloc[1])

    cb_url = "https://research.collegeboard.org/media/pdf/Trends-in-College-Pricing-and-Student-Aid-2025-final_1.pdf"
    cb_pdf = RAW / "cb2025.pdf"
    if not cb_pdf.exists():
        subprocess.run(["curl", "-sS", "-L", "-m", "120", "-A", UA, cb_url, "-o", str(cb_pdf)], check=True)
    subprocess.run(["pdftotext", "-layout", str(cb_pdf), str(RAW / "cb2025.txt")], check=True)
    cb_text = (RAW / "cb2025.txt").read_text(encoding="utf-8", errors="ignore")
    cb_rows = {}
    for line in cb_text.splitlines():
        if line.count("$") < 4:
            continue
        m = re.match(r"\s*(20\d\d-\d\d)\s+\$([0-9,]+)\s+[-0-9.]+%\s+\$([0-9,]+)", line)
        if m and "2020-21" <= m.group(1) <= "2025-26":
            cb_rows[m.group(1)] = (int(m.group(2).replace(",", "")), int(m.group(3).replace(",", "")))
    if len(cb_rows) < 4:
        raise AssertionError("College Board table parse failed")

    with (DATA / "education_cn.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    with (DATA / "education_us_tuition.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["academic_year", "private_four_year_tuition_2025usd", "public_four_year_tuition_2025usd"])
        for year, values in sorted(cb_rows.items()):
            writer.writerow([year, values[0], values[1]])

    with (DATA / "education_us_enrolment.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fall_year", "undergraduate_enrolment"])
        for year, value in sorted(us_enrolment.items()):
            writer.writerow([year, value])
    print("wrote education_cn.csv, education_us_tuition.csv, education_us_enrolment.csv")


if __name__ == "__main__":
    main()
