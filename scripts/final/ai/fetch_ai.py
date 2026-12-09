"""Download the AI-compute series used in docs/final/ai.

Primary source
    IDC & Inspur, 《2025年中国人工智能计算力发展评估报告》, February 2025.
    The report's Figure 5 gives China's intelligent compute (FP16) for
    2020-2025.  Values 2020-2024 are estimates of actual capacity; 2025 is
    the report's forecast (1,037.3 EFLOPS).

Enterprise counts
    2020: 《中国互联网发展报告（2021）》, 1,454 AI enterprises.
    2024: MIIT, more than 4,500 AI enterprises (April 2024).
    2025: CAICT, more than 5,300 AI enterprises (September 2025).
    The three counts use different registration scopes, so they are shown as
    anchor points, not as a continuous series.

The script downloads the PDF, converts it with pdftotext, and reads the
numbers from the text layer.  It also downloads the two enterprise-count
pages and checks the quoted numbers.

Run from the repository root:
    python3 scripts/final/ai/fetch_ai.py
"""

from __future__ import annotations

import csv
import html
import re
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "ai"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

IDC_PDF = "http://221.179.172.81/images/20250217/25051739782613888.pdf"
ENTERPRISE_2020 = "https://imgs.xinhuanet.com/tech/20250909/53979c0064c04745adbe2a851a568b20/c.html"
ENTERPRISE_2024 = "https://gxt.hlj.gov.cn/gxt/c107049/202406/c00_31740857.shtml"
ENTERPRISE_2025 = "http://finance.people.com.cn/n1/2025/1002/c1004-40576056.html"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as response:
        return response.read()


def text_of(raw: bytes) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw.decode("utf-8", "ignore"))))


def main() -> None:
    pdf = RAW / "idc2025.pdf"
    pdf.write_bytes(fetch(IDC_PDF))
    txt = RAW / "idc2025.txt"
    subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=True)
    text = txt.read_text(encoding="utf-8", errors="ignore")

    expected = {
        "2020": 75.0,
        "2021": 155.2,
        "2022": 259.9,
        "2023": 416.7,
        "2024": 725.3,
        "2025": 1037.3,
    }
    for year, value in expected.items():
        assert f"{value:g}" in text or f"{value:,.1f}" in text, (year, value)

    enterprises = []
    for year, url, needle in [
        ("2020", ENTERPRISE_2020, "1454"),
        ("2024", ENTERPRISE_2024, "4500"),
        ("2025", ENTERPRISE_2025, "5300"),
    ]:
        page = text_of(fetch(url))
        assert needle in page, (year, needle)
        enterprises.append((year, int(needle), url))
        print(year, "enterprise count verified")

    out = DATA / "ai.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["year", "intelligent_compute_eflops_fp16", "status", "source"])
        for year, value in expected.items():
            writer.writerow([year, value, "forecast" if year == "2025" else "actual", IDC_PDF])
    out2 = DATA / "ai_enterprises.csv"
    with out2.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["year", "ai_enterprises", "source"])
        for row in enterprises:
            writer.writerow(row)
    print("wrote", out, out2)


if __name__ == "__main__":
    main()
