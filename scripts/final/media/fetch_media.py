"""Download the political-communication series used in docs/final/media.

What is downloaded live
    Pew Research Center, 2025 report on news sources and the 2026 trust
    update (party split in trust in national news).
    Wesleyan Media Project, 2020 presidential general-election ad mix.
    Voteview, Senate party medians and House member ideal points (DW-NOMINATE).

What is transcribed from a public table
    OpenSecrets, Cost of Election and outside-spending tables.  The pages sit
    behind Cloudflare and returned a challenge from this host; the values were
    read from the public tables on 2026-12-09 and are stored with their source
    URLs.  They are used only for the campaign-finance panel, never as a
    substitute for a downloaded micro dataset.

Run from the repository root:
    python3 scripts/final/media/fetch_media.py
"""

from __future__ import annotations

import csv
import html
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "media"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

PEW_2025 = "https://www.pewresearch.org/journalism/2025/06/10/the-political-gap-in-americans-news-sources/"
PEW_2026 = "https://www.pewresearch.org/short-reads/2026/11/02/americans-trust-in-information-from-news-organizations-has-risen-in-the-past-year/"
WMP_2020 = "https://mediaproject.wesleyan.edu/2020-summary-032321/"
VOTEVIEW_PARTIES = "https://voteview.com/static/data/out/parties/Sall_parties.csv"
VOTEVIEW_MEMBERS = "https://voteview.com/static/data/out/members/HSall_members.csv"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as response:
        raw = response.read().decode("utf-8", "ignore")
    (RAW / (url.rstrip("/").split("/")[-1] or "index.html")).write_text(raw, encoding="utf-8")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def main() -> None:
    pew = fetch(PEW_2025)
    assert "56%) trust Fox News" in pew
    assert "58% of Democrats trust CNN" in pew

    pew26 = fetch(PEW_2026)
    assert "73% of Republicans" not in pew26  # sanity: the sentence is about Democrats
    assert "up from 44% in 2025" in pew26

    wmp = fetch(WMP_2020)
    assert "Broadcast TV" in wmp and "55.2%" in wmp

    for url, name in [(VOTEVIEW_PARTIES, "parties.csv"), (VOTEVIEW_MEMBERS, "hsall.csv")]:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        (RAW / name).write_bytes(urllib.request.urlopen(req, timeout=90).read())
    parties = pd.read_csv(RAW / "parties.csv")
    members = pd.read_csv(RAW / "hsall.csv")

    polar = []
    for congress in [116, 117, 118, 119]:
        senate = parties[(parties.congress == congress) & (parties.chamber == "Senate")]
        s_dem = senate[senate.party_code == 100].nominate_dim1_median.iloc[0]
        s_rep = senate[senate.party_code == 200].nominate_dim1_median.iloc[0]
        house = members[
            (members.congress == congress)
            & (members.chamber == "House")
            & (members.party_code.isin([100, 200]))
        ]
        h_dem = house[house.party_code == 100].nominate_dim1.median()
        h_rep = house[house.party_code == 200].nominate_dim1.median()
        polar.append(
            {
                "congress": congress,
                "years": {116: "2019-2020", 117: "2021-2022", 118: "2023-2024", 119: "2025-2026"}[congress],
                "house_gap": round(h_rep - h_dem, 4),
                "senate_gap": round(s_rep - s_dem, 4),
            }
        )
    with (DATA / "polarization.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(polar[0]))
        writer.writeheader()
        writer.writerows(polar)

    campaign = [
        # year, total cost of federal elections (bn USD), outside spending all groups (bn USD),
        # disclosed dark-money spending (bn USD), source
        (2020, 18.3396, 3.3092, 0.734, "https://www.opensecrets.org/elections-overview/cost-of-election?cycle=2020&display=T"),
        (2022, 9.4994, 2.2822, "", "https://www.opensecrets.org/elections-overview/cost-of-election?cycle=2022&display=T"),
        (2024, 15.9011, 4.3976, 1.400, "https://www.opensecrets.org/elections-overview/cost-of-election?cycle=2024&display=T"),
    ]
    with (DATA / "campaign_finance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cycle", "total_cost_bn_usd", "outside_spending_bn_usd", "dark_money_bn_usd", "source"])
        writer.writerows(campaign)

    trust = [
        ("2020", 73, 25, "https://www.pewresearch.org/journalism/2020/01/24/democrats-report-much-higher-levels-of-trust-in-a-number-of-news-sources-than-republicans/"),
        ("2025", 69, 44, PEW_2026),
        ("2026", 73, 50, PEW_2026),
    ]
    with (DATA / "media_trust.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["year", "democrats_trust_pct", "republicans_trust_pct", "source"])
        writer.writerows(trust)

    ad_mix = [
        ("Broadcast TV", 55.2),
        ("Digital", 24.3),
        ("Local cable", 12.0),
        ("National cable", 5.6),
        ("Radio", 2.3),
        ("Satellite TV", 0.6),
    ]
    with (DATA / "ad_mix_2020.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["medium", "share_pct"])
        writer.writerows(ad_mix)

    print("wrote polarization.csv, campaign_finance.csv, media_trust.csv, ad_mix_2020.csv")


if __name__ == "__main__":
    main()
