"""Figure for docs/final/tech. Data: data/tech.csv."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE.parent / "data" / "tech.csv").open(encoding="utf-8")))
years = list(range(2020, 2026))
capex = defaultdict(lambda: np.zeros(len(years)))
revenue = defaultdict(lambda: np.zeros(len(years)))
market = defaultdict(lambda: np.zeros(len(years)))
for r in rows:
    i = years.index(int(r["year"]))
    if r["capex_bn_usd"]:
        capex[r["company"]][i] = float(r["capex_bn_usd"])
    if r["revenue_bn_usd"]:
        revenue[r["company"]][i] = float(r["revenue_bn_usd"])
    if r["market_cap_tn_usd"]:
        market[r["company"]][i] = float(r["market_cap_tn_usd"])

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9))

ax = axes[0]
colors = {"MSFT": NAVY, "GOOGL": "#4b6f9b", "AMZN": "#7d9dc4", "META": "#b7c8dd"}
bottom = np.zeros(len(years))
for company in ["MSFT", "GOOGL", "AMZN", "META"]:
    ax.bar(years, capex[company], bottom=bottom, color=colors[company], width=0.62, label=company)
    bottom += capex[company]
for x, total in zip(years, bottom):
    ax.text(x, total + 4, f"{total:.0f}", ha="center", fontsize=8, color=NAVY)
style(ax, "A. Big-tech capital expenditure", "billion USD")
ax.legend(loc="upper left", fontsize=7.2, ncol=2)
ax.set_ylim(0, 390)

ax = axes[1]
for company, color in [("MSFT", NAVY), ("GOOGL", "#4b6f9b"), ("AMZN", "#7d9dc4"), ("META", "#b7c8dd"), ("NVDA", RED)]:
    ax.plot(years, market[company], color=color, marker="o", ms=3, lw=1.5, label=company)
style(ax, "B. Year-end market capitalisation", "trillion USD")
ax.legend(loc="upper left", fontsize=7.2, ncol=2)
ax.set_ylim(0, 5.2)

ax = axes[2]
bars = ax.bar(years, revenue["NVDA"], color=GOLD, width=0.62)
for b, v in zip(bars, revenue["NVDA"]):
    if v > 0:
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=8, color="#5b4a12")
style(ax, "C. Nvidia revenue", "billion USD")
ax.set_ylim(0, 235)

fig.suptitle("US technology: capex, market value, and the accelerator supplier", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.04, "Sources: SEC EDGAR 10-K companyfacts (capex, revenue); CompaniesMarketCap year-end market capitalisation. Nvidia fiscal years end in January; 2020 and 2021 are shown on the calendar-year axis by fiscal-year end.",
         fontsize=7.2, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-tech-market.png")
