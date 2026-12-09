"""Figures for docs/final/media. Data: campaign_finance.csv, ad_mix_2020.csv,
media_trust.csv, polarization.csv."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
base = HERE.parent / "data"

campaign = list(csv.DictReader((base / "campaign_finance.csv").open(encoding="utf-8")))
cycles = [r["cycle"] for r in campaign]
total = [float(r["total_cost_bn_usd"]) for r in campaign]
outside = [float(r["outside_spending_bn_usd"]) for r in campaign]
dark = [float(r["dark_money_bn_usd"]) if r["dark_money_bn_usd"] else np.nan for r in campaign]
mix = list(csv.DictReader((base / "ad_mix_2020.csv").open(encoding="utf-8")))

fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
ax = axes[0]
bars = ax.bar(cycles, total, color=NAVY, width=0.58)
for b, v in zip(bars, total):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"${v:.1f}bn", ha="center", fontsize=8, color=NAVY)
style(ax, "A. Total cost of federal elections", "billion USD")
ax.set_ylim(0, 21)

ax = axes[1]
x = np.arange(len(cycles))
ax.bar(x - 0.18, outside, width=0.34, color=RED, label="Outside spending")
ax.bar(x + 0.18, dark, width=0.34, color=GOLD, label="Undisclosed (dark money)")
for i, v in enumerate(outside):
    ax.text(i - 0.18, v + 0.1, f"{v:.1f}", ha="center", fontsize=7.5, color=RED)
for i, v in enumerate(dark):
    if not np.isnan(v):
        ax.text(i + 0.18, v + 0.1, f"{v:.1f}", ha="center", fontsize=7.5, color="#5b4a12")
ax.set_xticks(x)
ax.set_xticklabels(cycles)
style(ax, "B. Outside spending and dark money", "billion USD")
ax.legend(loc="upper left", fontsize=7.3)
ax.set_ylim(0, 5.2)

ax = axes[2]
labels = [r["medium"] for r in mix][::-1]
values = [float(r["share_pct"]) for r in mix][::-1]
ax.barh(labels, values, color=[NAVY if v > 20 else "#7d9dc4" for v in values])
for i, v in enumerate(values):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=7.5, color="#333333")
style(ax, "C. Ad mix, 2020 presidential general", "% of spending")
ax.set_xlim(0, 65)

fig.suptitle("Money and political communication in the US", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.05, "Sources: OpenSecrets Cost of Election and outside-spending tables (accessed 2026-12-09; pages are Cloudflare-protected, values transcribed); Wesleyan Media Project 2020 summary.",
         fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-media-spending.png")

trust = list(csv.DictReader((base / "media_trust.csv").open(encoding="utf-8")))
polar = list(csv.DictReader((base / "polarization.csv").open(encoding="utf-8")))

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax = axes[0]
years = [r["year"] for r in trust]
d = [float(r["democrats_trust_pct"]) for r in trust]
r = [float(r["republicans_trust_pct"]) for r in trust]
x = np.arange(len(years))
ax.bar(x - 0.18, d, width=0.34, color=NAVY, label="Democrats")
ax.bar(x + 0.18, r, width=0.34, color=RED, label="Republicans")
for i in range(len(years)):
    ax.text(i - 0.18, d[i] + 1.5, f"{d[i]:.0f}", ha="center", fontsize=7.5, color=NAVY)
    ax.text(i + 0.18, r[i] + 1.5, f"{r[i]:.0f}", ha="center", fontsize=7.5, color=RED)
ax.set_xticks(x)
ax.set_xticklabels(years)
style(ax, "A. Trust in national news, by party", "%")
ax.legend(loc="upper left", fontsize=7.5)
ax.set_ylim(0, 100)

ax = axes[1]
labels = [r["years"] for r in polar]
house = [float(r["house_gap"]) for r in polar]
senate = [float(r["senate_gap"]) for r in polar]
x = np.arange(len(labels))
ax.plot(x, house, color=RED, marker="o", lw=1.6, label="House")
ax.plot(x, senate, color=NAVY, marker="o", lw=1.6, label="Senate")
for i in range(len(labels)):
    ax.text(i, house[i] + 0.015, f"{house[i]:.2f}", ha="center", fontsize=7.3, color=RED)
    ax.text(i, senate[i] - 0.04, f"{senate[i]:.2f}", ha="center", fontsize=7.3, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
style(ax, "B. Party divide in DW-NOMINATE", "median difference, dim. 1")
ax.legend(loc="lower right", fontsize=7.5)
ax.set_ylim(0.72, 1.0)

fig.suptitle("Media trust and legislative polarisation", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.05, "Sources: Pew Research Center (2020, 2025, 2026); Voteview DW-NOMINATE (116th-119th Congress). The 2026 value is included because it is the latest release; the chapter's test uses 2020-2025.",
         fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-media-polarization.png")
