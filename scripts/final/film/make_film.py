"""Figure for docs/final/film. Data: data/film.csv (fetch_film.py)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, LIGHT, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE.parent / "data" / "film.csv").open(encoding="utf-8")))
years = [r["year"] for r in rows]
box = np.array([float(r["box_office_100m_yuan"]) for r in rows])
share = np.array([float(r["domestic_share_pct"]) for r in rows])
screens = [float(r["screens"]) if r["screens"] else np.nan for r in rows]
spring = [float(r["spring_festival_100m_yuan"]) if r["spring_festival_100m_yuan"] else np.nan for r in rows]

fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))
ax = axes[0, 0]
bars = ax.bar(years, box, color=[NAVY if y != "2020" else GRAY for y in years], width=0.62)
ax.axhline(box[0], color=GRAY, lw=0.8, ls=":")
for b, v in zip(bars, box):
    ax.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.0f}", ha="center", fontsize=8, color="#333333")
style(ax, "A. Annual box office", "100 million yuan")
ax.set_ylim(0, 620)

ax = axes[0, 1]
ax.plot(years, share, color=RED, marker="o", lw=1.8)
ax.axhline(80, color=GRAY, lw=0.8, ls=":")
ax.fill_between(years, 70, share, color=RED, alpha=0.08)
for x, y in zip(years, share):
    ax.text(x, y + 1.2, f"{y:.1f}", ha="center", fontsize=8, color=RED)
style(ax, "B. Domestic film share", "% of annual box office")
ax.set_ylim(70, 92)

ax = axes[1, 0]
ax.plot(years, screens, color=NAVY, marker="o", lw=1.8)
for x, y in zip(years, screens):
    if not np.isnan(y):
        ax.text(x, y + 900, f"{y/1000:.1f}k", ha="center", fontsize=8, color=NAVY)
ax.annotate("2022 not published", xy=("2022", 84000), xytext=("2022", 76000),
            arrowprops=dict(arrowstyle="-", color=GRAY), color=GRAY, fontsize=8, ha="center")
style(ax, "C. Screens at year end", "screens")
ax.set_ylim(70000, 98000)

ax = axes[1, 1]
bars = ax.bar(years, spring, color=GOLD, width=0.62)
for b, v in zip(bars, spring):
    if not np.isnan(v):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", fontsize=8, color="#5b4a12")
ax.annotate("cinemas closed", xy=("2020", 2), xytext=("2020", 30), color=GRAY, fontsize=8, ha="center")
style(ax, "D. Spring Festival box office", "100 million yuan")
ax.set_ylim(0, 110)

fig.suptitle("China's film market, 2020-2025", x=0.02, ha="left", fontsize=13, color="#222222")
fig.text(0.02, -0.01, "Sources: China Film Administration annual releases; Xinhua (2020). 2022 screen count not published; no interpolation.",
         fontsize=7.5, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
save(fig, "final-film-market.png")
