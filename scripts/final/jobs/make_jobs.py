"""Figure for docs/final/jobs. Data: data/jobs.csv."""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, GREEN, LIGHT, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE.parent / "data" / "jobs.csv").open(encoding="utf-8")))
dates = [datetime.strptime(r["month"], "%Y-%m") for r in rows]
cn = [float(r["china_unemployment_pct"]) if r["china_unemployment_pct"] else np.nan for r in rows]
youth = [float(r["china_youth_16_24_pct"]) if r["china_youth_16_24_pct"] else np.nan for r in rows]
us = [float(r["us_unemployment_pct"]) if r["us_unemployment_pct"] else np.nan for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), sharex=False)

ax = axes[0]
ax.plot(dates, cn, color=NAVY, lw=1.7)
ax.axhline(5.5, color=GRAY, lw=0.8, ls=":")
ax.text(dates[3], 5.58, "5.5% target ceiling", fontsize=7.5, color=GRAY)
ax.annotate("6.2%", xy=(datetime(2020, 2, 1), 6.2), xytext=(datetime(2020, 4, 1), 6.35),
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7), fontsize=8, color=RED)
style(ax, "A. China, urban surveyed unemployment", "%")
ax.set_ylim(4.7, 6.5)

ax = axes[1]
old = [(d, v) for d, v in zip(dates, youth) if d <= datetime(2023, 6, 1) and not np.isnan(v)]
new = [(d, v) for d, v in zip(dates, youth) if d >= datetime(2023, 12, 1) and not np.isnan(v)]
ax.plot([p[0] for p in old], [p[1] for p in old], color=RED, lw=1.7)
ax.plot([p[0] for p in new], [p[1] for p in new], color=RED, lw=1.7, ls="--")
ax.axvspan(datetime(2023, 6, 15), datetime(2023, 12, 1), color=LIGHT, alpha=0.7)
ax.text(datetime(2023, 7, 10), 20.2, "series\nsuspended", fontsize=7.5, color=GRAY, ha="center")
ax.annotate("21.3%", xy=(datetime(2023, 6, 1), 21.3), xytext=(datetime(2022, 4, 1), 21.0),
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7), fontsize=8, color=RED)
ax.text(datetime(2024, 2, 1), 12.0, "new definition\n(excludes students)", fontsize=7.2, color=GRAY)
style(ax, "B. China, age 16-24 unemployment", "%")
ax.set_ylim(11, 23)

ax = axes[2]
ax.plot(dates, us, color=GREEN, lw=1.6, label="Unemployment rate")
ax.set_ylim(2.5, 15.5)
ax.set_xlim(datetime(2020, 1, 1), datetime(2025, 12, 31))
style(ax, "C. US unemployment and job openings", "%")
ax2 = ax.twinx()
jy = [2020, 2021, 2022, 2023, 2024, 2025]
jv = [6361, 9984, 11178, 9268, 7660, 7089]
ax2.step([datetime(y, 7, 1) for y in jy], jv, where="mid", color=GOLD, lw=1.4, label="Job openings (right)")
ax2.set_ylim(4000, 12500)
ax2.set_ylabel("thousands", color=GOLD)
ax2.tick_params(axis="y", colors=GOLD)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(GOLD)
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.5)

for ax in axes:
    ax.set_xlim(datetime(2020, 1, 1), datetime(2025, 12, 31))

fig.suptitle("Labour markets after 2020", x=0.02, ha="left", fontsize=13, color="#222222")
fig.text(0.02, -0.03, "Sources: NBS monthly releases (China); OECD harmonised BLS series (US monthly); BLS JOLTS annual averages (US openings). China's youth series changed definition in Dec 2023; the gap is not interpolated.",
         fontsize=7.3, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.91))
save(fig, "final-jobs-labour.png")
