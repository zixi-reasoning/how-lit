"""Figure for docs/final/multiball. Data: data/multiball.csv (simulate.py)."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GRAY, LIGHT, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE.parent / "data" / "multiball.csv").open(encoding="utf-8")))
series = defaultdict(lambda: defaultdict(list))
for r in rows:
    series[r["kind"]][int(r["firm"])].append(int(r["attendance_index"]))

periods = 24
x = np.arange(periods)
fact = np.array([series["factual"][i] for i in range(100)])
counter = np.array([series["counterfactual"][i] for i in range(100)])
observed = [100.0, 231.5, 147.3, 269.0, 208.2, 253.9]

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
ax = axes[0]
for i in range(100):
    ax.plot(x, fact[i], color=LIGHT, lw=0.45, alpha=0.9, zorder=1)
    ax.plot(x, counter[i], color="#e8b4ba", lw=0.45, alpha=0.85, zorder=1)
ax.plot(x, fact.mean(axis=0), color=NAVY, lw=2.2, label="Factual (mean of 100)", zorder=3)
ax.plot(x, counter.mean(axis=0), color=RED, lw=2.2, label="Counterfactual (10 firms cut)", zorder=3)
ax.scatter([3, 7, 11, 15, 19, 23], observed, color="#111111", s=18, zorder=4, label="Observed annual index")
ax.axvline(8, color=GRAY, lw=0.9, ls=":")
ax.text(8.4, 35, "do starts\n2022", fontsize=7.5, color=GRAY)
style(ax, "A. One hundred cinema paths", "attendance index, 2020 = 100")
ax.set_xlim(0, 23)
ax.set_ylim(0, 300)
ax.set_xticks([3, 7, 11, 15, 19, 23])
ax.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025"])
ax.legend(loc="upper left", fontsize=7.3)

ax = axes[1]
bins = np.arange(180, 280, 6)
ax.hist(fact[:, -1], bins=bins, color=NAVY, alpha=0.55, label="Factual")
ax.hist(counter[:, -1], bins=bins, color=RED, alpha=0.55, label="Counterfactual")
ax.axvline(fact[:, -1].mean(), color=NAVY, lw=1.6, ls="--")
ax.axvline(counter[:, -1].mean(), color=RED, lw=1.6, ls="--")
style(ax, "B. Distribution in 2025Q4", "firms")
ax.set_xlabel("attendance index")
ax.legend(loc="upper left", fontsize=7.3)

fig.suptitle("A 100-ball counterfactual: ten cinemas under a capacity do", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.05, "Model, not data: 100 deterministic balls on a ring, calibrated to the annual box-office index. Thin lines are individual model paths; black dots are observed annual values. The counterfactual is model output.",
         fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-multiball-fan.png")
