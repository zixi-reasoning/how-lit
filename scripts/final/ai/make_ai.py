"""Figure for docs/final/ai. Data: data/ai.csv, data/ai_enterprises.csv."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE.parent / "data" / "ai.csv").open(encoding="utf-8")))
years = [r["year"] for r in rows]
values = np.array([float(r["intelligent_compute_eflops_fp16"]) for r in rows])
status = [r["status"] for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
colors = [NAVY if s == "actual" else "white" for s in status]
bars = ax.bar(years, values, color=colors, edgecolor=NAVY, width=0.6, hatch=["" if s == "actual" else "//" for s in status])
for b, v, s in zip(bars, values, status):
    ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}", ha="center", fontsize=8, color=NAVY)
ax.text(5, 1135, "forecast", ha="center", fontsize=7.5, color=GRAY)
style(ax, "A. Intelligent compute, China", "EFLOPS (FP16)")
ax.set_ylim(0, 1220)

ax = axes[1]
erows = list(csv.DictReader((HERE.parent / "data" / "ai_enterprises.csv").open(encoding="utf-8")))
ex = [int(r["year"]) for r in erows]
ey = [int(r["ai_enterprises"]) for r in erows]
ax.scatter(ex, ey, color=RED, s=32, zorder=3)
for x, y in zip(ex, ey):
    ax.text(x, y + 150, f"{y:,}", ha="center", fontsize=8, color=RED)
ax.set_xlim(2019.5, 2025.5)
style(ax, "B. AI enterprise count", "firms")
ax.set_ylim(0, 6000)

fig.suptitle("China's AI capacity after 2020", x=0.02, ha="left", fontsize=13, color="#222222")
fig.text(0.02, -0.02, "Sources: IDC & Inspur (2025), Fig. 5; MIIT (2024); CAICT (2025). Firm counts use different scopes; 2025 compute is IDC's forecast.",
         fontsize=7.5, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.93))
save(fig, "final-ai-compute.png")
