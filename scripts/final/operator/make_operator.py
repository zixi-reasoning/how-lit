"""Figure for docs/final/operator. Data: film.csv, plan_results.json."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
base = HERE.parent / "data"
rows = list(csv.DictReader((base / "film.csv").open(encoding="utf-8")))
years = [r["year"] for r in rows]
identity = json.loads((base / "plan_results.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))

ax = axes[0]
domestic = np.array([x[0] for x in identity["identity_rows"]])
imported = np.array([x[1] for x in identity["identity_rows"]])
ax.scatter(domestic, imported, color=NAVY, s=32, zorder=3)
offsets = [(-48, 9), (0, 0), (0, 0), (0, 0), (-10, 11), (8, 5)]
for d, i, y, off in zip(domestic, imported, years, offsets):
    if y in ("2020", "2025"):
        ax.annotate(y, (d, i), textcoords="offset points", xytext=off, fontsize=7.2, color=GRAY)
xs = np.linspace(780, 860, 50)
ax.plot(xs, 1000 - xs, color=RED, lw=1.5, ls="--", label="imported = -domestic + 1000")
style(ax, "A. An exact identity", "imported share, tenths of a point")
ax.set_xlabel("domestic share, tenths of a point")
ax.legend(loc="lower left", fontsize=7.5)
ax.text(806, 219, "POST /plan: 1 equation", fontsize=7.5, color=RED)

ax = axes[1]
admissions = np.array([x[0] for x in identity["admission_rows"]])
box = np.array([x[1] for x in identity["admission_rows"]])
ax.scatter(admissions, box, color=NAVY, s=32, zorder=3)
for a, b, y in zip(admissions, box, years):
    ax.annotate(y, (a, b), textcoords="offset points", xytext=(4, 4), fontsize=7.2, color=GRAY)
coef = np.polyfit(admissions, box, 1)
xs = np.linspace(500, 1320, 50)
ax.plot(xs, np.polyval(coef, xs), color=GRAY, lw=1.2, ls=":", label="least-squares line (not exact)")
style(ax, "B. No exact integer law", "box office, million yuan")
ax.set_xlabel("admissions, millions")
ax.legend(loc="upper left", fontsize=7.5)
ax.text(520, 50000, "POST /plan: 0 equations", fontsize=7.5, color=RED)

fig.suptitle("What /plan can and cannot recover", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.06, "Data: China Film Administration, 2020-2025. /plan searches exact integer-linear equations on the stated lattice; an empty result is a boundary, not a failed regression.",
         fontsize=7.2, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-operator-plan.png")
