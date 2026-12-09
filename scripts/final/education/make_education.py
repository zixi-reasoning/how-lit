"""Figures for docs/final/education. Data: education_cn.csv, education_us_tuition.csv, education_us_enrolment.csv."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
cn = list(csv.DictReader((HERE.parent / "data" / "education_cn.csv").open(encoding="utf-8")))
years = [r["year"] for r in cn]
applicants = np.array([float(r["gaokao_applicants_10k"]) for r in cn])
admissions = np.array([float(r["tertiary_admissions_10k"]) for r in cn])
gross = np.array([float(r["gross_enrolment_pct"]) for r in cn])

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
ax = axes[0]
x = np.arange(len(years))
ax.bar(x - 0.2, applicants, width=0.38, color=NAVY, label="Gaokao applicants")
ax.bar(x + 0.2, admissions, width=0.38, color=GOLD, label="Tertiary admissions")
for i, (a, b) in enumerate(zip(applicants, admissions)):
    ax.text(i - 0.2, a + 18, f"{a:.0f}", ha="center", fontsize=7.3, color=NAVY)
    ax.text(i + 0.2, b + 18, f"{b:.0f}", ha="center", fontsize=7.3, color="#5b4a12")
ax.set_xticks(x)
ax.set_xticklabels(years)
style(ax, "A. China: applicants and admissions", "10 thousand")
ax.legend(loc="upper left", fontsize=7.5)
ax.set_ylim(0, 1550)

ax = axes[1]
ax.plot(years, gross, color=RED, marker="o", lw=1.8)
for x0, y0 in zip(years, gross):
    ax.text(x0, y0 + 0.7, f"{y0:.1f}%", ha="center", fontsize=7.5, color=RED)
style(ax, "B. China: gross enrolment ratio", "%")
ax.set_ylim(52, 63.5)

fig.suptitle("China's mass higher education, 2020-2025", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.04, "Sources: Ministry of Education annual statistical communiques; gaokao applicant counts from MOE/Xinhua reports. Admissions cover regular bachelor, vocational bachelor, and junior college.",
         fontsize=7.2, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-education-china.png")

us = list(csv.DictReader((HERE.parent / "data" / "education_us_enrolment.csv").open(encoding="utf-8")))
tuition = list(csv.DictReader((HERE.parent / "data" / "education_us_tuition.csv").open(encoding="utf-8")))
enrolment = us

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
ax = axes[0]
ys = [r["fall_year"] for r in enrolment]
vals = [float(r["undergraduate_enrolment"]) / 1e6 for r in enrolment]
bars = ax.bar(ys, vals, color=NAVY, width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}", ha="center", fontsize=8, color=NAVY)
style(ax, "A. US undergraduate enrolment", "million, fall")
ax.set_ylim(0, 18)

ax = axes[1]
ays = [r["academic_year"] for r in tuition]
public = [float(r["public_four_year_tuition_2025usd"]) / 1000 for r in tuition]
private = [float(r["private_four_year_tuition_2025usd"]) / 1000 for r in tuition]
ax.plot(ays, private, color=RED, marker="o", lw=1.6, label="Private four-year")
ax.plot(ays, public, color=NAVY, marker="o", lw=1.6, label="Public four-year, in-state")
style(ax, "B. Published tuition and fees", "thousand USD, 2025 dollars")
ax.legend(loc="center right", fontsize=7.5)
ax.set_ylim(0, 52)
ax.tick_params(axis="x", labelrotation=25)

fig.suptitle("US higher education: enrolment and sticker price", x=0.02, ha="left", fontsize=12.5, color="#222222")
fig.text(0.02, -0.05, "Sources: NCES Digest 2025, table 303.70; College Board, Trends in College Pricing and Student Aid 2025, table CP-2 (inflation-adjusted to 2025 dollars).",
         fontsize=7.2, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-education-us.png")
