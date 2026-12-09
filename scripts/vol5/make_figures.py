#!/usr/bin/env python3
"""Draw the three figures for chapter five.

All labels inside the figures are English, following the book's style.

- vol5-dag.png: observational graph and the truncated graph after do(X=x)
- vol5-event-study.png: event-study coefficients, 2017-2024
- vol5-minwage-scatter.png: minimum-wage growth and restaurant employment

Run:
    python3 scripts/vol5/make_figures.py
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
PUBLIC = os.path.abspath(os.path.join(HERE, "..", "..", "docs", "public"))

NAVY = "#173f5f"
TEAL = "#20639b"
ORANGE = "#d97706"
RED = "#b91c1c"
GRAY = "#6b7280"
LIGHT = "#f3f4f6"


def node(ax, x, y, text, edge=NAVY, face="white", width=0.26, height=0.13, fontsize=10):
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.4,
        edgecolor=edge,
        facecolor=face,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color="#111827", zorder=4)


def arrow(ax, start, end, color=NAVY, style="-|>", linestyle="-", lw=1.5, shrink=0.04):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        color=color,
        linestyle=linestyle,
        shrinkA=shrink * 100,
        shrinkB=shrink * 100,
        zorder=2,
    )
    ax.add_patch(patch)


def draw_dag() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    node(ax, 0.16, 0.72, "Demand\nW")
    node(ax, 0.50, 0.30, "Minimum wage\nX")
    node(ax, 0.84, 0.72, "Restaurant\nemployment Y")
    arrow(ax, (0.27, 0.66), (0.43, 0.38))
    arrow(ax, (0.29, 0.72), (0.71, 0.72))
    arrow(ax, (0.57, 0.38), (0.73, 0.66))
    ax.set_title("Observational graph", fontsize=12, color="#111827", pad=8)
    ax.text(
        0.5,
        0.07,
        "W confounds X and Y; the edge X to Y is the target.",
        ha="center",
        fontsize=9,
        color=GRAY,
    )

    ax = axes[1]
    node(ax, 0.16, 0.72, "Demand\nW")
    node(ax, 0.50, 0.30, "do(X = x)", edge=RED, face="#fef2f2")
    node(ax, 0.84, 0.72, "Restaurant\nemployment Y")
    arrow(ax, (0.29, 0.72), (0.71, 0.72))
    arrow(ax, (0.57, 0.38), (0.73, 0.66), color=RED)
    arrow(ax, (0.27, 0.66), (0.42, 0.38), color=GRAY, linestyle=(0, (4, 3)), style="-")
    ax.plot([0.365], [0.535], marker="x", color=RED, markersize=9, markeredgewidth=2)
    ax.set_title("Graph after intervention", fontsize=12, color="#111827", pad=8)
    ax.text(
        0.5,
        0.07,
        "The incoming edge to X is removed; W still affects Y.",
        ha="center",
        fontsize=9,
        color=GRAY,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(PUBLIC, "vol5-dag.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_event_study() -> None:
    frame = pd.read_csv(os.path.join(OUT, "event_study.csv"))
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.axhline(0, color="#9ca3af", linewidth=1)
    ax.axvline(2019, color="#9ca3af", linewidth=1, linestyle=(0, (3, 3)))
    ax.axvline(2020, color=ORANGE, linewidth=1, linestyle=(0, (3, 3)), alpha=0.8)
    ax.errorbar(
        frame["year"],
        frame["coef"],
        yerr=1.96 * frame["se"],
        fmt="o-",
        color=TEAL,
        ecolor=TEAL,
        elinewidth=1.4,
        capsize=3,
        markersize=5,
        linewidth=1.8,
        zorder=3,
    )
    ax.fill_between(
        frame["year"],
        frame["coef"] - 1.96 * frame["se"],
        frame["coef"] + 1.96 * frame["se"],
        color=TEAL,
        alpha=0.10,
    )
    ax.set_xticks(frame["year"])
    ax.set_xlabel("Year")
    ax.set_ylabel("Coefficient on treatment intensity")
    ax.set_title("Event study: restaurant employment and minimum wage growth", fontsize=12)
    ax.text(
        2020.08,
        ax.get_ylim()[0] * 0.92,
        "COVID-19",
        color=ORANGE,
        fontsize=9,
        va="bottom",
    )
    row2020 = frame.loc[frame["year"] == 2020].iloc[0]
    row2024 = frame.loc[frame["year"] == 2024].iloc[0]
    ax.annotate(
        f"{row2020['coef']:.3f}",
        (2020, row2020["coef"]),
        textcoords="offset points",
        xytext=(8, -14),
        fontsize=9,
        color=NAVY,
    )
    ax.annotate(
        f"{row2024['coef']:.3f}",
        (2024, row2024["coef"]),
        textcoords="offset points",
        xytext=(-30, -16),
        fontsize=9,
        color=NAVY,
    )
    ax.text(
        0.01,
        -0.20,
        "Base year 2019 = 0. Bars are 95% confidence intervals, clustered by state.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=GRAY,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PUBLIC, "vol5-event-study.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_scatter() -> None:
    frame = pd.read_csv(os.path.join(DATA, "state_changes_2019_2024.csv"))
    x = 100 * frame["delta_log_minwage"]
    y = 100 * frame["delta_log_emp"]
    size = 18 + 90 * (frame["employment_2019"] / frame["employment_2019"].max())
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.scatter(x, y, s=size, color=TEAL, alpha=0.55, edgecolor="white", linewidth=0.8, zorder=3)
    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(x.min() - 1, x.max() + 1, 50)
    ax.plot(grid, intercept + slope * grid, color=ORANGE, linewidth=1.8, zorder=2)
    labels = {
        "CA": (6, 5),
        "TX": (6, -10),
        "NY": (-10, 8),
        "FL": (7, 5),
        "IL": (-22, -8),
        "VA": (7, -2),
        "NV": (7, 6),
        "WA": (-4, 9),
        "HI": (-24, 2),
        "MI": (5, 4),
    }
    for _, row in frame.iterrows():
        if row["abbrev"] in labels:
            dx, dy = labels[row["abbrev"]]
            ax.annotate(
                row["abbrev"],
                (100 * row["delta_log_minwage"], 100 * row["delta_log_emp"]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=9,
                color=NAVY,
            )
    ax.axhline(0, color="#9ca3af", linewidth=1)
    ax.axvline(0, color="#9ca3af", linewidth=1)
    ax.set_xlabel("Log change in state minimum wage, 2019-2024 (percent)")
    ax.set_ylabel("Log change in restaurant employment, 2019-2024 (percent)")
    ax.set_title("Minimum wage growth and restaurant employment growth", fontsize=12)
    ax.text(
        0.01,
        -0.22,
        f"51 states + DC. Point size = 2019 employment. OLS slope = {slope:.3f}.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=GRAY,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PUBLIC, "vol5-minwage-scatter.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    os.makedirs(PUBLIC, exist_ok=True)
    draw_dag()
    draw_event_study()
    draw_scatter()
    print("wrote docs/public/vol5-dag.png")
    print("wrote docs/public/vol5-event-study.png")
    print("wrote docs/public/vol5-minwage-scatter.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
