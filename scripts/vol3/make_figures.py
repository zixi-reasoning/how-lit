#!/usr/bin/env python3
"""Draw the two figures used in chapter three.

Figure 1 reads the cleaned UK and US panels.  Figure 2 is a model
diagram built from the same parameters as model.py.  All labels are in
English, as the book requires.

Run:
    python3 scripts/vol3/make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
PUBLIC = os.path.abspath(os.path.join(HERE, "..", "..", "docs", "public"))
os.makedirs(PUBLIC, exist_ok=True)

NAVY = "#1f3a5f"
RUST = "#b55239"
TEAL = "#2f7f7a"
GOLD = "#c9a227"
GRAY = "#6b6b6b"
LIGHT = "#e9e4d8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9,
    "axes.edgecolor": "#4a4a4a",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    path = os.path.join(PUBLIC, name)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def source(ax, text: str, y: float = -0.22) -> None:
    ax.annotate(
        text,
        xy=(0.0, y),
        xycoords="axes fraction",
        fontsize=6.3,
        color=GRAY,
        va="top",
    )


def shade(ax, start: float, end: float) -> None:
    ax.axvspan(start, end, color="#f3efe6", zorder=0, lw=0)


def keynes_uk() -> None:
    uk = pd.read_csv(os.path.join(DATA, "uk_1920_1940.csv"))
    us = pd.read_csv(os.path.join(DATA, "us_1929_1940.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    ax = axes[0, 0]
    ax.plot(uk.year, uk.rgdp_index_1929, color=NAVY, lw=1.8, label="United Kingdom")
    ax.plot(us.year, us.rgdp_index_1929, color=RUST, lw=1.8, label="United States")
    ax.axhline(100, color=GRAY, lw=0.7, ls=":")
    ax.axvline(1929, color=GRAY, lw=0.7, ls=":")
    ax.set_xlim(1920, 1941)
    ax.set_xticks([1920, 1925, 1930, 1935, 1940])
    ax.set_ylabel("Index, 1929 = 100")
    ax.set_title("Real GDP: the Depression was not the same everywhere")
    ax.legend(loc="lower left", fontsize=7)

    ax = axes[0, 1]
    shade(ax, 1929, 1932)
    ax.plot(uk.year, uk.unemployment_pct, color=RUST, lw=1.9)
    ax.set_xlim(1920, 1941)
    ax.set_xticks([1920, 1925, 1930, 1935, 1940])
    ax.set_ylabel("Percent of labour force")
    ax.set_title("Unemployment rate, United Kingdom")

    ax = axes[1, 0]
    shade(ax, 1929, 1932)
    ax.plot(uk.year, uk.gov_share_pct, color=TEAL, lw=1.8, label="Share of GDP")
    ax.set_xlim(1920, 1941)
    ax.set_xticks([1920, 1925, 1930, 1935, 1940])
    ax.set_ylabel("Government consumption, percent of GDP", color=TEAL)
    ax.tick_params(axis="y", colors=TEAL)
    ax2 = ax.twinx()
    ax2.plot(uk.year, uk.gov_real_index_1929, color=GOLD, lw=1.4, ls="--",
             label="Real spending index")
    ax2.set_ylabel("Real government consumption, 1929 = 100", color=GOLD)
    ax2.tick_params(axis="y", colors=GOLD)
    ax.set_title("Government: share of GDP and real spending")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7)

    ax = axes[1, 1]
    shade(ax, 1929, 1932)
    ax.plot(uk.year, uk.m4_real_index_1929, color=NAVY, lw=1.8, label="Real M4")
    ax.set_xlim(1920, 1941)
    ax.set_xticks([1920, 1925, 1930, 1935, 1940])
    ax.set_ylabel("Real M4, 1929 = 100", color=NAVY)
    ax.tick_params(axis="y", colors=NAVY)
    ax2 = ax.twinx()
    ax2.plot(uk.year, uk.bank_rate_pct, color=RUST, lw=1.4, ls="--", label="Bank Rate")
    ax2.set_ylabel("Bank Rate, percent", color=RUST)
    ax2.tick_params(axis="y", colors=RUST)
    ax.set_title("Money and the Bank Rate")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7)

    fig.tight_layout()
    fig.text(
        0.01, -0.01,
        "Sources: Bank of England, A Millennium of Macroeconomic Data for the UK (2024); "
        "FRED GDPCA (BEA). Access date 2026-12-09. UK GDP is GDP(A); M4 is a quarterly average.",
        fontsize=6.2, color=GRAY, va="top",
    )
    save(fig, "vol3-keynes-uk.png")


def keynes_islm() -> None:
    with open(os.path.join(OUT, "model_summary.json"), encoding="utf-8") as fh:
        params = json.load(fh)["parameters"]
    c = params["c"]
    b = params["b"]
    k = params["k"]
    h = params["h_normal"]
    # Calibrated to pass through (Y, r) = (100, 5) with M/P = 40.
    a0 = (1 - c) * 100 + b * 5
    mp = k * 100 - h * 5

    y = np.linspace(96, 104, 200)
    is0 = (a0 - (1 - c) * y) / b
    is1 = (a0 + 2 - (1 - c) * y) / b
    lm0 = (k * y - mp) / h
    lm1 = (k * y - (mp + 2)) / h

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))

    ax = axes[0]
    ax.plot(y, is0, color=NAVY, lw=1.8, label="IS, baseline")
    ax.plot(y, is1, color=NAVY, lw=1.8, ls="--", label="IS, fiscal +2")
    ax.plot(y, lm0, color=RUST, lw=1.8, label="LM, baseline")
    ax.plot(y, lm1, color=RUST, lw=1.8, ls="--", label="LM, money +2")
    ax.scatter([100], [5], color=GRAY, zorder=5, s=28)
    ax.scatter([102.6], [5.65], color=NAVY, zorder=5, s=28)
    ax.scatter([101.3], [4.32], color=RUST, zorder=5, s=28)
    ax.annotate("baseline", xy=(100, 5), xytext=(97.2, 5.9), fontsize=7, color=GRAY,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7))
    ax.annotate("fiscal expansion", xy=(102.6, 5.65), xytext=(101.4, 6.7), fontsize=7,
                color=NAVY, arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.7))
    ax.annotate("monetary expansion", xy=(101.3, 4.32), xytext=(97.4, 3.5), fontsize=7,
                color=RUST, arrowprops=dict(arrowstyle="-", color=RUST, lw=0.7))
    ax.set_xlim(96, 104)
    ax.set_ylim(3.0, 7.4)
    ax.set_xlabel("Output index, 1929 = 100")
    ax.set_ylabel("Interest rate, percent")
    ax.set_title("IS-LM: two shifts from the same state")
    ax.text(96.25, 7.05, "IS0", fontsize=7, color=NAVY, va="top")
    ax.text(103.0, 4.55, "IS1", fontsize=7, color=NAVY)
    ax.text(103.55, 6.05, "LM0", fontsize=7, color=RUST)
    ax.text(103.55, 4.55, "LM1", fontsize=7, color=RUST)
    source(ax, f"Model: c = {c:.2f}, b = {b:.1f}, k = {k:.1f}, h = {h:.1f}, M/P = 40.", y=-0.24)

    ax = axes[1]
    hs = np.linspace(0.5, 10, 400)
    mg = 1.0 / ((1 - c) + b * k / hs)
    ax.plot(hs, mg, color=TEAL, lw=2.0, label="Fiscal multiplier")
    ax.axhline(1 / (1 - c), color=GRAY, lw=0.9, ls=":", label="Simple multiplier")
    ax.scatter([2, 8], [1 / ((1 - c) + b * k / 2), 1 / ((1 - c) + b * k / 8)],
               color=[NAVY, RUST], zorder=5, s=34)
    ax.annotate("normal\nh = 2", xy=(2, 1.299), xytext=(2.7, 1.15), fontsize=7, color=NAVY,
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.7))
    ax.annotate("liquidity trap\nh = 8", xy=(8, 1.717), xytext=(6.2, 1.55), fontsize=7,
                color=RUST, arrowprops=dict(arrowstyle="-", color=RUST, lw=0.7))
    ax.set_xlim(0.5, 10)
    ax.set_ylim(0.6, 2.0)
    ax.set_xlabel("Interest sensitivity of money demand, h")
    ax.set_ylabel("Fiscal multiplier")
    ax.set_title("The multiplier is not a constant")
    ax.legend(loc="lower right", fontsize=7)
    source(ax, f"Model: c = {c:.2f}, b = {b:.1f}, k = {k:.1f}; h varies.", y=-0.24)

    fig.tight_layout()
    save(fig, "vol3-keynes-islm.png")


def main() -> int:
    keynes_uk()
    keynes_islm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
