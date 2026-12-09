"""Shared plotting helpers for the final chapter."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "docs" / "public"
PUBLIC.mkdir(parents=True, exist_ok=True)

NAVY = "#1f3a5f"
RED = "#b23a48"
GOLD = "#c9a227"
GRAY = "#8a8f98"
LIGHT = "#d9dde2"
GREEN = "#3f6b52"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e3e6ea",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "figure.dpi": 160,
    }
)


def style(ax, title: str, ylabel: str = "", xlabel: str = "") -> None:
    ax.set_title(title, loc="left", color="#222222", pad=8)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#333333")


def save(fig, name: str) -> Path:
    out = PUBLIC / name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)
    return out
