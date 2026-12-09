#!/usr/bin/env python3
"""Draw the four figures used in chapter four.

All labels are English.  The model panels are deterministic; the empirical
panels read data/serve_summary.csv, data/player_summary.csv and
out/summary.json, all produced by build_dataset.py from the raw MCP files.

Run:
    python3 scripts/vol4/make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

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
    "axes.titlesize": 11,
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


def source(ax, text: str, y: float = -0.18) -> None:
    ax.annotate(text, xy=(0.0, y), xycoords="axes fraction",
                fontsize=6.5, color=GRAY, va="top")


# ---------------------------------------------------------------- model
def pd_matrix() -> None:
    u1 = np.array([[3, 0], [5, 1]])
    u2 = np.array([[3, 5], [0, 1]])
    total = u1 + u2
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(total, cmap="YlOrRd", vmin=0, vmax=6, origin="upper")
    ax.set_xticks([0, 1], ["Cooperate", "Defect"])
    ax.set_yticks([0, 1], ["Cooperate", "Defect"])
    ax.set_xlabel("Player 2")
    ax.set_ylabel("Player 1")
    for i in range(2):
        for j in range(2):
            color = "white" if total[i, j] >= 5 else "#222222"
            dy = -0.16 if (i, j) == (1, 1) else 0.0
            ax.text(j, i + dy, f"({u1[i, j]}, {u2[i, j]})", ha="center",
                    va="center", fontsize=13, color=color)
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, fill=False,
                           edgecolor=NAVY, linewidth=2.6))
    ax.text(1.0, 0.74, "Nash equilibrium", ha="center", va="center",
            fontsize=8.5, color=NAVY, fontweight="bold")
    ax.set_title("Prisoner's dilemma: payoffs (Player 1, Player 2)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Total payoff")
    source(ax, "Payoffs: T = 5, R = 3, P = 1, S = 0. Defect is strictly dominant.")
    save(fig, "vol4-pd-matrix.png")


def pennies_best_response() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("p = probability Player 1 plays Heads")
    ax.set_ylabel("q = probability Player 2 plays Heads")

    # Player 1: match.  q < 1/2 -> T (p=0); q > 1/2 -> H (p=1).
    ax.plot([0, 0.5], [0, 0], color=NAVY, lw=2.2, label="Player 1 best response")
    ax.plot([0.5, 1], [1, 1], color=NAVY, lw=2.2)
    ax.plot([0.5, 0.5], [0, 1], color=NAVY, lw=2.2, ls=":")

    # Player 2: mismatch.  p < 1/2 -> H (q=1); p > 1/2 -> T (q=0).
    ax.plot([0, 0.5], [1, 1], color=RUST, lw=2.2, ls="--",
            label="Player 2 best response")
    ax.plot([0.5, 1], [0, 0], color=RUST, lw=2.2, ls="--")
    ax.plot([0.5, 0.5], [0, 1], color=RUST, lw=2.2, ls="--", alpha=0.55)

    ax.plot(0.5, 0.5, "o", ms=9, mfc="white", mec=GOLD, mew=2.4, zorder=5)
    ax.annotate("mixed equilibrium\n(1/2, 1/2)", xy=(0.5, 0.5), xytext=(0.58, 0.28),
                fontsize=8, color="#333333",
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=1.2))
    ax.text(0.97, 0.97, "(H, H)", ha="right", va="top", fontsize=7.5, color=GRAY)
    ax.text(0.03, 0.97, "(T, H)", ha="left", va="top", fontsize=7.5, color=GRAY)
    ax.text(0.97, 0.03, "(H, T)", ha="right", va="bottom", fontsize=7.5, color=GRAY)
    ax.text(0.03, 0.03, "(T, T)", ha="left", va="bottom", fontsize=7.5, color=GRAY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7.5)
    ax.set_title("Matching pennies: best responses and the fixed point")
    ax.set_aspect("equal")
    source(ax, "Player 1 wins when the choices match; Player 2 wins when they differ.",
           y=-0.24)
    save(fig, "vol4-pennies-br.png")


# ---------------------------------------------------------------- data
def tennis_payoff() -> None:
    s = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
    a = s["matrix"]["attempt_payoff"]
    dirs = ["wide", "body", "T"]
    places = ["FH", "MID", "BH"]
    m = np.array([[a[d][p] for p in places] for d in dirs])
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    im = ax.imshow(m, cmap="YlGnBu", vmin=0.56, vmax=0.67, origin="upper")
    ax.set_xticks(range(3), ["FH", "Middle", "BH"])
    ax.set_yticks(range(3), ["Wide", "Body", "T"])
    ax.set_xlabel("Return placement (relative to the server)")
    ax.set_ylabel("First-serve direction")
    for i in range(3):
        for j in range(3):
            color = "white" if m[i, j] > 0.645 else "#222222"
            ax.text(j, i, f"{100 * m[i, j]:.1f}%", ha="center", va="center",
                    fontsize=11, color=color)
    eq = s["matrix"]["equilibrium"]
    obs = s["matrix"]["observed"]
    note = (
        "Equilibrium: Wide {:.0f}%, Body {:.0f}%, T {:.0f}%\n"
        "Return: FH {:.0f}%, Middle {:.0f}%, BH {:.0f}%\n"
        "Observed: Wide {:.0f}%, Body {:.0f}%, T {:.0f}%"
    ).format(
        100 * eq["server"]["wide"], 100 * eq["server"]["body"],
        100 * eq["server"]["T"], 100 * eq["returner"]["FH"],
        100 * eq["returner"]["MID"], 100 * eq["returner"]["BH"],
        100 * obs["server"]["wide"], 100 * obs["server"]["body"],
        100 * obs["server"]["T"],
    )
    ax.text(0.02, -0.24, note, transform=ax.transAxes, fontsize=7,
            color="#333333", va="top", family="DejaVu Sans")
    ax.set_title("Tennis: probability the server wins, by serve and return")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Server win probability")
    source(ax, "MCP 2020-2026, first-serve attempts with a known return direction.",
           y=-0.38)
    save(fig, "vol4-tennis-payoff.png")


def tennis_evidence() -> None:
    s = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
    d = s["direction"]
    dirs = ["wide", "body", "T"]
    labels = ["Wide", "Body", "T"]
    rates = [d[x]["win_rate"] for x in dirs]
    ses = [d[x]["se"] for x in dirs]
    shares = [d[x]["share"] for x in dirs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(3)
    ax1.errorbar(rates, y, xerr=1.96 * np.array(ses), fmt="o", color=NAVY,
                 ms=7, capsize=3, lw=1.4)
    for i, (r, sh) in enumerate(zip(rates, shares)):
        ax1.text(r + 0.010, i, f"{100 * r:.1f}% won\n{100 * sh:.1f}% used",
                 fontsize=7.2, color=NAVY, va="center")
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_ylim(2.55, -0.55)
    ax1.set_xlim(0.58, 0.695)
    ax1.set_xlabel("Point win probability (first-serve attempts)")
    ax1.set_title("Serve direction: payoff and usage")
    ax1.grid(axis="x", color=LIGHT, lw=0.8)
    ax1.set_axisbelow(True)

    players = pd.read_csv(os.path.join(DATA, "player_summary.csv"))
    regret = 100 * players["regret"].to_numpy()
    ax2.hist(regret, bins=np.arange(0, 7.5, 0.5), color=TEAL, alpha=0.85,
             edgecolor="white")
    med = float(np.median(regret))
    ax2.axvline(med, color=RUST, lw=1.6, ls="--")
    ax2.text(med + 0.28, ax2.get_ylim()[1] * 0.86, f"median {med:.2f} pp",
             fontsize=7.5, color=RUST)
    ax2.set_xlabel("Regret of the observed mix (percentage points)")
    ax2.set_ylabel("Players")
    ax2.set_title("Player-level regret, at least 800 attempts")
    source(ax1, "MCP 2020-2026. Whiskers: 95% normal-approximation interval.",
           y=-0.22)
    fig.tight_layout()
    save(fig, "vol4-tennis-evidence.png")


def main() -> int:
    pd_matrix()
    pennies_best_response()
    tennis_payoff()
    tennis_evidence()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
