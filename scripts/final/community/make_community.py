"""Figures for docs/final/community.

Outputs:
    docs/public/final-community-lines.png
    docs/public/final-community-clusters.png
    docs/public/final-community-cluster-lines.png

The baseline is a calibrated model, not an observed participation series.
Only the community totals in the chapter's data table are observations.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, LIGHT, NAVY, RED, save, style
from simulate_community import build_network

HERE = Path(__file__).resolve().parent
base = HERE.parent / "data"
COMMUNITIES = [("US", "US: Census Tract 109.01"), ("CN", "China: Jinhaiyuan Community")]
BRANCHES = [
    ("baseline", "Baseline (model)", "#222222"),
    ("information", "Information to 10%", NAVY),
    ("subsidy", "Subsidy to poorest 20%", GOLD),
    ("enforcement", "Stronger enforcement", RED),
]
CLUSTER_COLORS = {
    "全程参与": NAVY,
    "稳定参与": "#4b6f9b",
    "中途加入": "#6b8fb5",
    "观望或中途退出": GOLD,
    "全程不参与": GRAY,
}
CLUSTER_EN = {
    "全程参与": "Full participation",
    "稳定参与": "Stable participation",
    "中途加入": "Join mid-way",
    "观望或中途退出": "Wait or exit",
    "全程不参与": "Never participate",
}

paths = list(csv.DictReader((base / "community_paths.csv").open(encoding="utf-8")))
clusters = list(csv.DictReader((base / "community_clusters.csv").open(encoding="utf-8")))
cluster_paths = list(csv.DictReader((base / "community_cluster_paths.csv").open(encoding="utf-8")))
summary = list(csv.DictReader((base / "community_cluster_summary.csv").open(encoding="utf-8")))


def branch_stats(community: str, branch: str):
    rows = [r for r in paths if r["community"] == community and r["branch"] == branch]
    ticks = sorted({int(r["tick"]) for r in rows})
    mean, lo, hi = [], [], []
    for tick in ticks:
        vals = [float(r["participation_rate"]) for r in rows if int(r["tick"]) == tick]
        mean.append(np.mean(vals))
        lo.append(np.min(vals))
        hi.append(np.max(vals))
    return ticks, np.array(mean), np.array(lo), np.array(hi)


fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
for ax, (community, title) in zip(axes, COMMUNITIES):
    for branch, label, colour in BRANCHES:
        ticks, mean, lo, hi = branch_stats(community, branch)
        if branch != "baseline":
            ax.fill_between(ticks, lo, hi, color=colour, alpha=0.12, linewidth=0)
        ax.plot(ticks, mean, color=colour, lw=2.0 if branch == "baseline" else 1.5, label=label)
    ax.axhline(0.5, color=GRAY, lw=0.8, ls=":")
    ax.text(0.2, 0.515, "public-good threshold", fontsize=7.2, color=GRAY)
    ax.set_xticks([3, 7, 11, 15, 19, 23])
    ax.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025"])
    ax.set_ylim(0, 1)
    style(ax, title, "participation rate")
    ax.legend(loc="lower right", fontsize=6.6)
fig.suptitle("Neighbourhood watch: baseline and three softmax counterfactuals", x=0.02, ha="left", fontsize=12.2, color="#222222")
fig.text(0.02, -0.04, "Model output, not observations. Baseline is calibrated to the community totals; bands are min-max over six deterministic intervention variants.", fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-community-lines.png")


fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
for ax, (community, title) in zip(axes, COMMUNITIES):
    n = 8192
    neighbours, positions = build_network(community, n)
    cluster_map = {int(r["resident"]): r["cluster_name"] for r in clusters if r["community"] == community}
    labels = [cluster_map[i] for i in range(n)]
    colors = [CLUSTER_COLORS[label] for label in labels]
    ax.scatter(positions[:, 0], positions[:, 1], c=colors, s=2.0, alpha=0.75, linewidths=0)
    segments = []
    for i in range(0, n, 17):
        for j in neighbours[i]:
            segments.append([positions[i], positions[j]])
    ax.add_collection(LineCollection(segments, colors="#cfd5dc", linewidths=0.25, alpha=0.35))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    style(ax, title)
    counts = {label: labels.count(label) for label in set(labels)}
    handles = [Patch(color=CLUSTER_COLORS[label], label=f"{CLUSTER_EN[label]} (n={counts[label]})") for label in CLUSTER_COLORS if label in counts]
    ax.legend(handles=handles, loc="upper right", fontsize=6.4, frameon=True, framealpha=0.85)
fig.suptitle("Decision clusters on the community network", x=0.02, ha="left", fontsize=12.2, color="#222222")
fig.text(0.02, -0.04, "Nodes are adult residents; edges are a subsample of the model network. Colours are the five trajectory clusters; the US is a grid plus long ties, China is building clusters.", fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-community-clusters.png")


fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
for ax, (community, title) in zip(axes, COMMUNITIES):
    baseline = [r for r in paths if r["community"] == community and r["branch"] == "baseline"]
    ticks = [int(r["tick"]) for r in baseline]
    total = [float(r["participation_rate"]) for r in baseline]
    ax.plot(ticks, total, color="#222222", lw=2.4, label="Total participation")
    labels = []
    for label in CLUSTER_COLORS:
        rows = [r for r in cluster_paths if r["community"] == community and r["cluster_name"] == label]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: int(r["tick"]))
        ys = [float(r["participation_rate"]) for r in rows]
        size = rows[0]["size"]
        ax.plot([int(r["tick"]) for r in rows], ys, color=CLUSTER_COLORS[label], lw=1.3, label=f"{CLUSTER_EN[label]} (n={size})")
        labels.append(label)
    ax.set_xticks([3, 7, 11, 15, 19, 23])
    ax.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025"])
    ax.set_ylim(0, 1)
    style(ax, title, "participation rate")
    ax.legend(loc="lower right", fontsize=6.4)
fig.suptitle("Which cluster turns: total and cluster participation", x=0.02, ha="left", fontsize=12.2, color="#222222")
fig.text(0.02, -0.04, "Baseline model. Clusters are k-means groups of individual 0/1 trajectories; cluster rates are within-cluster means. No observed participation series exists.", fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-community-cluster-lines.png")

for row in summary:
    print(row)
