"""Cluster baseline participation trajectories for docs/final/community.

Features per resident: overall participation rate, first participation tick,
last-six-tick participation rate, number of switches, and participation rate
in the middle eight ticks.  Standardise, then deterministic k-means (k=5).
No random seed and no heavy dependency beyond numpy.

Run from the repository root:
    python3 scripts/final/community/cluster_community.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
TICKS = 24
K = 5


def features(group: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    residents = sorted(group.resident.unique())
    rows = []
    for resident in residents:
        seq = group[group.resident == resident].sort_values("tick").participated.to_numpy()
        rate = seq.mean()
        first = int(np.argmax(seq)) if seq.any() else TICKS
        last6 = seq[-6:].mean()
        switches = int(np.sum(seq[1:] != seq[:-1]))
        middle = seq[8:16].mean()
        rows.append([rate, first / TICKS, last6, switches / 6.0, middle])
    return np.asarray(rows, dtype=float), residents


def kmeans(x: np.ndarray, k: int, iterations: int = 80):
    order = np.argsort(x[:, 0])
    idx = np.linspace(0, len(x) - 1, k).astype(int)
    centroids = x[order[idx]].copy()
    labels = np.zeros(len(x), dtype=int)
    for _ in range(iterations):
        distances = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = x[labels == c]
            if len(members):
                centroids[c] = members.mean(axis=0)
    return labels


def label_clusters(x: np.ndarray, labels: np.ndarray):
    stats = []
    for c in range(K):
        members = x[labels == c]
        stats.append(
            {
                "cluster": c,
                "n": len(members),
                "rate": members[:, 0].mean(),
                "first": members[:, 1].mean(),
                "last6": members[:, 2].mean(),
                "switches": members[:, 3].mean(),
            }
        )
    order = sorted(stats, key=lambda d: d["rate"])
    labels = ["全程不参与", "观望或中途退出", "中途加入", "稳定参与", "全程参与"]
    names = {d["cluster"]: labels[i] for i, d in enumerate(order)}
    return names, stats


def main() -> None:
    df = pd.read_csv(DATA / "community_baseline_trajectories.csv")
    cluster_rows = []
    path_rows = []
    summary_rows = []
    for community in ["US", "CN"]:
        group = df[df.community == community]
        x, residents = features(group)
        weights = np.array([0.5, 2.0, 2.0, 2.0, 0.5])
        xw = x * weights
        mean = xw.mean(axis=0)
        std = xw.std(axis=0)
        std[std == 0] = 1
        labels = kmeans((xw - mean) / std, K)
        names, stats = label_clusters(x, labels)
        for resident, label in zip(residents, labels):
            cluster_rows.append([community, resident, int(label), names[int(label)]])
        for d in stats:
            summary_rows.append(
                [
                    community,
                    names[d["cluster"]],
                    d["n"],
                    round(d["rate"], 3),
                    round(d["first"], 3),
                    round(d["last6"], 3),
                    round(d["switches"], 3),
                ]
            )
        for name in names.values():
            members = [r for r, lab in zip(residents, labels) if names[int(lab)] == name]
            for tick in range(TICKS):
                values = group[(group.tick == tick) & (group.resident.isin(members))].participated
                path_rows.append([community, name, tick, len(members), round(values.mean(), 4)])
        print(community, summary_rows[-K:])

    with (DATA / "community_clusters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["community", "resident", "cluster", "cluster_name"])
        writer.writerows(cluster_rows)
    with (DATA / "community_cluster_paths.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["community", "cluster_name", "tick", "size", "participation_rate"])
        writer.writerows(path_rows)
    with (DATA / "community_cluster_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["community", "cluster_name", "size", "mean_rate", "mean_first", "mean_last6", "mean_switches"])
        writer.writerows(summary_rows)
    print("wrote cluster files")


if __name__ == "__main__":
    main()
