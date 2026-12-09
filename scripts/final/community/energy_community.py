"""Energy landscape for docs/final/community.

The landscape is built from 1,200 deterministic parameter points, not from
1,200 random draws and not from 1,200 full 8,192-ball runs.  Each point is a
mean-field fixed point of the same softmax utilities used in the full model:
initial participation p0, mean trust tau, temperature T, intervention type and
community configuration are scanned; the fixed point gives (p, tau), and the
energy is the negative of average utility minus a coordination cost.

Energy is a model quantity, not physical energy.  The surface is an RBF fit to
the sampled points; the paths are the full 8,192-ball baseline and branch means.

Run from the repository root:
    python3 scripts/final/community/energy_community.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def softmax(u, T):
    m = max(u)
    ex = [math.exp((x - m) / T) for x in u]
    s = sum(ex)
    return [e / s for e in ex]


def energy(p, tau):
    """Model energy: public-good benefit minus participation and coordination.

    The public good ramps linearly to the 50% threshold; coordination cost is
    highest when the community is split; a fixed organising cost appears once
    anyone tries to organise; trust tilts the high-participation basin.
    """
    benefit = 40.0 * min(p / 0.50, 1.0)
    participation = 8.0 * p
    coordination = 80.0 * p * p * (1 - p) * (1 - p)
    fixed = 12.0 if p > 0.02 else 0.0
    trust_tilt = -1.0 * (tau - 50) * p
    return -benefit + participation + coordination + fixed + trust_tilt


def fixed_point(p0, tau, T, intervention, community):
    shares = (0.1028, 0.2776, 0.6196) if community == "US" else (0.30, 0.45, 0.25)
    cost = (20, 10, 4) if community == "US" else (11, 6, 2)
    p = p0
    for _ in range(80):
        pg = 1.0 if p >= 0.50 else 0.0
        new = 0.0
        for income, share in enumerate(shares):
            trust = clamp(tau + (3.0 if intervention == "information" else 0.0))
            enforce = 6.0 if intervention == "enforcement" else 0.0
            my_cost = cost[income]
            if intervention == "subsidy" and income == 0:
                my_cost = max(0, my_cost - 12)
            will = 25 + 8 * income
            u_part = will + 0.30 * (trust - 50) + 25 * p - my_cost + 4 * pg + enforce
            u_not = 45 + 0.10 * (trust - 50) + 5 * p + 4 * pg - 0.5 * enforce
            u_obs = 47 + 0.12 * (trust - 50) + 8 * p + 4 * pg
            probs = softmax([u_not, u_part, u_obs], T)
            new += share * probs[1]
        if abs(new - p) < 1e-5:
            p = new
            break
        p = 0.6 * p + 0.4 * new
    return p


def rbf_fit(points, values, gamma=8.0, ridge=1e-3):
    x = np.column_stack([points[:, 0], (points[:, 1] - 30) / 40])
    k = np.exp(-gamma * ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    weights = np.linalg.solve(k + ridge * np.eye(len(x)), values)
    return x, weights


def rbf_predict(x, weights, grid):
    g = np.column_stack([grid[0].ravel(), (grid[1].ravel() - 30) / 40])
    k = np.exp(-8.0 * ((g[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    return (k @ weights).reshape(grid[0].shape)


def main() -> None:
    rows = []
    for community in ["US", "CN"]:
        for tau in [30, 38, 46, 54, 62, 70]:
            for T in [4, 5, 6, 8, 10]:
                for intervention in ["baseline", "information", "subsidy", "enforcement"]:
                    for p0 in [0.1, 0.3, 0.5, 0.7, 0.9]:
                        p = fixed_point(p0, tau, T, intervention, community)
                        rows.append((community, tau, T, intervention, p0, p, energy(p, tau)))

    arr = np.array([[r[5], r[1], r[6]] for r in rows])
    x, weights = rbf_fit(arr[:, :2], arr[:, 2])
    pg = np.linspace(0.0, 1.0, 90)
    tg = np.linspace(30, 70, 90)
    P, Tg = np.meshgrid(pg, tg)
    Z = rbf_predict(x, weights, (P, Tg))

    paths = list(csv.DictReader((DATA / "community_paths.csv").open(encoding="utf-8")))

    fig = plt.figure(figsize=(11.6, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.set_proj_type("ortho")
    surf = ax.plot_surface(P, Tg, Z, cmap="viridis", alpha=0.8, linewidth=0, antialiased=True)
    ax.contour(P, Tg, Z, zdir="z", offset=float(Z.min()) - 1, cmap="viridis", linewidths=0.7)
    ax.scatter(arr[:, 0], arr[:, 1], arr[:, 2], s=2, color="#222222", alpha=0.25, depthshade=False)
    for community, colour, dash in [("US", NAVY, "-"), ("CN", RED, "--")]:
        for branch, label in [("baseline", "baseline"), ("information", "information"), ("subsidy", "subsidy"), ("enforcement", "enforcement")]:
            sub = [r for r in paths if r["community"] == community and r["branch"] == branch]
            ticks = sorted({int(r["tick"]) for r in sub})
            pp = []
            tt = []
            for tick in ticks:
                vals = [r for r in sub if int(r["tick"]) == tick]
                pp.append(np.mean([float(r["participation_rate"]) for r in vals]))
                tt.append(np.mean([float(r["mean_trust"]) for r in vals]))
            zz = [energy(p, t) + 0.4 for p, t in zip(pp, tt)]
            ax.plot(pp, tt, zz, color=colour, lw=1.2, ls=dash, alpha=0.9)
    ax.set_xlabel("participation rate")
    ax.set_ylabel("mean trust")
    ax.set_zlabel("energy")
    ax.view_init(elev=28, azim=-58)
    ax.set_title("A. Energy surface (RBF fit)", loc="left", fontsize=10)
    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.08)

    ax2 = fig.add_subplot(1, 2, 2)
    contour = ax2.contourf(P, Tg, Z, levels=22, cmap="viridis", alpha=0.85)
    ax2.contour(P, Tg, Z, levels=10, colors="white", linewidths=0.4, alpha=0.7)
    ax2.scatter(arr[:, 0], arr[:, 1], s=2, color="#222222", alpha=0.18)
    for community, colour, dash in [("US", NAVY, "-"), ("CN", RED, "--")]:
        for branch in ["baseline", "information", "subsidy", "enforcement"]:
            sub = [r for r in paths if r["community"] == community and r["branch"] == branch]
            ticks = sorted({int(r["tick"]) for r in sub})
            pp, tt = [], []
            for tick in ticks:
                vals = [r for r in sub if int(r["tick"]) == tick]
                pp.append(np.mean([float(r["participation_rate"]) for r in vals]))
                tt.append(np.mean([float(r["mean_trust"]) for r in vals]))
            ax2.plot(pp, tt, color=colour, lw=1.2, ls=dash, alpha=0.9)
    ax2.set_xlabel("participation rate")
    ax2.set_ylabel("mean trust")
    style(ax2, "B. Contours, samples and branch paths")
    fig.colorbar(contour, ax=ax2, shrink=0.8, pad=0.02, label="energy")

    fig.suptitle("Community energy landscape: 1,200 parameter points", x=0.02, ha="left", fontsize=12.2, color="#222222")
    fig.text(0.02, -0.04, "Points are mean-field fixed points from a deterministic parameter scan; surface is an RBF fit; paths are the 8,192-ball model. This is not physical energy and not an observation.", fontsize=7.0, color=GRAY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    save(fig, "final-community-energy.png")

    with (DATA / "community_energy_points.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["community", "trust", "temperature", "intervention", "initial_p", "p", "energy"])
        writer.writerows(rows)
    print("wrote", len(rows), "points")


if __name__ == "__main__":
    main()
