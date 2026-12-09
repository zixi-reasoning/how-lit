#!/usr/bin/env python3
"""Complete 8,192-ball connectivity and a one-step peer-shock example."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

from capital_cycle import INPUT_COST, NAVY, GOLD, RED, ROOT, State, ball_step, pack, unpack
from capital_group import N, allocate
from lit_operator.interact import Action, Ball, Table

PUBLIC = ROOT / "docs" / "public"
DISPLAY_N = 64


@dataclass(frozen=True)
class DenseResult:
    produced: int
    sold: int
    affected_peers: int
    peer_signal: tuple[int, ...]
    planned: tuple[int, ...]
    states: tuple[State, ...]


def adjacency(n: int = N) -> np.ndarray:
    """An explicit dense 0/1 adjacency matrix, excluding self-links."""
    if n < 1:
        raise ValueError("number of nodes must be positive")
    result = np.ones((n, n), dtype=np.uint8)
    np.fill_diagonal(result, 0)
    return result


def equilibrium_response(n: int = N) -> np.ndarray:
    """Each column is the output response to one firm's unit debt shock."""
    return -adjacency(n).astype(np.int8)


def peer_sums(values: np.ndarray) -> np.ndarray:
    """Exactly compute (ones - identity) @ values without storing the matrix."""
    values = np.asarray(values, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    return values.sum(dtype=np.int64) - values


def complete_link_segments(positions: np.ndarray) -> np.ndarray:
    """One segment for each undirected pair of displayed nodes."""
    return np.asarray([
        (positions[i], positions[j])
        for i in range(len(positions))
        for j in range(i + 1, len(positions))
    ]).reshape(-1, 2, 2)


def simulate_peer_shock(
    shocked: bool,
    n: int = N,
    shock_node: int = 0,
    extra_shocks: tuple[int, ...] = (),
    risk_drop: int = 1,
) -> DenseResult:
    """One tick from the stationary economic state with a prescribed risk rule."""
    if n < 2:
        raise ValueError("at least two nodes are required")
    if risk_drop not in (0, 1, 2):
        raise ValueError("risk drop must be 0, 1, or 2")
    selected = {shock_node, *extra_shocks} if shocked else set()
    if any(not 0 <= i < n for i in selected):
        raise ValueError("shock node outside the network")
    initial = [State(12, 4, 0, int(i in selected)) for i in range(n)]
    debt = np.array([state.debt for state in initial], dtype=np.int64)
    signal = peer_sums(debt)
    planned = np.where(signal > 0, 2 - risk_drop, 2)
    supplies = [
        min(state.capacity, state.cash // INPUT_COST, int(planned[i]))
        for i, state in enumerate(initial)
    ]
    sales = allocate(supplies, 2 * n)

    def firm_step(i: int):
        def step(word: int, _incoming: Action | None, world: dict) -> int:
            value = (sales[i] << 16) | int(planned[i])
            word = ball_step(
                word, Action("human", f"firm{i}", "produce_limit", value), world
            )
            return ball_step(word, Action("human", f"firm{i}", "distribute", 2), world)

        return step

    balls = [Ball(f"firm{i}", pack(initial[i]), firm_step(i)) for i in range(n)]
    balls.append(Ball("clock", 0, lambda word, action, world: word + 1))
    table = Table(balls)
    table.step(Action("human", "clock", "advance"))
    states = tuple(unpack(table.balls[f"firm{i}"].state) for i in range(n))
    return DenseResult(
        produced=sum(supplies),
        sold=sum(sales),
        affected_peers=int(np.count_nonzero(signal)),
        peer_signal=tuple(int(x) for x in signal),
        planned=tuple(int(x) for x in planned),
        states=states,
    )


def make_figure(matrix: np.ndarray, shock: DenseResult) -> None:
    side = isqrt(DISPLAY_N - 1) + 1
    ids = np.arange(DISPLAY_N)
    positions = np.column_stack((ids % side, ids // side)).astype(float)
    segments = complete_link_segments(positions)
    assert len(segments) == DISPLAY_N * (DISPLAY_N - 1) // 2

    preview = matrix[:DISPLAY_N, :DISPLAY_N]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.6), dpi=160)
    left, mid, right = axes

    left.add_collection(
        LineCollection(segments, colors="#426484", linewidths=0.28, alpha=0.18)
    )
    left.scatter(positions[:, 0], positions[:, 1], s=25, color=NAVY, zorder=2, linewidths=0)
    left.set_title("A. 64 fully connected nodes", loc="left", fontsize=12)
    left.text(0.5, -0.08, "All 2,016 undirected links shown",
              transform=left.transAxes, ha="center", fontsize=9, color="#555555")

    mid.imshow(preview, cmap=ListedColormap(["#ffffff", NAVY]),
               interpolation="nearest", extent=(0, DISPLAY_N, DISPLAY_N, 0))
    mid.set_title("B. 64 x 64 adjacency", loc="left", fontsize=12)
    mid.set_xlabel("Source node")
    mid.set_ylabel("Target node")
    mid.set_xticks([0.5, 31.5, 63.5], ["1", "32", "64"])
    mid.set_yticks([0.5, 31.5, 63.5], ["1", "32", "64"])
    mid.set_xticks(np.arange(DISPLAY_N + 1), minor=True)
    mid.set_yticks(np.arange(DISPLAY_N + 1), minor=True)
    mid.grid(which="minor", color="white", linewidth=0.2)
    mid.tick_params(which="minor", bottom=False, left=False)
    mid.text(0.5, -0.17, "Dark: connected   |   White: self-link excluded",
             transform=mid.transAxes, ha="center", fontsize=9, color="#555555")

    peer_signal = np.asarray(shock.peer_signal[:DISPLAY_N])
    affected = peer_signal > 0
    right.scatter(positions[affected, 0], positions[affected, 1],
                  s=25, color=RED, linewidths=0)
    right.scatter(positions[~affected, 0], positions[~affected, 1],
                  s=55, color=GOLD, edgecolors="white", linewidths=0.4, zorder=3)
    right.set_title("C. One debt shock, one tick", loc="left", fontsize=12)
    right.text(0.5, -0.08, f"{np.count_nonzero(affected)} of 63 shown peers receive the signal",
               transform=right.transAxes, ha="center", fontsize=9, color="#555555")

    for ax in (left, right):
        ax.set_aspect("equal")
        ax.set_xlim(-1, side)
        ax.set_ylim(side, -1)
        ax.axis("off")
    fig.suptitle("64-node view of the 8,192-ball system", fontsize=15)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94), w_pad=2.0)
    fig.savefig(PUBLIC / "final-capital-dense-network.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_geometry_figure() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    bars = left.bar([0, 1], [N - 1, 1], color=[RED, NAVY], width=0.52)
    left.set_yscale("log")
    left.set_ylim(0.5, 50000)
    left.set_xticks([0, 1], ["Collective mode", "Difference modes"])
    left.set_ylabel("Absolute eigenvalue (log scale)")
    left.set_title("A. One-shock response matrix", loc="left")
    left.text(bars[0].get_x() + bars[0].get_width() / 2, N - 1,
              "-8,191 (1 mode)", ha="center", va="bottom", fontsize=10)
    left.text(bars[1].get_x() + bars[1].get_width() / 2, 1,
              "+1 (8,191 modes)", ha="center", va="bottom", fontsize=10)
    left.grid(axis="y", color="#e3e6ea", lw=0.7)
    left.set_axisbelow(True)
    left.spines["top"].set_visible(False)
    left.spines["right"].set_visible(False)

    # Any three columns form an equilateral triangle; the full simplex has
    # N vertices and N-1 dimensions, not two dimensions.
    triangle = np.array([[0, 0], [np.sqrt(2), 0], [np.sqrt(2) / 2, np.sqrt(1.5)]])
    closed = np.vstack((triangle, triangle[0]))
    right.plot(closed[:, 0], closed[:, 1], color="#738daa", linewidth=1.5)
    right.scatter(triangle[:, 0], triangle[:, 1], s=90, color=GOLD, zorder=3)
    for (x, y), label in zip(triangle, ("j", "k", "l")):
        right.text(x, y + 0.08, label, ha="center", va="bottom", fontsize=11, color=NAVY)
    right.text(np.sqrt(2) / 2, -0.12, "distance = sqrt(2)", ha="center", fontsize=10)
    right.text(np.sqrt(2) / 2, -0.32, "Any 3 columns; distances preserved",
               ha="center", fontsize=9, color="#555555")
    right.text(np.sqrt(2) / 2, -0.44, "Full simplex: 8,192 vertices in 8,191 dimensions",
               ha="center", fontsize=9, color="#555555")
    right.set_xlim(-0.25, np.sqrt(2) + 0.25)
    right.set_ylim(-0.52, np.sqrt(1.5) + 0.25)
    right.set_aspect("equal")
    right.axis("off")
    right.set_title("B. Geometry of centered columns", loc="left")
    fig.suptitle("Geometry at the illustrative equilibrium", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(PUBLIC / "final-capital-equilibrium-geometry.png",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    matrix = adjacency()
    baseline = simulate_peer_shock(False)
    shock = simulate_peer_shock(True)
    make_figure(matrix, shock)
    make_geometry_figure()
    print(f"matrix={matrix.shape}, directed edges={int(matrix.sum())}")
    print(f"baseline produced={baseline.produced}, sold={baseline.sold}")
    print(f"shock produced={shock.produced}, sold={shock.sold}, affected peers={shock.affected_peers}")
    print(f"one-step production difference={shock.produced - baseline.produced}")


if __name__ == "__main__":
    main()
