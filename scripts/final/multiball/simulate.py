"""100-ball counterfactual for docs/final/multiball.

The model is deliberately small.  One hundred cinema firms sit on a ring.
Each firm's state is an attendance index (2020 = 100).  A policy ball carries
two things in one integer: the intervention mask (low 16 bits) and the period
(high bits).  Every tick, the human sets the policy ball; all cinemas update
synchronously against the previous snapshot.

Factual run: mask = 0.
Counterfactual: the same initial states, same seasonal targets, but ten firms
receive a permanent 35% capacity cut starting in 2022.  The ten firms are
chosen by a fixed rule (i % 10 == 0), not by random draw.

The seasonal target is the observed national box-office index (2020 = 100),
repeated for four quarterly ticks inside each year.  The model is calibrated
to the annual observations; the counterfactual paths are model output, not
observations.  See docs/final/multiball/index.md.

Run from the repository root:
    python3 scripts/final/multiball/simulate.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from lit_operator.interact import Action, Ball, Table  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

BOX = [204.17, 472.58, 300.67, 549.15, 425.02, 518.32]
INDEX = [round(v / BOX[0] * 100, 1) for v in BOX]
TARGET = [v for v in INDEX for _ in range(4)]  # four quarterly ticks per year
N = 100
INTERVENED = [i for i in range(N) if i % 10 == 0]


def cinema_step(i: int):
    def step(state: int, incoming: Action | None, world: dict[str, int]) -> int:
        policy = world["policy"]
        period = (policy >> 16) & 0xFF
        mask = policy & 0xFFFF
        target = TARGET[min(period, len(TARGET) - 1)]
        neighbours = [world[f"C{(i + d) % N:03d}"] for d in (-2, -1, 1, 2)]
        base = 0.45 * state + 0.20 * (sum(neighbours) / len(neighbours)) + 0.35 * target
        if (mask & 1) and i % 10 == 0:
            base *= 0.65
        return max(0, min(300, round(base)))

    return step


def policy_step(state: int, incoming: Action | None, world: dict[str, int]) -> int:
    if incoming is not None and incoming.kind == "set_policy":
        return incoming.value
    return state


def build(mask: int) -> Table:
    balls = [Ball("policy", 0, policy_step)]
    for i in range(N):
        balls.append(Ball(f"C{i:03d}", 70 + (i * 37) % 61, cinema_step(i)))
    return Table(balls)


def run(mask: int):
    table = build(mask)
    history = []
    for period in range(len(TARGET)):
        mask_now = mask if period >= 7 else 0  # set in 2021Q4; first read in 2022Q1
        action = Action("human", "policy", "set_policy", (period << 16) | mask_now)
        obs = table.step(action)
        history.append([obs[f"C{i:03d}"]["state"] for i in range(N)])
    return history


def main() -> None:
    factual = run(0)
    counter = run(1)

    with (DATA / "multiball.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["period", "kind", "firm", "attendance_index"])
        for kind, history in [("factual", factual), ("counterfactual", counter)]:
            for period, states in enumerate(history):
                for i, value in enumerate(states):
                    writer.writerow([period, kind, i, value])

    for name, history in [("factual", factual), ("counterfactual", counter)]:
        means = [sum(row) / N for row in history]
        print(name, [round(means[p], 1) for p in [3, 7, 11, 15, 19, 23]])

    obs = [INDEX[y] for y in range(6)]
    print("observed index", obs)
    print("intervened firms", INTERVENED)


if __name__ == "__main__":
    main()
