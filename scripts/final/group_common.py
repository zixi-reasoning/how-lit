"""Shared 8192-ball group-decision engine for the six topic pages.

Every model has 8192 balls.  A ball is a resident, a firm, a worker, an
investor, a family or a voter.  The action set has three or four alternatives;
the choice probabilities are softmax over the action utilities.  The realised
action is drawn from a fixed low-discrepancy integer sequence, so the model is
deterministic and reproducible.

State packing:
    bits 0-1    type / income / party / age / cash-flow tier
    bits 2-8    first continuous state (0-100)
    bits 9-15   second continuous state (0-100)
    bits 16-17  action (0-3)

The six topic-specific scripts in scripts/final/<topic>/group.py call
run_topic("<topic>") and write data/group_<topic>.csv plus
docs/public/final-<topic>-group.png.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lit_operator.interact import Action, Ball, Table  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(parents=True, exist_ok=True)
PUBLIC = ROOT / "docs" / "public"
PUBLIC.mkdir(parents=True, exist_ok=True)

N = 8192
TICKS = 24


def pack(a: int, b: int, c: int, action: int) -> int:
    return (a & 3) | ((b & 127) << 2) | ((c & 127) << 9) | ((action & 3) << 16)


def unpack(state: int):
    return state & 3, (state >> 2) & 127, (state >> 9) & 127, (state >> 16) & 3


def clamp(value: float, lo: int = 0, hi: int = 100) -> int:
    return int(max(lo, min(hi, round(value))))


def draw(i: int, tick: int) -> float:
    x = (i * 2654435761 + tick * 2246822519) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return (x % 100000) / 100000.0


def softmax(utilities, temperature):
    m = max(utilities)
    ex = [math.exp((u - m) / temperature) for u in utilities]
    total = sum(ex)
    return [v / total for v in ex]


def choose(i, tick, utilities, temperature):
    probabilities = softmax(utilities, temperature)
    r = draw(i, tick)
    cumulative = 0.0
    for action, probability in enumerate(probabilities):
        cumulative += probability
        if r <= cumulative:
            return action
    return len(probabilities) - 1


def neighbours_for(topic: str, n: int):
    if topic == "media":
        half = n // 2
        out = []
        for i in range(n):
            party = i % 2
            same = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n and j % 2 == party]
            cross = (i + half) % n
            out.append(tuple(same + [cross]))
        return out
    out = []
    for i in range(n):
        cand = [i - 2, i - 1, i + 1, i + 2, (i + 37) % n, (i + 101) % n]
        out.append(tuple(j for j in cand if 0 <= j < n and j != i))
    return out


def one_hot(action, k):
    return [1.0 if action == a else 0.0 for a in range(k)]


def initial(topic: str, i: int, n: int, branch: bool):
    # Type: deterministic distribution.
    if topic == "film":
        a = 0 if i < n * 0.35 else (1 if i < n * 0.70 else 2)
        b = 35 + 15 * a + (i * 13) % 21
        c = 40 + (i * 7) % 31
    elif topic == "ai":
        a = 0 if i < n * 0.70 else (1 if i < n * 0.90 else 2)
        b = 30 + 10 * a + (i * 11) % 21
        c = 25 + (i * 17) % 31
    elif topic == "jobs":
        a = 0 if i < n * 0.35 else (1 if i < n * 0.75 else 2)
        b = 35 + 10 * a + (i * 7) % 21
        c = (i * 13) % 61
    elif topic == "tech":
        a = 0 if i < n * 0.40 else (1 if i < n * 0.80 else 2)
        b = 40 + 10 * a + (i * 11) % 21
        c = 20 + (i * 17) % 21
    elif topic == "education":
        a = (i * 37) % 101
        b = (i * 53) % 101
        c = (i * 29) % 101
    else:  # media
        a = i % 2
        b = 30 + 10 * a + (i * 13) % 31
        c = 40 + (i * 7) % 31
    return pack(a, b, c, 0)


def config(topic: str):
    if topic == "film":
        return {
            "actions": 3,
            "temperature": 12.0,
            "target": lambda action: action == 0,
            "ylabel": "share choosing cinema",
            "utilities": lambda a, b, c, shares, tick, cf: [
                60 + 0.35 * b + 0.20 * c - (36 if cf else 40) * 1.1 + 10 * shares[0] + (8 if tick % 4 == 0 else 0),
                45 + 0.25 * (100 - b) + 0.15 * c,
                40 + 0.10 * (100 - b),
            ],
            "transition": lambda a, b, c, action, shares, tick, cf: (
                a,
                clamp(b + (5 if action == 0 else -1) + 4 * (shares[0] - 0.5)),
                clamp(c + (6 if action == 0 else -3) + 2 * (shares[0] - 0.5)),
            ),
            "branch": "ticket price -10%",
        }
    if topic == "ai":
        return {
            "actions": 3,
            "temperature": 20.0,
            "target": lambda action: action == 0,
            "ylabel": "share adopting AI",
            "utilities": lambda a, b, c, shares, tick, cf: [
                42 + 0.30 * b + 0.20 * c + 15 * shares[0] - (8 - 3 * a) + (12 if cf and a == 0 else 0),
                47 + 0.20 * b,
                40 + 0.10 * (100 - b),
            ],
            "transition": lambda a, b, c, action, shares, tick, cf: (
                a,
                clamp(b + (6 if action == 0 else -1) + 5 * (shares[0] - 0.4)),
                clamp(c + (5 if action == 0 else -2) + 3 * (shares[0] - 0.4)),
            ),
            "branch": "compute subsidy to 10% of small firms",
        }
    if topic == "jobs":
        return {
            "actions": 3,
            "temperature": 18.0,
            "target": lambda action: action == 0,
            "ylabel": "share employed or searching",
            "utilities": lambda a, b, c, shares, tick, cf: [
                45 + 0.30 * b - 0.25 * c + 12 * shares[0],
                40 + 0.20 * b + (18 if cf and c > 50 else 0),
                35 + 0.10 * (100 - b) + 0.2 * c,
            ],
            "transition": lambda a, b, c, action, shares, tick, cf: (
                a,
                clamp(b + (4 if action in (0, 1) else -2) + 3 * (shares[0] - 0.4)),
                clamp(c + (3 if action == 1 else -4) + 2 * (shares[0] - 0.4)),
            ),
            "branch": "training vouchers for the long-term unemployed",
        }
    if topic == "tech":
        return {
            "actions": 3,
            "temperature": 20.0,
            "target": lambda action: action == 0,
            "ylabel": "share expanding capex",
            "utilities": lambda a, b, c, shares, tick, cf: [
                55 + 0.25 * a + 0.30 * b - 0.35 * c + 10 * shares[0] + (15 if cf else 0),
                45 + 0.10 * b,
                38 + 0.20 * c + 0.10 * (100 - b) - (12 if cf else 0),
            ],
            "transition": lambda a, b, c, action, shares, tick, cf: (
                a,
                clamp(b + (5 if action == 0 else -2) + 4 * (shares[0] - 0.4)),
                clamp(c + (-2 if cf else 2) + 2 * (shares[0] - 0.4)),
            ),
            "branch": "export control loosened one notch",
        }
    if topic == "education":
        return {
            "actions": 4,
            "temperature": 15.0,
            "target": lambda action: action in (0, 2),
            "ylabel": "share academic or abroad",
            "utilities": lambda a, b, c, shares, tick, cf: [
                38 + 0.30 * a + 0.25 * c + 0.15 * b + (15 if cf and a < 35 else -2) + 8 * shares[0],
                45 + 0.20 * c + 0.10 * b + 5 * shares[1],
                28 + 0.35 * b + 0.15 * a - 4,
                36 + 0.10 * b + 0.10 * c,
            ],
            "transition": lambda a, b, c, action, shares, tick, cf: (
                a,
                clamp(b + (2 if action == 0 else -1) + 3 * (shares[0] - 0.3)),
                clamp(c + (3 if action == 0 else 0) + 2 * (shares[0] - 0.3)),
            ),
            "branch": "10% of academic seats shifted to low-cultural-capital families",
        }
    return {
        "actions": 4,
        "temperature": 25.0,
        "target": lambda action: action in (0, 1),
        "ylabel": "share turning out",
        "utilities": lambda a, b, c, shares, tick, cf: [
            40 + 0.35 * b + 0.15 * c + 10 * shares[0] + (6 if a == 0 else -6),
            38 + 0.25 * (100 - b) + 0.25 * c + 8 * shares[1],
            34 + 0.10 * (100 - c),
            36 + 0.15 * c + 4 * shares[3],
        ],
        "transition": lambda a, b, c, action, shares, tick, cf: (
            a,
            clamp(b + (-12 if cf and action == 2 else 2) + 2 * (shares[0] - 0.4)),
            clamp(c + (2 if action in (0, 1) else -2) + 2 * (shares[1] - 0.2)),
        ),
        "branch": "10% of voters switch media diet",
    }


def run(topic: str, counterfactual: bool):
    cfg = config(topic)
    k = cfg["actions"]
    neighbours = neighbours_for(topic, N)
    initial_states = [initial(topic, i, N, counterfactual) for i in range(N)]
    clock = [0]

    def make_step(i):
        ns = neighbours[i]

        def step(state, incoming, world):
            a, b, c, _ = unpack(state)
            nstates = [world[f"B{j}"] for j in ns]
            actions = [unpack(s)[3] for s in nstates]
            shares = [sum(1 for x in actions if x == j) / len(actions) for j in range(k)]
            utilities = cfg["utilities"](a, b, c, shares, clock[0], counterfactual)
            action = choose(i, clock[0], utilities, cfg["temperature"])
            a2, b2, c2 = cfg["transition"](a, b, c, action, shares, clock[0], counterfactual)
            return pack(a2, b2, c2, action)

        return step

    balls = [Ball(f"B{i}", initial_states[i], make_step(i)) for i in range(N)]
    table = Table(balls)
    rows = []
    for tick in range(TICKS):
        clock[0] = tick
        obs = table.step(Action("human", "B0", "tick"))
        actions = [unpack(obs[f"B{i}"]["state"])[3] for i in range(N)]
        target = sum(1 for a in actions if cfg["target"](a)) / N
        rows.append((tick, target))
    return rows


def save_figure(topic: str, baseline, counter):
    import matplotlib.pyplot as plt

    from common import GRAY, NAVY, RED, save, style

    cfg = config(topic)
    labels = {"film": "Film", "ai": "AI", "jobs": "Jobs", "tech": "Tech", "education": "Education", "media": "Media"}
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = [r[0] for r in baseline]
    ax.plot(x, [r[1] for r in baseline], color=NAVY, lw=2.0, label="Baseline (model)")
    ax.plot(x, [r[1] for r in counter], color=RED, lw=2.0, label="Counterfactual (model)")
    ax.fill_between(x, [r[1] for r in baseline], [r[1] for r in counter], color=RED, alpha=0.08)
    ax.set_xticks([3, 7, 11, 15, 19, 23])
    ax.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025"])
    ax.set_ylim(0, 1)
    style(ax, f"{labels[topic]}: 8192-agent group model", cfg["ylabel"])
    ax.legend(loc="best", fontsize=7.5)
    ax.text(0.02, 0.02, "model output, not observations", transform=ax.transAxes, fontsize=7, color=GRAY)
    fig.tight_layout()
    save(fig, f"final-{topic}-group.png")


def run_topic(topic: str):
    base = run(topic, False)
    counter = run(topic, True)
    out = DATA / f"group_{topic}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tick", "baseline", "counterfactual"])
        for (tick, b), (_, c) in zip(base, counter):
            writer.writerow([tick, round(b, 4), round(c, 4)])
    save_figure(topic, base, counter)
    print(topic, "baseline final", round(base[-1][1], 3), "counter final", round(counter[-1][1], 3))


if __name__ == "__main__":
    for topic in ["film", "ai", "jobs", "tech", "education", "media"]:
        run_topic(topic)
