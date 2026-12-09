"""Synchronous community model with a softmax action rule.

One ball is one adult resident; one extra ball counts participation and
provides the public good when the participation rate reaches the threshold.

Actions
    0  not participate
    1  participate in the weekend neighbourhood watch
    2  observe / wait (no cost, no contribution)

The action probabilities are softmax over the three utilities:

    p_i(a) = exp(u_i(a) / T) / sum_b exp(u_i(b) / T)

T is the temperature.  A large T smooths the choice; a small T approaches
best response.  The realised action is drawn from a fixed low-discrepancy
integer sequence, not from a random number generator, so the model remains
deterministic and reproducible.

State packing (one 64-bit integer):
    bits 0-1    income tier
    bits 2-8    trust (0-100)
    bits 9-15   willingness (0-100)
    bits 16-17  action (0, 1, 2)

Network:
    US: 2-D grid, four grid neighbours plus two deterministic long ties.
    CN: building clusters of 60 residents, two neighbours on each side inside
        the building plus one cross-building tie.

Branches:
    baseline
    information: 10% of residents receive a trust/willingness shock
    subsidy: the poorest 20% receive a participation-cost reduction
    enforcement: everyone faces a higher cost of not participating

For each branch, six deterministic variants produce a fan; the mean and
min/max are saved.  The old threshold model is kept in
data/community_paths_threshold.csv for the comparison in the chapter.

Run from the repository root:
    python3 scripts/final/community/simulate_community.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from lit_operator.interact import Action, Ball, Table  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

TICKS = 24
THRESHOLD = 0.50
TEMPERATURE = 6.0
PUBLIC_GOOD_BONUS = 4

PROFILES = {
    "US": {
        "name": "Census Tract 109.01, Tippecanoe County, Indiana",
        "population": 9241,
        "adults": 8192,
        "income_shares": (0.1028, 0.2776, 0.6196),
        "cost": (20, 10, 4),
        "trust_base": 40,
        "will_base": 15,
    },
    "CN": {
        "name": "天津市静海区朝阳街道金海园社区",
        "population": 9000,
        "adults": 8192,
        "income_shares": (0.30, 0.45, 0.25),
        "cost": (11, 6, 2),
        "trust_base": 45,
        "will_base": 25,
    },
}

ACTION_NOT = 0
ACTION_PART = 1
ACTION_OBS = 2


def pack(income: int, trust: int, will: int, action: int) -> int:
    return income | (trust << 2) | (will << 9) | (action << 16)


def unpack(state: int):
    return state & 3, (state >> 2) & 127, (state >> 9) & 127, (state >> 16) & 3


def clamp(value: float, lo: int = 0, hi: int = 100) -> int:
    return int(max(lo, min(hi, round(value))))


def draw(i: int, tick: int) -> float:
    """Deterministic uniform draw in [0, 1)."""
    x = (i * 2654435761 + tick * 2246822519) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return (x % 100000) / 100000.0


def softmax(utilities, temperature=TEMPERATURE):
    m = max(utilities)
    ex = [math.exp((u - m) / temperature) for u in utilities]
    total = sum(ex)
    return [v / total for v in ex]


def utilities(income, trust, will, rate, public_good, profile, subsidy_amount, enforce):
    cost = profile["cost"][income]
    cost = max(0, cost - subsidy_amount)
    base = 0.30 * (trust - 50)
    u_part = will + base + 25 * rate - cost + PUBLIC_GOOD_BONUS * public_good + enforce
    u_not = 45 + 0.10 * (trust - 50) + 5 * rate + PUBLIC_GOOD_BONUS * public_good - 0.5 * enforce
    u_obs = 47 + 0.12 * (trust - 50) + 8 * rate + PUBLIC_GOOD_BONUS * public_good
    return [u_not, u_part, u_obs]


def choose_action(i, tick, income, trust, will, rate, public_good, profile, subsidy_amount, enforce):
    u = utilities(income, trust, will, rate, public_good, profile, subsidy_amount, enforce)
    p = softmax(u)
    r = draw(i, tick)
    cumulative = 0.0
    for action, prob in enumerate(p):
        cumulative += prob
        if r <= cumulative:
            return action
    return ACTION_OBS


def build_network(kind: str, n: int):
    if kind == "US":
        width = int(math.ceil(math.sqrt(n)))
        neighbours = []
        for i in range(n):
            x, y = i % width, i // width
            ns = []
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < width:
                    j = ny * width + nx
                    if j < n and j != i:
                        ns.append(j)
            for step in (37, 101):
                j = (i + step) % n
                if j != i and j not in ns:
                    ns.append(j)
            neighbours.append(tuple(ns))
        positions = np.array([(i % width, i // width) for i in range(n)], dtype=float)
        return neighbours, positions

    building = 60
    neighbours = []
    for i in range(n):
        start = (i // building) * building
        end = min(start + building, n)
        ns = []
        for d in (-2, -1, 1, 2):
            j = i + d
            if start <= j < end:
                ns.append(j)
        for step in (137, 271):
            j = (i + step) % n
            if j != i and j not in ns:
                ns.append(j)
        neighbours.append(tuple(ns))
    positions = []
    per_row = 9
    for i in range(n):
        b = i // building
        bx, by = b % per_row, b // per_row
        k = i % building
        angle = 2 * math.pi * k / 8
        radius = 0.34 + 0.04 * (k // 8)
        positions.append((bx + radius * math.cos(angle), by + radius * math.sin(angle)))
    return neighbours, np.array(positions, dtype=float)


def income_tier(i: int, n: int, shares) -> int:
    low, mid, _ = shares
    x = i / n
    if x < low:
        return 0
    if x < low + mid:
        return 1
    return 2


def initial_state(kind: str, i: int, n: int, profile, info_set) -> int:
    income = income_tier(i, n, profile["income_shares"])
    jitter_t = (i * (13 if kind == "US" else 17)) % 21
    jitter_w = (i * (7 if kind == "US" else 11)) % 21
    trust = clamp(profile["trust_base"] + 10 * income + jitter_t)
    will = clamp(profile["will_base"] + 8 * income + jitter_w)
    if i in info_set:
        trust = clamp(trust + 30)
        will = clamp(will + 12)
    return pack(income, trust, will, ACTION_NOT)


def make_resident(kind: str, i: int, n: int, profile, neighbours, info_set, subsidy_set, subsidy_amount, enforce, clock):
    ns = neighbours[i]

    def step(state: int, incoming, world):
        income, trust, will, _ = unpack(state)
        nstates = [world[f"R{j}"] for j in ns]
        actions = [unpack(s)[3] for s in nstates]
        rate = sum(1 for a in actions if a == ACTION_PART) / len(actions)
        ntrust = sum(unpack(s)[1] for s in nstates) / len(nstates)
        trust = clamp(0.90 * trust + 0.10 * ntrust)
        public_good = 1 if (world["community"] / n) >= THRESHOLD else 0
        my_subsidy = subsidy_amount if i in subsidy_set else 0
        action = choose_action(
            i, clock[0], income, trust, will, rate, public_good, profile, my_subsidy, enforce
        )
        u = utilities(income, trust, will, rate, public_good, profile, my_subsidy, enforce)
        will = clamp(0.85 * will + 0.15 * (50 + 0.5 * (u[ACTION_PART] - u[ACTION_NOT])))
        return pack(income, trust, will, action)

    return step


def community_step(n: int):
    def step(state: int, incoming, world):
        return sum(1 for i in range(n) if unpack(world[f"R{i}"])[3] == ACTION_PART)

    return step


def selected_subsidy(n: int, profile):
    order = sorted(range(n), key=lambda i: (income_tier(i, n, profile["income_shares"]), i))
    return set(order[: int(0.20 * n)])


def run(kind: str, branch: str, variant: int, collect: bool = False):
    profile = PROFILES[kind]
    n = profile["adults"]
    neighbours, _ = build_network(kind, n)
    info_set = set()
    subsidy_set = set()
    subsidy_amount = 0
    enforce = 0
    if branch == "information":
        offset = variant % 10
        info_set = {i for i in range(n) if i % 10 == offset}
    elif branch == "subsidy":
        subsidy_set = selected_subsidy(n, profile)
        subsidy_amount = 6 + 2 * variant
    elif branch == "enforcement":
        enforce = 3 + variant

    initial = [initial_state(kind, i, n, profile, info_set) for i in range(n)]
    clock = [0]
    balls = [
        Ball(
            f"R{i}",
            initial[i],
            make_resident(kind, i, n, profile, neighbours, info_set, subsidy_set, subsidy_amount, enforce, clock),
        )
        for i in range(n)
    ]

    def count_initial(world):
        return sum(1 for i in range(n) if unpack(world[f"R{i}"])[3] == ACTION_PART)

    balls.append(Ball("community", 0, community_step(n)))
    table = Table(balls)

    rows = []
    trajectories = []
    for tick in range(TICKS):
        clock[0] = tick
        obs = table.step(Action("human", "community", "tick"))
        count = obs["community"]["state"]
        rate = count / n
        pg = 1 if rate >= THRESHOLD else 0
        mean_trust = sum((obs[f"R{i}"]["state"] >> 2) & 127 for i in range(n)) / n
        rows.append((tick, rate, pg, mean_trust))
        if collect:
            trajectories.append([obs[f"R{i}"]["state"] for i in range(n)])
    return rows, trajectories, n


def main() -> None:
    path_rows = []
    traj_rows = []
    for kind in ("US", "CN"):
        base, base_traj, n = run(kind, "baseline", 0, collect=True)
        for tick, rate, pg, trust in base:
            path_rows.append([kind, "baseline", 0, tick, round(rate, 4), pg, round(trust, 2)])
        for tick, states in enumerate(base_traj):
            for i, state in enumerate(states):
                _, trust, will, action = unpack(state)
                traj_rows.append([kind, tick, i, 1 if action == ACTION_PART else 0, trust, will, action])
        print(kind, "baseline final", round(base[-1][1], 3))

        for branch, variants in [("information", 6), ("subsidy", 6), ("enforcement", 6)]:
            for variant in range(variants):
                rows, _, _ = run(kind, branch, variant)
                for tick, rate, pg, trust in rows:
                    path_rows.append([kind, branch, variant, tick, round(rate, 4), pg, round(trust, 2)])
                print(kind, branch, variant, "final", round(rows[-1][1], 3))

    with (DATA / "community_paths.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["community", "branch", "variant", "tick", "participation_rate", "public_good", "mean_trust"])
        writer.writerows(path_rows)

    with (DATA / "community_baseline_trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["community", "tick", "resident", "participated", "trust", "willingness", "action"])
        writer.writerows(traj_rows)
    print("wrote", DATA / "community_paths.csv", DATA / "community_baseline_trajectories.csv")


if __name__ == "__main__":
    main()
