"""Softmax decision model for the EEG/music experiment.

The observed data are 36 EEG sessions (3 participants x 12 songs) and 240
enjoyment/familiarity ratings (20 participants x 12 songs).  The decision
model uses 8192 virtual listeners calibrated to the 240 ratings; beta power
is linked to enjoyment with the slope estimated from the 36 EEG sessions.
The 8192 listeners are a model sample, not 8192 observed people.

Actions: continue, skip, change track.
Counterfactuals: minor key, slower tempo, unfamiliar cultural symbol.

Run from the repository root:
    python3 scripts/final/eeg/eeg_model.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from lit_operator.interact import Action, Ball, Table  # noqa: E402

DATA = ROOT / "data"
N = 8192
TICKS = 24
T = 8.0
THRESHOLD = 0.50

ACTION_CONTINUE = 0
ACTION_SKIP = 1
ACTION_CHANGE = 2


def pack(e, f, b, action):
    return (int(e) & 127) | ((int(f) & 127) << 7) | ((int(b) & 127) << 14) | ((action & 3) << 21)


def unpack(state):
    return state & 127, (state >> 7) & 127, (state >> 14) & 127, (state >> 21) & 3


def clamp(x):
    return int(max(0, min(100, round(x))))


def draw(i, tick):
    x = (i * 2654435761 + tick * 2246822519) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return (x % 100000) / 100000.0


def softmax(u):
    m = max(u)
    ex = [math.exp((x - m) / T) for x in u]
    s = sum(ex)
    return [v / s for v in ex]


def main() -> None:
    features = pd.read_csv(DATA / "eeg_features.csv")
    behaviour = pd.read_csv(ROOT / "raw" / "eeg" / "behavioural_data.tsv", sep=r"\s+")
    # Empirical ratings: 240 observations, 1 = most enjoyable/familiar.
    ratings = behaviour[["Enjoyment", "Familiarity"]].dropna().to_numpy()
    e_values = (5 - ratings[:, 0]) / 4 * 100  # 5 -> 0, 1 -> 100
    f_values = (5 - ratings[:, 1]) / 4 * 100
    slope, intercept = np.polyfit(features.enjoyment, features.beta_rel, 1)
    beta_mean = features.beta_rel.mean()
    beta_sd = features.beta_rel.std()
    residual = (features.beta_rel - (slope * features.enjoyment + intercept)).to_numpy()

    def initial(i):
        k = i % len(e_values)
        e = clamp(e_values[k] + ((i * 13) % 9) - 4)
        f = clamp(f_values[k] + ((i * 17) % 9) - 4)
        b = clamp(50 + (slope * (e - 50) + residual[k % len(residual)]) / max(beta_sd, 1e-6) * 12)
        return pack(e, f, b, ACTION_SKIP)

    neighbours = []
    for i in range(N):
        ns = [i - 2, i - 1, i + 1, i + 2, (i + 37) % N, (i + 101) % N]
        neighbours.append(tuple(j for j in ns if 0 <= j < N and j != i))

    clock = [0]

    def make_step(i, cultural, tempo):
        ns = neighbours[i]

        def step(state, incoming, world):
            e, f, b, _ = unpack(state)
            nstates = [world[f"L{j}"] for j in ns]
            actions = [unpack(s)[3] for s in nstates]
            peer = sum(1 for a in actions if a == ACTION_CONTINUE) / len(actions)
            u_continue = 32 + 0.45 * e + 0.15 * f - 0.25 * b + 10 * peer + cultural + tempo
            u_skip = 50 + 0.20 * (100 - e)
            u_change = 42 + 0.15 * (100 - e) + 0.10 * f
            p = softmax([u_continue, u_skip, u_change])
            r = draw(i, clock[0])
            cumulative = 0.0
            action = ACTION_CHANGE
            for a, prob in enumerate(p):
                cumulative += prob
                if r <= cumulative:
                    action = a
                    break
            # State update: enjoyment/familiarity drift with the chosen action
            # and the neighbourhood; beta relaxes toward its group mean.
            peer_e = sum(unpack(s)[0] for s in nstates) / len(nstates)
            e = clamp(0.85 * e + 0.15 * peer_e + (4 if action == ACTION_CONTINUE else -3))
            f = clamp(0.90 * f + 0.10 * (50 + 20 * peer))
            b = clamp(0.85 * b + 0.15 * (50 + (slope * (e - 50)) / max(beta_sd, 1e-6) * 12))
            return pack(e, f, b, action)

        return step

    def run(cultural=0.0, tempo=0.0):
        balls = [Ball(f"L{i}", initial(i), make_step(i, cultural, tempo)) for i in range(N)]
        table = Table(balls)
        out = []
        for tick in range(TICKS):
            clock[0] = tick
            obs = table.step(Action("human", "L0", "tick"))
            actions = [unpack(obs[f"L{i}"]["state"])[3] for i in range(N)]
            out.append(sum(1 for a in actions if a == ACTION_CONTINUE) / N)
        return out

    baseline = run()
    branches = {
        "minor key": run(cultural=-8),
        "slower tempo": run(tempo=-6),
        "unfamiliar symbol": run(cultural=-12),
    }
    # Fan variants around each branch.
    fan = {}
    for name, (cultural, tempo) in {
        "minor key": (-8, 0),
        "slower tempo": (0, -6),
        "unfamiliar symbol": (-12, 0),
    }.items():
        paths = []
        for k in range(5):
            scale = 0.6 + 0.2 * k
            paths.append(run(cultural=cultural * scale, tempo=tempo * scale))
        fan[name] = np.array(paths)

    with (DATA / "eeg_decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tick", "baseline", "minor_key", "slower_tempo", "unfamiliar_symbol"])
        for tick in range(TICKS):
            writer.writerow([tick, round(baseline[tick], 4), round(branches["minor key"][tick], 4),
                             round(branches["slower tempo"][tick], 4), round(branches["unfamiliar symbol"][tick], 4)])
    for name, paths in fan.items():
        with (DATA / f"eeg_fan_{name.split()[0]}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["variant"] + [f"t{t}" for t in range(TICKS)])
            for k, path in enumerate(paths):
                writer.writerow([k] + [round(v, 4) for v in path])

    # One virtual listener with the example subject's rating and beta:
    # six 20 s windows, probabilities and chosen action.
    example = features[(features.subject == 3) & (features.song == 12)].iloc[0]
    e = (5 - example.enjoyment) / 4 * 100
    f = (5 - example.familiarity) / 4 * 100
    b = 50 + (slope * (e - 50)) / max(beta_sd, 1e-6) * 12
    peer = 0.35
    u_continue = 32 + 0.45 * e + 0.15 * f - 0.25 * b + 10 * peer
    u_skip = 50 + 0.20 * (100 - e)
    u_change = 42 + 0.15 * (100 - e) + 0.10 * f
    p = softmax([u_continue, u_skip, u_change])
    with (DATA / "eeg_individual.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window", "p_continue", "p_skip", "p_change", "action"])
        for w in range(6):
            writer.writerow([w, round(p[0], 4), round(p[1], 4), round(p[2], 4), int(np.argmax(p))])

    print("baseline final", round(baseline[-1], 3))
    for name, values in branches.items():
        print(name, "final", round(values[-1], 3))


if __name__ == "__main__":
    main()
