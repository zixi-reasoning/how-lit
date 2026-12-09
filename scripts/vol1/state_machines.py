#!/usr/bin/env python3
"""Build every state-transition table printed in volume one.

The tables are generated from explicit transition functions, never
typed row by row.  The three historical chapters use small integer
state machines; the calculation chapter reuses the ONS input-output
iteration from io_model.py.

Run:
    python3 scripts/vol1/state_machines.py
"""
from __future__ import annotations

import itertools
import json
import os
from collections import deque

import pandas as pd

import io_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def md_table(headers: list[str], rows: list[list[str]], path: str) -> None:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":--:"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Smith
def smith_states() -> list[tuple[int, int, int]]:
    return [
        (a, b, 9 - a - b)
        for a in range(10)
        for b in range(10 - a)
    ]


def smith_actions(s: tuple[int, int, int]) -> list[tuple[int, int]]:
    order = [(2, 0), (2, 1), (1, 0), (1, 2), (0, 1), (0, 2)]
    return [(x, y) for x, y in order if s[x] > 0]


def smith_step(s: tuple[int, int, int], a: tuple[int, int]) -> tuple[int, int, int]:
    x, y = a
    out = list(s)
    out[x] -= 1
    out[y] += 1
    return tuple(out)


def smith_output(s: tuple[int, int, int]) -> int:
    return min(s)


def smith_tables() -> dict:
    states = smith_states()
    edges = 0
    for s in states:
        edges += len(smith_actions(s))
    undirected = edges // 2

    start = (1, 1, 7)
    goal_output = 3
    q = deque([start])
    parent = {start: (None, None)}
    end = None
    while q:
        s = q.popleft()
        if smith_output(s) == goal_output:
            end = s
            break
        for a in smith_actions(s):
            ns = smith_step(s, a)
            if ns not in parent:
                parent[ns] = (s, a)
                q.append(ns)
    if end is None:
        raise RuntimeError("no path to full output")
    path = []
    cur = end
    while parent[cur][0] is not None:
        prev, act = parent[cur]
        path.append((prev, act, cur))
        cur = prev
    path.reverse()

    # transition table for (2,2,5)
    s0 = (2, 2, 5)
    rows = []
    for a in smith_actions(s0):
        ns = smith_step(s0, a)
        rows.append(
            [
                f"（{s0[0]}，{s0[1]}，{s0[2]}）",
                f"`{['a','b','c'][a[0]]} -> {['a','b','c'][a[1]]}`",
                f"（{ns[0]}，{ns[1]}，{ns[2]}）",
                str(smith_output(ns)),
            ]
        )
    md_table(["当前状态", "动作", "下一状态", "产出"], rows,
             os.path.join(OUT, "smith_transition_table.md"))

    path_rows = []
    for t, (s, a, ns) in enumerate(path):
        path_rows.append(
            [
                str(t),
                f"（{s[0]}，{s[1]}，{s[2]}）",
                f"`{['a','b','c'][a[0]]} -> {['a','b','c'][a[1]]}`",
                f"（{ns[0]}，{ns[1]}，{ns[2]}）",
                str(smith_output(ns)),
            ]
        )
    md_table(["t", "状态（a，b，c）", "动作", "下一状态", "产出"], path_rows,
             os.path.join(OUT, "smith_path_table.md"))

    degrees = [len(smith_actions(s)) for s in states]
    counts = {
        "states": len(states),
        "directed_edges": edges,
        "undirected_edges": undirected,
        "density": undirected / (len(states) * (len(states) - 1) / 2),
        "degree_6": sum(1 for d in degrees if d == 6),
        "degree_4": sum(1 for d in degrees if d == 4),
        "degree_2": sum(1 for d in degrees if d == 2),
        "path": [
            {
                "t": t,
                "state": s,
                "action": a,
                "next": ns,
                "output": smith_output(ns),
            }
            for t, (s, a, ns) in enumerate(path)
        ],
        "optimal_states": [s for s in states if smith_output(s) == 3],
    }
    with open(os.path.join(OUT, "smith_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(counts, fh, ensure_ascii=False, indent=2)
    return counts


# ---------------------------------------------------------------- Ricardo
RIC = {
    "england": {"cloth": 2.0, "wine": 5.0},
    "portugal": {"cloth": 1.0, "wine": 1.0},
}
PRICE_CLOTH = 0.7  # units of wine per unit of cloth


def ricardo_outputs(e_c: int, p_c: int) -> tuple[float, float]:
    q_c = e_c / RIC["england"]["cloth"] + p_c / RIC["portugal"]["cloth"]
    q_w = (10 - e_c) / RIC["england"]["wine"] + (10 - p_c) / RIC["portugal"]["wine"]
    return q_c, q_w


def ricardo_payoff(e_c: int, p_c: int) -> float:
    q_c, q_w = ricardo_outputs(e_c, p_c)
    return PRICE_CLOTH * q_c + q_w


def ricardo_actions(e_c: int, p_c: int) -> list[tuple[str, int]]:
    acts = []
    if e_c > 0:
        acts.append(("england cloth -> wine", -1))
    if e_c < 10:
        acts.append(("england wine -> cloth", +1))
    if p_c > 0:
        acts.append(("portugal cloth -> wine", -1))
    if p_c < 10:
        acts.append(("portugal wine -> cloth", +1))
    return acts


def ricardo_tables() -> dict:
    best = max(
        ((e, p) for e in range(11) for p in range(11)),
        key=lambda t: (ricardo_payoff(*t), -abs(t[0] - 10) - abs(t[1])),
    )
    start = (5, 5)
    path = [start]
    cur = start
    while cur != best:
        candidates = []
        for name, delta in ricardo_actions(*cur):
            if name.startswith("england"):
                nxt = (cur[0] + delta, cur[1])
            else:
                nxt = (cur[0], cur[1] + delta)
            candidates.append((ricardo_payoff(*nxt), name, nxt))
        gain, name, nxt = max(candidates, key=lambda t: t[0])
        if gain <= ricardo_payoff(*cur) + 1e-12:
            break
        path.append(nxt)
        cur = nxt

    s0 = (5, 5)
    labels = {
        "england cloth -> wine": "E：布 -> 酒",
        "england wine -> cloth": "E：酒 -> 布",
        "portugal cloth -> wine": "P：布 -> 酒",
        "portugal wine -> cloth": "P：酒 -> 布",
    }
    rows = []
    for name, delta in ricardo_actions(*s0):
        nxt = (s0[0] + delta, s0[1]) if name.startswith("england") else (s0[0], s0[1] + delta)
        q_c, q_w = ricardo_outputs(*nxt)
        rows.append(
            [
                f"（{s0[0]}，{s0[1]}）",
                f"`{labels[name]}`",
                f"（{nxt[0]}，{nxt[1]}）",
                f"{q_c:.1f}",
                f"{q_w:.1f}",
                f"{ricardo_payoff(*nxt):.2f}",
            ]
        )
    md_table(
        ["当前状态", "动作", "下一状态", "布", "酒", "产值"],
        rows,
        os.path.join(OUT, "ricardo_transition_table.md"),
    )

    path_rows = []
    for t, (e, p) in enumerate(path):
        q_c, q_w = ricardo_outputs(e, p)
        path_rows.append(
            [
                str(t),
                f"（{e}，{p}）",
                f"{q_c:.1f}",
                f"{q_w:.1f}",
                f"{ricardo_payoff(e, p):.2f}",
            ]
        )
    md_table(
        ["t", "状态（英国布，葡萄牙布）", "布", "酒", "产值"],
        path_rows,
        os.path.join(OUT, "ricardo_path_table.md"),
    )

    counts = {
        "states": 121,
        "actions_internal": 4,
        "best_state": best,
        "best_payoff": ricardo_payoff(*best),
        "autarky_state": start,
        "autarky_payoff": ricardo_payoff(*start),
        "path": path,
        "price_cloth_in_wine": PRICE_CLOTH,
        "opportunity_cost_england_cloth": RIC["england"]["cloth"] / RIC["england"]["wine"],
        "opportunity_cost_portugal_cloth": RIC["portugal"]["cloth"] / RIC["portugal"]["wine"],
    }
    with open(os.path.join(OUT, "ricardo_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(counts, fh, ensure_ascii=False, indent=2)
    return counts


# ---------------------------------------------------------------- Marx
def marx_metrics(s: tuple[int, int, int, int]) -> dict:
    c1, v1, c2, v2 = s
    m1, m2 = v1, v2
    return {
        "c1": c1,
        "v1": v1,
        "c2": c2,
        "v2": v2,
        "m1": m1,
        "m2": m2,
        "w1": c1 + v1 + m1,
        "w2": c2 + v2 + m2,
        "gap": (v1 + m1) - c2,
    }


def marx_step(s: tuple[int, int, int, int], action: str) -> tuple[int, int, int, int]:
    c1, v1, c2, v2 = s
    if action == "accumulate_I":
        if v1 < 500:
            raise ValueError("not enough surplus in department I")
        return (c1 + 400, v1 + 100, c2, v2)
    if action == "accumulate_II":
        if v2 < 250:
            raise ValueError("not enough surplus in department II")
        return (c1, v1, c2 + 200, v2 + 50)
    if action == "consume":
        return s
    raise ValueError(action)


def marx_tables() -> dict:
    s = (4000, 1000, 2000, 500)
    rows = []
    for t in range(7):
        met = marx_metrics(s)
        if t == 6:
            break
        action = "accumulate_II" if met["gap"] > 0 else "accumulate_I"
        ns = marx_step(s, action)
        nmet = marx_metrics(ns)
        rows.append(
            [
                str(t),
                f"（{met['c1']}，{met['v1']}，{met['c2']}，{met['v2']}）",
                "积累 I" if action == "accumulate_I" else "积累 II",
                f"（{nmet['c1']}，{nmet['v1']}，{nmet['c2']}，{nmet['v2']}）",
                str(met["gap"]),
                str(nmet["gap"]),
            ]
        )
        s = ns
    md_table(
        ["t", "状态（c1，v1，c2，v2）", "动作", "下一状态", "原缺口", "新缺口"],
        rows,
        os.path.join(OUT, "marx_transition_table.md"),
    )
    with open(os.path.join(OUT, "marx_counts.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": len(rows), "final_state": s}, fh, ensure_ascii=False, indent=2)
    return {"rows": len(rows), "final_state": s}


# ---------------------------------------------------------------- calculation
def calc_table() -> dict:
    conv = pd.read_csv(os.path.join(DATA, "io_convergence.csv"))
    summary = json.load(open(os.path.join(OUT, "io_summary.json"), encoding="utf-8"))
    picks = [0, 1, 2, 3, 4, 7, 11, 16]
    picks = [p for p in picks if p < len(conv)]
    rows = []
    for p in picks:
        t = int(conv.iloc[p]["iteration"])
        plan = conv.iloc[p]["plan_relative_change"]
        market = conv.iloc[p]["market_relative_change"]
        rows.append(
            [
                str(t),
                f"{plan:.2e}" if pd.notna(plan) else "—",
                f"{market:.2e}" if pd.notna(market) else "—",
                str(t * summary["n_products"]),
                str(summary["plan_messages"]),
            ]
        )
    md_table(
        ["t", "计划相对变化", "市场相对变化", "市场累计消息", "计划消息"],
        rows,
        os.path.join(OUT, "calc_transition_table.md"),
    )
    return {"rows": len(rows)}


def main() -> int:
    smith = smith_tables()
    ric = ricardo_tables()
    marx = marx_tables()
    calc = calc_table()
    print(json.dumps(
        {
            "smith": {k: smith[k] for k in ["states", "directed_edges", "undirected_edges", "density"]},
            "ricardo": {k: ric[k] for k in ["best_state", "best_payoff", "autarky_payoff", "path"]},
            "marx": marx,
            "calc": calc,
        },
        ensure_ascii=False,
        indent=2,
    ))
    print("\nwrote state tables to scripts/vol1/out/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
