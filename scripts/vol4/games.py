#!/usr/bin/env python3
"""Generate the small game tables used in chapter four.

Everything here is deterministic: the prisoner's dilemma, matching pennies,
a second-price auction and a three-by-three deferred-acceptance trace.  The
empirical tennis equilibrium is computed in build_dataset.py and stored in
out/summary.json; this script only writes the didactic tables.

Run:
    python3 scripts/vol4/games.py
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def pd_table() -> str:
    """Deviation table for the prisoner's dilemma."""
    payoffs = {
        ("C", "C"): (3, 3),
        ("C", "D"): (0, 5),
        ("D", "C"): (5, 0),
        ("D", "D"): (1, 1),
    }
    lines = [
        "| 当前状态 | 偏离者 | 偏离动作 | 下一状态 | 偏离后收益 | 原收益 | 是否有利 |",
        "| :--: | :--: | :--: | :--: | :--: | :--: | :--: |",
    ]
    for state in [("C", "C"), ("C", "D"), ("D", "C"), ("D", "D")]:
        for player in [0, 1]:
            other = 1 - player
            current = payoffs[state][player]
            dev_state = list(state)
            dev_state[player] = "D" if state[player] == "C" else "C"
            dev_state = tuple(dev_state)
            after = payoffs[dev_state][player]
            better = "是" if after > current else "否"
            lines.append(
                f"| （{state[0]}，{state[1]}） | P{player + 1} | "
                f"{state[player]} -> {dev_state[player]} | "
                f"（{dev_state[0]}，{dev_state[1]}） | {after} | {current} | {better} |"
            )
    return "\n".join(lines)


def pennies_table() -> str:
    """Best-response cycle in matching pennies."""
    # P1 wins when the two choices match; P2 wins when they differ.
    def payoff(s1: str, s2: str) -> tuple[int, int]:
        return (1, -1) if s1 == s2 else (-1, 1)

    states = [("H", "H"), ("H", "T"), ("T", "H"), ("T", "T")]
    lines = [
        "| 当前状态 | 偏离者 | 最优偏离 | 下一状态 | 偏离者收益 | 原收益 |",
        "| :--: | :--: | :--: | :--: | :--: | :--: |",
    ]
    for state in states:
        for player in [0, 1]:
            other = 1 - player
            best = None
            for action in ["H", "T"]:
                cand = list(state)
                cand[player] = action
                cand = tuple(cand)
                value = payoff(cand[0], cand[1])[player]
                if best is None or value > best[0]:
                    best = (value, action, cand)
            current = payoff(state[0], state[1])[player]
            lines.append(
                f"| （{state[0]}，{state[1]}） | P{player + 1} | "
                f"{state[player]} -> {best[1]} | （{best[2][0]}，{best[2][1]}） | "
                f"{best[0]} | {current} |"
            )
    return "\n".join(lines)


def auction_table() -> str:
    """Utilities in a second-price auction, value 80, opponent bids 60 or 90."""
    value = 80
    lines = [
        "| 报价 | 对手报价 60 时收益 | 对手报价 90 时收益 |",
        "| :--: | :--: | :--: |",
    ]
    for bid in [50, 70, 80, 100]:
        cells = []
        for opponent in [60, 90]:
            if bid > opponent and bid > 0:
                cells.append(str(value - opponent))
            else:
                cells.append("0")
        lines.append(f"| {bid} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def gale_shapley_table() -> str:
    """Round-by-round deferred acceptance for a three-by-three market."""
    men = {
        "m1": ["w1", "w2", "w3"],
        "m2": ["w1", "w2", "w3"],
        "m3": ["w2", "w1", "w3"],
    }
    women = {
        "w1": ["m3", "m2", "m1"],
        "w2": ["m1", "m3", "m2"],
        "w3": ["m1", "m2", "m3"],
    }
    free = ["m1", "m2", "m3"]
    proposals = {m: 0 for m in men}
    held = {w: None for w in women}
    rounds = []
    while free:
        new_free = []
        for man in free:
            target = men[man][proposals[man]]
            proposals[man] += 1
            current = held[target]
            if current is None:
                held[target] = man
                rounds.append((man, target, "空", "接受"))
            elif women[target].index(man) < women[target].index(current):
                held[target] = man
                new_free.append(current)
                rounds.append((man, target, current, "替换"))
            else:
                new_free.append(man)
                rounds.append((man, target, current, "拒绝"))
        free = new_free
    lines = [
        "| 步 | 提议者 | 对象 | 对方当前持有 | 结果 | 本步结束时的暂定匹配 |",
        "| :--: | :--: | :--: | :--: | :--: | :-- |",
    ]
    state = {}
    for i, (man, target, current, result) in enumerate(rounds, 1):
        if result == "接受":
            state[target] = man
        elif result == "替换":
            state[target] = man
        pairs = "、".join(
            f"（{m}，{w}）" for w, m in sorted(state.items(), key=lambda x: x[0])
        )
        lines.append(
            f"| {i} | {man} | {target} | {current} | {result} | {pairs} |"
        )
    return "\n".join(lines)


def main() -> int:
    tables = {
        "pd_deviation_table.md": pd_table(),
        "pennies_cycle_table.md": pennies_table(),
        "auction_bid_table.md": auction_table(),
        "gale_shapley_trace.md": gale_shapley_table(),
    }
    for name, text in tables.items():
        path = os.path.join(OUT, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"[table] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
