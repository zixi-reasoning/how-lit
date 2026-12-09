#!/usr/bin/env python3
"""Run the chapter-five toy SCM on the LIT multi-ball interface.

The toy has three bits:

    bit 2 = W (demand)
    bit 1 = X (minimum wage)
    bit 0 = Y (restaurant employment)

The transition is the deterministic structural equation used in the
chapter:

    Y = 1 if W = 1 or X = 0, else 0.

A ``do`` action writes X and cuts the incoming wire; the ball then
recomputes Y.  The script prints the factual path and a counterfactual
path, and reports the first repeated state (the cycle the guard would
reject).

Run:
    python3 scripts/vol5/lit_toy.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, ROOT)

from lit_operator.interact import Action, Ball, Table  # noqa: E402


def encode(w: int, x: int, y: int) -> int:
    return (w << 2) | (x << 1) | y


def decode(state: int) -> tuple[int, int, int]:
    return (state >> 2) & 1, (state >> 1) & 1, state & 1


def step(state: int, incoming, world) -> int:
    w, x, _ = decode(state)
    if incoming is not None and incoming.kind == "do":
        x = incoming.value
    y = 1 if (w == 1 or x == 0) else 0
    return encode(w, x, y)


def run_path(start: int, actions: list[int]) -> list[tuple[str, int, tuple[int, int, int], str]]:
    ball = Ball("restaurant", start, step)
    table = Table([ball])
    trace = [("start", start, decode(start), "")]
    visited = {start}
    for value in actions:
        table.step(Action("human", "restaurant", "do", value))
        state = table.balls["restaurant"].state
        note = ""
        if state in visited:
            note = "guard: repeated state"
        visited.add(state)
        trace.append(("do(X=%d)" % value, state, decode(state), note))
    return trace


def format_trace(title: str, trace: list[tuple[str, int, tuple[int, int, int], str]]) -> str:
    lines = [f"## {title}", "", "| step | action | state (W,X,Y) | bits | note |", "| :--: | :-- | :--: | :--: | :-- |"]
    for index, (action, state, (w, x, y), note) in enumerate(trace):
        lines.append(f"| {index} | {action or 'start'} | ({w},{x},{y}) | {state:03b} | {note} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    factual = run_path(encode(0, 0, 1), [1, 0])
    counterfactual = run_path(encode(1, 1, 1), [0, 1])
    text = "# LIT toy trace\n\n"
    text += format_trace("Factual path: low demand, low wage, employment", factual)
    text += "\n"
    text += format_trace("Counterfactual path: high demand, high wage, employment", counterfactual)
    with open(os.path.join(OUT, "lit_toy_trace.md"), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
