#!/usr/bin/env python3
"""Generate the capital-cycle examples and figures from one integer model.

Each transition is executed through the repository's Ball and Table.  The
model is illustrative: it is not fitted to an observed economy.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lit_operator.interact import Action, Ball, Table  # noqa: E402

PUBLIC = ROOT / "docs" / "public"
INPUT_COST = 2
SALE_PRICE = 3
CAPACITY_COST = 3
FIELD_MAX = (1 << 16) - 1
NAVY = "#1f3a5f"
RED = "#b23a48"
GOLD = "#c9a227"
GREEN = "#3f6b52"


@dataclass(frozen=True)
class State:
    cash: int
    capacity: int
    inventory: int
    debt: int = 0


@dataclass(frozen=True)
class Flow:
    produced: int
    sold: int
    after_sales: State


def pack(state: State) -> int:
    values = (state.cash, state.capacity, state.inventory, state.debt)
    if any(not 0 <= value <= FIELD_MAX for value in values):
        raise ValueError("state outside the four 16-bit fields")
    return sum(value << (16 * i) for i, value in enumerate(values))


def unpack(word: int) -> State:
    return State(*((word >> (16 * i)) & FIELD_MAX for i in range(4)))


def production(state: State, demand: int, planned: int | None = None) -> Flow:
    if demand < 0 or (planned is not None and planned < 0):
        raise ValueError("demand and planned production must be non-negative")
    planned = state.capacity if planned is None else planned
    produced = min(state.capacity, state.cash // INPUT_COST, planned)
    sold = min(state.inventory + produced, demand)
    return Flow(
        produced,
        sold,
        State(
            cash=state.cash - INPUT_COST * produced + SALE_PRICE * sold,
            capacity=state.capacity,
            inventory=state.inventory + produced - sold,
            debt=state.debt,
        ),
    )


def ball_step(word: int, action: Action | None, _world: dict) -> int:
    state = unpack(word)
    if action is None:
        return word
    if action.kind == "produce":
        result = production(state, action.value).after_sales
    elif action.kind == "produce_limit":
        planned = action.value & FIELD_MAX
        demand = action.value >> 16
        result = production(state, demand, planned).after_sales
    elif action.kind == "expand":
        if state.cash < CAPACITY_COST:
            raise ValueError("insufficient cash to expand")
        result = State(
            state.cash - CAPACITY_COST,
            state.capacity + 1,
            state.inventory,
            state.debt,
        )
    elif action.kind == "idle":
        if state.capacity <= 1:
            raise ValueError("capacity cannot fall below one")
        result = State(
            state.cash,
            state.capacity - 1,
            state.inventory,
            state.debt,
        )
    elif action.kind == "borrow":
        if action.value < 0:
            raise ValueError("loan must be non-negative")
        result = State(
            state.cash + action.value,
            state.capacity,
            state.inventory,
            state.debt + action.value,
        )
    elif action.kind == "distribute":
        if not 0 <= action.value <= state.cash:
            raise ValueError("distribution must be covered by cash")
        result = State(
            state.cash - action.value,
            state.capacity,
            state.inventory,
            state.debt,
        )
    else:
        raise ValueError(f"unknown action: {action.kind}")
    return pack(result)


def apply(state: State, kind: str, value: int = 0) -> State:
    table = Table([Ball("capital", pack(state), ball_step)])
    result = table.step(Action("human", "capital", kind, value))
    return unpack(result["capital"]["state"])


def funding_gap(state: State) -> int:
    return max(0, INPUT_COST * state.capacity - state.cash)


def branches() -> tuple[State, State, dict[tuple[int, int], State]]:
    initial = State(12, 4, 0)
    after_first_sale = apply(initial, "produce", 4)
    results = {}
    for expansion in (0, 1):
        after_decision = (
            apply(after_first_sale, "expand") if expansion else after_first_sale
        )
        for demand in (4, 2):
            results[expansion, demand] = apply(after_decision, "produce", demand)
    return initial, after_first_sale, results


def oscillation(periods: int = 8) -> list[tuple[State, Flow, State]]:
    state = State(12, 4, 0)
    result = []
    for _ in range(periods):
        flow = production(state, 4)
        after_sale = apply(state, "produce", 4)
        if after_sale.inventory > 0 and after_sale.capacity > 1:
            next_state = apply(after_sale, "idle")
        elif after_sale.inventory == 0 and after_sale.cash >= CAPACITY_COST:
            next_state = apply(after_sale, "expand")
        else:
            next_state = after_sale
        result.append((state, flow, next_state))
        state = next_state
    return result


def make_tree() -> None:
    initial, first, cases = branches()
    hold = first
    expand = apply(first, "expand")
    shortage = cases[1, 2]
    no_loan = apply(shortage, "produce", 4)
    borrowed = apply(shortage, "borrow", 1)
    with_loan = apply(borrowed, "produce", 4)
    q_without = production(shortage, 4).produced
    q_with = production(borrowed, 4).produced

    def text(state: State) -> str:
        return (
            f"Cash {state.cash} | Capacity {state.capacity}\\n"
            f"Inventory {state.inventory} | Debt {state.debt}"
        )

    dot = f"""
digraph capital {{
  graph [rankdir=TB, bgcolor="white", pad="0.3", nodesep="0.32",
         ranksep="0.62", splines=polyline, ordering=out,
         fontname="Helvetica", fontsize=18,
         labelloc=t, label="Capital circulation: one origin, alternative paths"];
  node [shape=box, style="rounded,filled", color="#b5bfcc", fillcolor="#f4f7fa",
        fontname="Helvetica", fontsize=14, fontcolor="#1f3a5f", margin="0.18,0.12"];
  edge [fontname="Helvetica", fontsize=12, color="#728398", fontcolor="#47576a",
        arrowsize=0.7, penwidth=1.2];
  start [label="INITIAL STATE\\n{text(initial)}"];
  first [label="FIRST CYCLE: M - C - P - C' - M'\\nProduced 4 | Sold 4\\n{text(first)}"];
  hold [label="HOLD CAPACITY\\n{text(hold)}"];
  expand [label="EXPAND CAPACITY\\n{text(expand)}", fillcolor="#f7f2df", color="#c9a227"];
  h4 [label="Demand 4\\n{text(cases[0, 4])}\\nFunding gap {funding_gap(cases[0, 4])}"];
  h2 [label="Demand 2\\n{text(cases[0, 2])}\\nFunding gap {funding_gap(cases[0, 2])}"];
  e4 [label="Demand 4\\n{text(cases[1, 4])}\\nFunding gap {funding_gap(cases[1, 4])}"];
  e2 [label="Demand 2\\n{text(shortage)}\\nFunding gap {funding_gap(shortage)}",
      fillcolor="#fbecee", color="#b23a48"];
  no [label="NEXT CYCLE: NO LOAN\\nProduce {q_without} | Sell 4\\n{text(no_loan)}"];
  yes [label="NEXT CYCLE: BORROW 1\\nProduce {q_with} | Sell 4\\n{text(with_loan)}",
       fillcolor="#f7f2df", color="#c9a227"];
  start -> first [label="buy, produce, sell"];
  first -> hold [label="invest 0"];
  first -> expand [label="invest 3"];
  hold -> h4 [label="demand 4"];
  hold -> h2 [label="demand 2"];
  expand -> e4 [label="demand 4"];
  expand -> e2 [label="demand 2"];
  e2 -> no [label="no loan"];
  e2 -> yes [label="borrow 1"];
}}
"""
    subprocess.run(
        ["dot", "-Tpng", "-Gdpi=160", "-o", str(PUBLIC / "final-capital-tree.png")],
        input=dot,
        text=True,
        check=True,
    )


def make_cycle_figure() -> None:
    rows = oscillation()
    times = list(range(1, len(rows) + 1))
    quantities = [flow.produced for _, flow, _ in rows]
    inventory = [flow.after_sales.inventory for _, flow, _ in rows]
    cash = [next_state.cash for _, _, next_state in rows]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 3.7), dpi=160)
    left.step(times, quantities, where="mid", color=NAVY, lw=2.2, label="Production")
    left.axhline(4, color=GREEN, ls="--", lw=1.5, label="Demand")
    left.set_title("A. Production and demand", loc="left")
    left.set_xlabel("Cycle")
    left.set_ylabel("Goods per cycle")
    left.set_ylim(0, 6)
    left.set_xticks(times)
    left.legend(frameon=False)

    right.bar(times, inventory, color=GOLD, alpha=0.8, width=0.55)
    right.set_title("B. Inventory and cash", loc="left")
    right.set_xlabel("Cycle")
    right.set_ylabel("Unsold goods", color="#836a00")
    right.set_ylim(0, 3)
    right.set_xticks(times)
    twin = right.twinx()
    twin.plot(times, cash, color=RED, marker="o", lw=1.7)
    twin.set_ylabel("Cash after adjustment", color=RED)
    twin.set_ylim(0, max(cash) + 5)
    for ax in (left, right):
        ax.grid(axis="y", color="#e3e6ea", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
    twin.spines["top"].set_visible(False)
    fig.suptitle("Illustrative model: repeated inventory and production fluctuations", fontsize=12)
    fig.tight_layout()
    fig.savefig(PUBLIC / "final-capital-cycle.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    make_tree()
    make_cycle_figure()
    _, _, results = branches()
    for key, state in results.items():
        print(f"expansion={key[0]}, demand={key[1]}: {state}, gap={funding_gap(state)}")
    for t, (before, flow, after) in enumerate(oscillation(), start=1):
        print(f"cycle={t}: {before}, produced={flow.produced}, sold={flow.sold}, next={after}")


if __name__ == "__main__":
    main()
