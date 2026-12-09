#!/usr/bin/env python3
"""Run interacting capital-cycle balls under synchronous and phased clocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from capital_cycle import (
    CAPACITY_COST,
    INPUT_COST,
    NAVY,
    GOLD,
    RED,
    ROOT,
    SALE_PRICE,
    State,
    ball_step,
    funding_gap,
    pack,
    production,
    unpack,
)
from lit_operator.interact import Action, Ball, Table

PUBLIC = ROOT / "docs" / "public"
N = 8192
PHASES = 4


@dataclass(frozen=True)
class Summary:
    produced: int
    sold: int
    cash: int
    inventory: int
    debt: int
    capacity: int


def allocate(supplies: list[int], demand: int) -> list[int]:
    """Allocate an integer market budget by largest remainders."""
    if demand < 0 or any(value < 0 for value in supplies):
        raise ValueError("demand and supplies must be non-negative")
    total = sum(supplies)
    if total == 0:
        return [0] * len(supplies)
    target = min(demand, total)
    allocations = [(target * supply) // total for supply in supplies]
    missing = target - sum(allocations)
    order = sorted(
        range(len(supplies)),
        key=lambda i: (-(target * supplies[i] % total), i),
    )
    for i in order[:missing]:
        allocations[i] += 1
    return allocations


def one_shot_payoffs(n: int = N, firm: int = 0) -> list[tuple[int, int]]:
    """Cash flows from a single output deviation around the all-2 profile."""
    if not 0 <= firm < n:
        raise ValueError("firm outside the market")
    payoffs = []
    for planned in range(5):
        supplies = [2] * n
        supplies[firm] = planned
        sold = allocate(supplies, 2 * n)[firm]
        payoffs.append((sold, SALE_PRICE * sold - INPUT_COST * planned))
    return payoffs


def simulate(
    mode: str,
    schedule: str,
    rounds: int,
    n: int = N,
) -> tuple[list[Summary], list[State]]:
    """Execute a finite trajectory with the same shared market at each tick.

    In phased mode one quarter of the firms are active per tick.  Market demand
    is stated per active firm; one comparable round takes four phased ticks.
    """
    if mode not in {"equilibrium", "periodic", "shock", "shock_credit"}:
        raise ValueError("unknown mode")
    if schedule not in {"sync", "phased"} or n % PHASES:
        raise ValueError("unknown schedule or firm count not divisible by four")
    if rounds <= 0:
        raise ValueError("rounds must be positive")

    initial = State(13, 5, 0) if mode.startswith("shock") else State(12, 4, 0)
    context: dict[int, tuple[int, int, int]] = {}

    def firm_step(i: int):
        def step(word: int, _incoming: Action | None, world: dict) -> int:
            if i not in context:
                return word
            allocated, planned, loan = context[i]
            if loan:
                word = ball_step(word, Action("human", f"firm{i}", "borrow", loan), world)
            value = (allocated << 16) | planned
            word = ball_step(word, Action("human", f"firm{i}", "produce_limit", value), world)
            state = unpack(word)
            if mode == "equilibrium":
                word = ball_step(word, Action("human", f"firm{i}", "distribute", 2), world)
            elif mode == "periodic":
                if state.inventory and state.capacity > 1:
                    word = ball_step(word, Action("human", f"firm{i}", "idle"), world)
                elif state.inventory == 0 and state.cash >= CAPACITY_COST:
                    word = ball_step(word, Action("human", f"firm{i}", "expand"), world)
            return word

        return step

    balls = [Ball(f"firm{i}", pack(initial), firm_step(i)) for i in range(n)]
    balls.append(Ball("clock", 0, lambda word, action, world: word + 1))
    table = Table(balls)
    summaries: list[Summary] = []
    produced_in_round = sold_in_round = 0
    ticks_per_round = PHASES if schedule == "phased" else 1

    for tick in range(rounds * ticks_per_round):
        current_round = tick // ticks_per_round
        active = (
            [i for i in range(n) if i % PHASES == tick % PHASES]
            if schedule == "phased"
            else list(range(n))
        )
        snapshot = table.snapshot()
        supplies: list[int] = []
        prepared: list[tuple[int, int, int]] = []
        for i in active:
            state = unpack(snapshot[f"firm{i}"])
            loan = int(
                mode == "shock_credit"
                and current_round == 1
                and i < n // 4
                and funding_gap(state) > 0
            )
            cash = state.cash + loan
            planned = 2 if mode == "equilibrium" else state.capacity
            produced = min(state.capacity, cash // INPUT_COST, planned)
            supplies.append(state.inventory + produced)
            prepared.append((planned, loan, produced))
        demand_per_active = (
            2 if mode == "equilibrium" or (mode.startswith("shock") and current_round == 0)
            else 4
        )
        sales = allocate(supplies, demand_per_active * len(active))
        context.clear()
        context.update(
            {
                i: (sales[j], prepared[j][0], prepared[j][1])
                for j, i in enumerate(active)
            }
        )
        produced_in_round += sum(row[2] for row in prepared)
        sold_in_round += sum(sales)
        table.step(Action("human", "clock", "advance"))
        table.log.clear()

        if (tick + 1) % ticks_per_round == 0:
            states = [unpack(table.balls[f"firm{i}"].state) for i in range(n)]
            summaries.append(
                Summary(
                    produced_in_round,
                    sold_in_round,
                    sum(s.cash for s in states),
                    sum(s.inventory for s in states),
                    sum(s.debt for s in states),
                    sum(s.capacity for s in states),
                )
            )
            produced_in_round = sold_in_round = 0

    return summaries, [unpack(table.balls[f"firm{i}"].state) for i in range(n)]


def make_figure(
    cycles: list[Summary],
    shock: list[Summary],
    credit: list[Summary],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), dpi=160)
    x = list(range(1, len(cycles) + 1))
    axes[0, 0].plot(x, [s.produced / N for s in cycles], marker="o", color=NAVY, label="Production")
    axes[0, 0].plot(x, [s.sold / N for s in cycles], linestyle="--", color="#3f6b52", label="Sales")
    axes[0, 0].set_title("A. Repeated production", loc="left")
    axes[0, 0].set_ylabel("Goods per firm")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].bar(x, [s.inventory / N for s in cycles], color=GOLD, width=0.6)
    axes[0, 1].set_title("B. Unsold inventory", loc="left")
    axes[0, 1].set_ylabel("Goods per firm")

    values_base = [shock[1].cash / N, shock[1].inventory / N, shock[1].debt / N]
    values_credit = [credit[1].cash / N, credit[1].inventory / N, credit[1].debt / N]
    positions = list(range(3))
    axes[1, 0].bar([p - 0.18 for p in positions], values_base, width=0.36, color=NAVY, label="No loan")
    axes[1, 0].bar([p + 0.18 for p in positions], values_credit, width=0.36, color=RED, label="Loan to 25%")
    axes[1, 0].set_xticks(positions, ["Cash", "Inventory", "Debt"])
    axes[1, 0].set_title("C. After demand shock", loc="left")
    axes[1, 0].set_ylabel("Amount per firm")
    axes[1, 0].legend(frameon=False)

    payoffs = one_shot_payoffs()
    axes[1, 1].bar(range(5), [profit for _, profit in payoffs],
                   color=[NAVY, NAVY, GOLD, NAVY, NAVY], width=0.6)
    axes[1, 1].set_xticks(range(5))
    axes[1, 1].set_title("D. One-firm deviation", loc="left")
    axes[1, 1].set_xlabel("Planned output")
    axes[1, 1].set_ylabel("One-period net cash")

    for ax in axes.flat:
        ax.grid(axis="y", color="#e3e6ea", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].set_xlabel("Completed cycle per firm")
    axes[0, 1].set_xlabel("Completed cycle per firm")
    fig.suptitle("8,192 capital-cycle balls: a model experiment", fontsize=14)
    fig.tight_layout()
    fig.savefig(PUBLIC / "final-capital-many-body.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    cycles, _ = simulate("periodic", "phased", 8)
    shock, _ = simulate("shock", "phased", 3)
    credit, _ = simulate("shock_credit", "phased", 3)
    equilibrium, _ = simulate("equilibrium", "phased", 3)
    make_figure(cycles, shock, credit)
    print("Periodic:", cycles)
    print("Shock after round 2:", shock[1])
    print("Credit after round 2:", credit[1])
    print("Equilibrium after round 3:", equilibrium[-1])
    print("One-firm deviations (sold, net cash):", one_shot_payoffs())


if __name__ == "__main__":
    main()
