#!/usr/bin/env python3
"""The small IS-LM state machine used in chapter three.

The parameters c and alpha come from the annual UK panel built by
build_datasets.py.  The remaining parameters (b, k, h, the capacity
ceiling) are calibration choices, not estimates; the book says so.

The script writes the three tables that appear in the chapter:

    out/state_table.md    one row per state and action
    out/path_table.md     a five-step recovery path
    out/rounds_table.md   the multiplier as a converging series

Run:
    python3 scripts/vol3/model.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SUMMARY = os.path.join(OUT, "summary.json")

C = 0.48          # marginal propensity to consume, rounded from 0.4795
ALPHA = 0.63      # Okun coefficient, rounded from 0.6287
B = 1.0           # investment sensitivity to the interest rate
K = 0.5           # income sensitivity of money demand
H_NORMAL = 2.0
H_TRAP = 8.0
CAPACITY = 112.0
TRAP_OUTPUT = 95.0
TRAP_RATE = 3.0


def h_of(state: tuple[float, float, float]) -> float:
    y, r, _ = state
    if y < TRAP_OUTPUT and r <= TRAP_RATE:
        return H_TRAP
    return H_NORMAL


def multipliers(h: float) -> tuple[float, float]:
    """Return (fiscal multiplier, monetary multiplier) for a given h."""
    denom = h * (1.0 - C) + B * K
    return h / denom, B / denom


def step(state: tuple[float, float, float], action: str, shock: float):
    y, r, u = state
    h = h_of(state)
    mg, mm = multipliers(h)
    dg = shock if action.startswith("fiscal") else 0.0
    dm = shock if action.startswith("money") else 0.0
    y_raw = y + mg * dg + mm * dm
    y_new = min(CAPACITY, max(0.0, y_raw))
    r_new = r + (K / h) * (y_new - y) - (1.0 / h) * dm
    growth = 100.0 * (y_new - y) / y
    u_new = max(0.0, u - ALPHA * growth)
    formula = mg if action.startswith("fiscal") else mm
    realised = (y_new - y) / shock if shock else 0.0
    return (y_new, r_new, u_new), formula, realised, h


def fmt_state(s: tuple[float, float, float]) -> str:
    return f"（{s[0]:.2f}，{s[1]:.2f}，{s[2]:.2f}）"


def action_label(action: str, shock: float) -> str:
    if action == "fiscal":
        return "财政扩张" if shock > 0 else "财政紧缩"
    return "货币扩张" if shock > 0 else "货币紧缩"


def shock_label(action: str, shock: float) -> str:
    sign = "+" if shock > 0 else ""
    if action == "fiscal":
        return f"$\\Delta G={sign}{shock:g}$"
    return f"$\\Delta(M/P)={sign}{shock:g}$"


def make_state_table():
    states = [
        ((100.0, 5.0, 8.0), "正常状态，利率中性"),
        ((88.0, 2.0, 15.0), "萧条与流动性陷阱"),
        ((110.0, 6.0, 4.0), "接近产能上限"),
    ]
    actions = [("fiscal", 2.0), ("money", 2.0), ("fiscal", -2.0)]
    rows = []
    for state, note in states:
        for action, shock in actions:
            nxt, formula, realised, h = step(state, action, shock)
            rows.append({
                "state": state,
                "action": action_label(action, shock),
                "shock": shock_label(action, shock),
                "next": nxt,
                "formula": formula,
                "realised": realised,
                "note": note,
                "h": h,
            })
    return rows


def make_path():
    state = (88.0, 2.0, 15.0)
    actions = [
        ("fiscal", 2.0),
        ("fiscal", 2.0),
        ("fiscal", 2.0),
        ("money", 2.0),
        ("fiscal", 2.0),
    ]
    rows = []
    for t, (action, shock) in enumerate(actions):
        nxt, formula, realised, h = step(state, action, shock)
        rows.append({
            "t": t,
            "state": state,
            "action": action_label(action, shock),
            "shock": shock_label(action, shock),
            "next": nxt,
            "formula": formula,
            "realised": realised,
            "note": "流动性陷阱" if h == H_TRAP else "正常状态",
        })
        state = nxt
    return rows


def make_rounds():
    rows = []
    cumulative = 0.0
    limit = 1.0 / (1.0 - C)
    for k in range(9):
        spend = C ** k
        cumulative += spend
        rows.append({"round": k, "spend": spend, "cumulative": cumulative, "gap": limit - cumulative})
    return rows, limit


def md_state_table(rows) -> str:
    lines = [
        "| 当前状态 $(Y,r,u)$ | 动作 | 冲击 | 下一状态 $(Y',r',u')$ | 公式乘数 | 实现乘数 | 备注 |",
        "| :--: | :--: | :--: | :--: | :--: | :--: | :-- |",
    ]
    for r in rows:
        lines.append(
            f"| {fmt_state(r['state'])} | {r['action']} | {r['shock']} | {fmt_state(r['next'])} "
            f"| {r['formula']:.2f} | {r['realised']:.2f} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def md_path_table(rows) -> str:
    lines = [
        "| 期 | 当前状态 $(Y,r,u)$ | 动作 | 下一状态 $(Y',r',u')$ | 乘数 | 说明 |",
        "| :--: | :--: | :--: | :--: | :--: | :-- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['t']} | {fmt_state(r['state'])} | {r['action']} | {fmt_state(r['next'])} "
            f"| {r['realised']:.2f} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def md_rounds_table(rows, limit: float) -> str:
    lines = [
        "| 轮次 | 本轮收入 | 累计收入 | 距极限 |",
        "| :--: | :--: | :--: | :--: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['round']} | {r['spend']:.4f} | {r['cumulative']:.4f} | {r['gap']:.4f} |"
        )
    lines.append(f"| 极限 | 0.0000 | {limit:.4f} | 0.0000 |")
    return "\n".join(lines) + "\n"


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(SUMMARY):
        with open(SUMMARY, encoding="utf-8") as fh:
            summary = json.load(fh)
        c_data = summary["mpc_1921_1939"]["slope"]
        alpha_data = -summary["okun_1921_1939"]["slope"]
    else:
        c_data = C
        alpha_data = ALPHA

    state_rows = make_state_table()
    path_rows = make_path()
    round_rows, limit = make_rounds()

    with open(os.path.join(OUT, "state_table.md"), "w", encoding="utf-8") as fh:
        fh.write(md_state_table(state_rows))
    with open(os.path.join(OUT, "path_table.md"), "w", encoding="utf-8") as fh:
        fh.write(md_path_table(path_rows))
    with open(os.path.join(OUT, "rounds_table.md"), "w", encoding="utf-8") as fh:
        fh.write(md_rounds_table(round_rows, limit))

    mg2, mm2 = multipliers(H_NORMAL)
    mg8, mm8 = multipliers(H_TRAP)
    model = {
        "parameters": {
            "c": C,
            "c_estimated": c_data,
            "alpha": ALPHA,
            "alpha_estimated": alpha_data,
            "b": B,
            "k": K,
            "h_normal": H_NORMAL,
            "h_trap": H_TRAP,
            "capacity": CAPACITY,
            "trap_output": TRAP_OUTPUT,
            "trap_rate": TRAP_RATE,
        },
        "simple_multiplier": limit,
        "normal": {"h": H_NORMAL, "fiscal": mg2, "money": mm2,
                   "crowding_out": 1.0 - mg2 / limit},
        "trap": {"h": H_TRAP, "fiscal": mg8, "money": mm8,
                 "crowding_out": 1.0 - mg8 / limit},
        "state_table": [
            {
                "state": list(r["state"]),
                "action": r["action"],
                "next": list(r["next"]),
                "formula_multiplier": r["formula"],
                "realised_multiplier": r["realised"],
                "note": r["note"],
            }
            for r in state_rows
        ],
        "path": [
            {
                "t": r["t"],
                "state": list(r["state"]),
                "action": r["action"],
                "next": list(r["next"]),
                "realised_multiplier": r["realised"],
                "note": r["note"],
            }
            for r in path_rows
        ],
    }
    with open(os.path.join(OUT, "model_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, indent=2)

    print("Parameters")
    print(f"  c = {C:.2f} (estimated {c_data:.4f})")
    print(f"  alpha = {ALPHA:.2f} (estimated {alpha_data:.4f})")
    print(f"  b = {B:.2f}, k = {K:.2f}, h_normal = {H_NORMAL:.1f}, h_trap = {H_TRAP:.1f}")
    print(f"  simple multiplier = {limit:.4f}")
    print(f"  normal: fiscal {mg2:.4f}, money {mm2:.4f}, crowding out {1 - mg2 / limit:.3f}")
    print(f"  trap:   fiscal {mg8:.4f}, money {mm8:.4f}, crowding out {1 - mg8 / limit:.3f}")
    print("\nState table")
    print(md_state_table(state_rows))
    print("Path table")
    print(md_path_table(path_rows))
    print("Rounds table")
    print(md_rounds_table(round_rows, limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
