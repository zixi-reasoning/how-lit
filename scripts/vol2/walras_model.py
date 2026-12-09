#!/usr/bin/env python3
"""The two small Walrasian models used in chapter 2.

1. A three-good, two-household pure exchange economy with Cobb-Douglas
   preferences.  The equilibrium is solved as a linear system; the
   tâtonnement is a fixed-step price adjustment with the third price as
   numeraire.

2. A two-good, two-household Edgeworth box.  The equilibrium price ratio
   and allocation are solved in closed form.

The script writes Markdown tables and a JSON summary to out/.  All numbers
in the chapter's tables are generated here; they are not typed by hand.

Run:
    python3 scripts/vol2/walras_model.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 3 goods
ALPHA_A = np.array([0.5, 0.3, 0.2])
ALPHA_B = np.array([0.2, 0.5, 0.3])
OMEGA_A = np.array([6.0, 2.0, 2.0])
OMEGA_B = np.array([2.0, 4.0, 4.0])
OMEGA = OMEGA_A + OMEGA_B
P0 = np.array([1.8, 1.2, 1.0])
LAMBDA = 0.2
TOL = 1e-6


def demand(price: np.ndarray, alpha: np.ndarray, omega: np.ndarray) -> np.ndarray:
    income = float(price @ omega)
    return alpha * income / price


def excess_demand(price: np.ndarray) -> np.ndarray:
    return (
        demand(price, ALPHA_A, OMEGA_A)
        + demand(price, ALPHA_B, OMEGA_B)
        - OMEGA
    )


def equilibrium() -> np.ndarray:
    """Solve the linear system for the Cobb-Douglas equilibrium."""
    matrix = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            matrix[i, j] = (
                ALPHA_A[i] * OMEGA_A[j] + ALPHA_B[i] * OMEGA_B[j]
            )
        matrix[i, i] -= OMEGA[i]
    # Replace the last equation by the normalization p3 = 1.
    matrix[2, :] = [0.0, 0.0, 1.0]
    rhs = np.array([0.0, 0.0, 1.0])
    price = np.linalg.solve(matrix, rhs)
    return price


def tatonnement(
    p0: np.ndarray = P0, lam: float = LAMBDA, max_steps: int = 200
) -> tuple[list[dict], np.ndarray, int, bool]:
    price = p0.astype(float).copy()
    rows: list[dict] = []
    converged = False
    steps = 0
    for step in range(max_steps):
        z = excess_demand(price)
        rows.append(
            {
                "t": step,
                "p": price.copy(),
                "z": z.copy(),
            }
        )
        if np.max(np.abs(z)) < TOL:
            converged = True
            steps = step
            break
        raw = price + lam * z
        if np.any(raw <= 0):
            steps = step
            break
        price = raw / raw[2]
        steps = step + 1
    return rows, price, steps, converged


def action_label(z: np.ndarray) -> str:
    parts = []
    for index, name in [(0, "p1"), (1, "p2")]:
        if z[index] > TOL:
            parts.append(f"raise {name}")
        elif z[index] < -TOL:
            parts.append(f"lower {name}")
        else:
            parts.append(f"hold {name}")
    return ", ".join(parts)


def format_price(price: np.ndarray) -> str:
    return "(" + ", ".join(f"{value:.4f}" for value in price) + ")"


def write_tatonnement_table(rows: list[dict], p_star: np.ndarray) -> None:
    lines = [
        "| $t$ | $p_1$ | $p_2$ | $p_3$ | $z_1$ | $z_2$ | $z_3$ | 动作 | 下一状态 |",
        "| :--: | :--: | :--: | :--: | :--: | :--: | :--: | :-- | :-- |",
    ]
    for row in rows[:7]:
        p = row["p"]
        z = row["z"]
        nxt = p + LAMBDA * z
        nxt = nxt / nxt[2]
        lines.append(
            "| {t} | {p1:.4f} | {p2:.4f} | {p3:.4f} | {z1:.4f} | {z2:.4f} | "
            "{z3:.4f} | `{action}` | {nxt} |".format(
                t=row["t"],
                p1=p[0],
                p2=p[1],
                p3=p[2],
                z1=z[0],
                z2=z[1],
                z3=z[2],
                action=action_label(z),
                nxt=format_price(nxt),
            )
        )
    final = rows[-1]
    lines.append(
        "| {t} | {p1:.4f} | {p2:.4f} | {p3:.4f} | 0.0000 | 0.0000 | 0.0000 | "
        "`stop` | — |".format(
            t=final["t"], p1=p_star[0], p2=p_star[1], p3=p_star[2]
        )
    )
    with open(os.path.join(OUT, "tatonnement_table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_lambda_table() -> list[dict]:
    results = []
    for lam in [0.1, 0.2, 0.3, 0.5]:
        _, _, steps, converged = tatonnement(lam=lam, max_steps=200)
        results.append({"lambda": lam, "steps": steps, "converged": converged})
    lines = [
        "| $\\lambda$ | 步数 | 结果 |",
        "| :--: | :--: | :-- |",
    ]
    for item in results:
        if item["converged"]:
            lines.append(
                f"| {item['lambda']:.1f} | {item['steps']} | 收敛 |"
            )
        else:
            lines.append(f"| {item['lambda']:.1f} | — | 振荡或越界 |")
    with open(os.path.join(OUT, "lambda_table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return results


# ---------------------------------------------------------------- 2 goods
A2 = np.array([0.6, 0.4])
B2 = np.array([0.3, 0.7])
W_A2 = np.array([6.0, 1.0])
W_B2 = np.array([1.0, 4.0])
W2 = W_A2 + W_B2


def edgeworth() -> dict:
    # Market clearing for good 1:
    # A2[0]*(6q+1)/q + B2[0]*(q+4)/q = 7
    # => A2[0]*(6q+1) + B2[0]*(q+4) = 7q
    numerator = A2[0] * 1.0 + B2[0] * 4.0
    denominator = 7.0 - 6.0 * A2[0] - B2[0]
    q = numerator / denominator
    income_a = 6.0 * q + 1.0
    income_b = 1.0 * q + 4.0
    x_a = np.array([A2[0] * income_a / q, A2[1] * income_a])
    x_b = W2 - x_a
    return {"q": q, "x_a": x_a, "x_b": x_b}


def utility(x: np.ndarray, alpha: np.ndarray) -> float:
    return float(np.prod(x ** alpha))


def write_edgeworth_table(data: dict) -> None:
    xa, xb = data["x_a"], data["x_b"]
    ua0, ua1 = utility(W_A2, A2), utility(xa, A2)
    ub0, ub1 = utility(W_B2, B2), utility(xb, B2)
    lines = [
        "| 家庭 | 禀赋 | 均衡配置 | 交换 | 效用（禀赋到均衡） |",
        "| :--: | :--: | :--: | :-- | :--: |",
        f"| A | (6.000, 1.000) | ({xa[0]:.3f}, {xa[1]:.3f}) | "
        f"交出 {6.0 - xa[0]:.3f} 单位商品 1，得到 {xa[1] - 1.0:.3f} 单位商品 2 | "
        f"{ua0:.3f} 到 {ua1:.3f} |",
        f"| B | (1.000, 4.000) | ({xb[0]:.3f}, {xb[1]:.3f}) | "
        f"得到 {xb[0] - 1.0:.3f} 单位商品 1，交出 {4.0 - xb[1]:.3f} 单位商品 2 | "
        f"{ub0:.3f} 到 {ub1:.3f} |",
    ]
    with open(os.path.join(OUT, "edgeworth_table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    p_star = equilibrium()
    z_star = excess_demand(p_star)
    rows, p_final, steps, converged = tatonnement()
    write_tatonnement_table(rows, p_star)
    lambda_results = write_lambda_table()
    edge = edgeworth()
    write_edgeworth_table(edge)

    summary = {
        "p_star": [round(float(value), 6) for value in p_star],
        "z_star": [round(float(value), 10) for value in z_star],
        "tatonnement_steps": steps,
        "tatonnement_converged": converged,
        "p_final": [round(float(value), 6) for value in p_final],
        "lambda_results": lambda_results,
        "edgeworth": {
            "price_ratio": round(float(edge["q"]), 6),
            "x_a": [round(float(value), 6) for value in edge["x_a"]],
            "x_b": [round(float(value), 6) for value in edge["x_b"]],
        },
        "walras_law": round(float(p_star @ z_star), 12),
    }
    with open(os.path.join(OUT, "model_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n" + open(os.path.join(OUT, "tatonnement_table.md"), encoding="utf-8").read())
    print(open(os.path.join(OUT, "edgeworth_table.md"), encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
