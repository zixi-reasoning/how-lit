#!/usr/bin/env python3
"""Build the toy structural causal model used in chapter five.

The toy has three binary variables:

    W = demand (0 low, 1 high)
    X = minimum wage (0 low, 1 high)
    Y = restaurant employment (0 low, 1 high)

    P(W = 1) = 1/2
    P(X = 1 | W = 0) = 1/5
    P(X = 1 | W = 1) = 4/5
    Y = 1 if W = 1 or X = 0

The observed comparison P(Y=1|X=1) - P(Y=1|X=0) is -0.2; the intervention
comparison P(Y=1|do(X=1)) - P(Y=1|do(X=0)) is -0.5.  The gap is the
backdoor path X <- W -> Y.

Run:
    python3 scripts/vol5/state_machine.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def y_of(w: int, x: int) -> int:
    return 1 if (w == 1 or x == 0) else 0


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    p_w = {0: 0.5, 1: 0.5}
    p_x = {(0, 0): 0.8, (0, 1): 0.2, (1, 0): 0.2, (1, 1): 0.8}
    joint = {}
    for w in (0, 1):
        for x in (0, 1):
            joint[(w, x, y_of(w, x))] = p_w[w] * p_x[(w, x)]

    observed = {state: p for state, p in joint.items() if p > 0}
    p_y_given_x = {}
    for x in (0, 1):
        numerator = sum(p for (w, xx, y), p in observed.items() if xx == x and y == 1)
        denominator = sum(p for (w, xx, y), p in observed.items() if xx == x)
        p_y_given_x[x] = numerator / denominator

    do = {}
    for x in (0, 1):
        do[x] = sum(p_w[w] * y_of(w, x) for w in (0, 1))

    backdoor = {}
    for x in (0, 1):
        backdoor[x] = sum(
            (sum(p for (w, xx, y), p in observed.items() if xx == x and w == ww and y == 1)
             / max(sum(p for (w, xx, y), p in observed.items() if xx == x and w == ww), 1e-12))
            * p_w[ww]
            for ww in (0, 1)
        )

    table = []
    for (w, x, y), p in sorted(observed.items()):
        target = 1 - x
        table.append(
            {
                "state": f"{w}{x}{y}",
                "w": w,
                "x": x,
                "y": y,
                "p_observe": round(p, 2),
                "action": f"$\\mathrm{{do}}(X={target})$",
                "next_state": f"{w}{target}{y_of(w, target)}",
            }
        )

    with open(os.path.join(OUT, "state_table.md"), "w", encoding="utf-8") as handle:
        handle.write("| 状态 $(W,X,Y)$ | $W$ | $X$ | $Y$ | 观测概率 | 动作 | 下一状态 |\n")
        handle.write("| :--: | :--: | :--: | :--: | :--: | :--: | :--: |\n")
        for row in table:
            handle.write(
                f"| {row['state']} | {row['w']} | {row['x']} | {row['y']} | "
                f"{row['p_observe']:.2f} | {row['action']} | {row['next_state']} |\n"
            )

    identification = [
        ("后门", "$W$ 可观测，且阻断了所有后门路径", "按住 $W$，分层平均", r"$P(y|\mathrm{do}(x))=\sum_w P(y|x,w)P(w)$", "存在未观测的混杂，或某一层没有观测"),
        ("前门", "中介 $M$ 可观测，$X$ 的影响全部经过 $M$", "两段接线：$X$ 到 $M$，$M$ 到 $Y$", r"$P(y|\mathrm{do}(x))=\sum_m P(m|x)\sum_{x'}P(y|m,x')P(x')$", "中介本身有未观测的混杂，或存在 $X$ 到 $Y$ 的直接边"),
        ("工具变量", "$Z$ 只通过 $X$ 影响 $Y$，且与未观测混杂独立", "外部写值 $Z$，读 $X$ 与 $Y$ 的协变", r"$\beta_{IV}=\mathrm{Cov}(Z,Y)/\mathrm{Cov}(Z,X)$", "排他性不成立，或工具太弱"),
        ("断点回归", "驱动变量 $R$ 在 $c$ 处连续，处理在 $c$ 处跳跃", "在 $c$ 两侧开一个局部窗口", r"$\tau=\lim_{r\downarrow c}E[Y|R=r]-\lim_{r\uparrow c}E[Y|R=r]$", "个体能操纵 $R$，或 $c$ 附近不连续"),
    ]
    with open(os.path.join(OUT, "identification_table.md"), "w", encoding="utf-8") as handle:
        handle.write("| 策略 | 图上的条件 | 表上的动作 | 公式 | 失败的条件 |\n")
        handle.write("| :-- | :-- | :-- | :-- | :-- |\n")
        for row in identification:
            handle.write("| " + " | ".join(row) + " |\n")

    result = {
        "joint": {f"{w}{x}{y}": round(p, 4) for (w, x, y), p in joint.items()},
        "observed": {f"{w}{x}{y}": round(p, 4) for (w, x, y), p in observed.items()},
        "naive": {
            "P_Y1_given_X0": round(p_y_given_x[0], 4),
            "P_Y1_given_X1": round(p_y_given_x[1], 4),
            "difference": round(p_y_given_x[1] - p_y_given_x[0], 4),
        },
        "do": {
            "P_Y1_do_X0": round(do[0], 4),
            "P_Y1_do_X1": round(do[1], 4),
            "difference": round(do[1] - do[0], 4),
        },
        "backdoor": {
            "P_Y1_do_X0": round(backdoor[0], 4),
            "P_Y1_do_X1": round(backdoor[1], 4),
        },
    }
    with open(os.path.join(OUT, "toy_scm.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
