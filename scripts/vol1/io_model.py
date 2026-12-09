#!/usr/bin/env python3
"""Read the ONS 2019 input-output table and compare two adjustment rules.

The empirical object is the published product-by-product domestic use
table at basic prices.  We aggregate its 105 products into ten sectors,
then run two deterministic state machines on the same matrix:

  plan   x(t+1) = A x(t) + f          (quantity balancing)
  market p(t+1) = A' p(t) + l         (decentralised cost-price setting)

Both are fixed-point iterations.  The script counts iterations and
messages under an explicit protocol, writes the small tables used in
the book, and never invents a coefficient.

Run:
    python3 scripts/vol1/io_model.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import openpyxl
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
ACCESS_DATE = "2026-12-09"

SECTORS = [
    "Agriculture, forestry, fishing",
    "Mining and utilities",
    "Food, drink, tobacco",
    "Textiles, wood, paper, printing",
    "Chemicals, pharmaceuticals, plastics",
    "Metals, machinery, transport equipment",
    "Other manufacturing and repair",
    "Construction",
    "Distribution, transport, information",
    "Finance, property, professional, public services",
]


def sector_of(code: str) -> int:
    """Map an ONS CPA product code to one of the ten book sectors."""
    c = code.replace("CPA_", "").strip()
    if c.startswith("A"):
        return 0
    if c.startswith(("B", "D", "E")):
        return 1
    if c.startswith("C"):
        # C10-C12
        if c.startswith(("C101", "C102", "C104", "C105", "C106", "C107",
                         "C108", "C109", "C11.01", "C1107")):
            return 2
        # C13-C18
        if c.startswith(("C13", "C14", "C15", "C16", "C17", "C18")):
            return 3
        # C19-C22
        if c.startswith(("C19", "C203", "C204", "C205", "C20A", "C20B",
                         "C20C", "C21", "C22")):
            return 4
        # C23-C30
        if c.startswith(("C235", "C23OTHER", "C241", "C244", "C254",
                         "C25OTHER", "C26", "C27", "C28", "C29", "C301",
                         "C303", "C30OTHER")):
            return 5
        # C31-C33
        return 6
    if c.startswith("F"):
        return 7
    if c.startswith(("G", "H", "I", "J")):
        return 8
    return 9


def load_iot() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    path = os.path.join(RAW, "ons-ioat-2019.xlsx")
    if not os.path.exists(path):
        raise SystemExit("run python3 scripts/vol1/fetch_data.py first")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["IOT"]
    rows = list(ws.iter_rows(min_row=1, max_row=121, values_only=True))

    # Row 4 carries the 105 product codes across columns C..CY.
    codes = [rows[3][j] for j in range(2, 107)]
    # Rows 7..111 are products; columns C..CY are intermediate use.
    M = np.array(
        [
            [rows[i][j] if isinstance(rows[i][j], (int, float)) else 0.0
             for j in range(2, 107)]
            for i in range(6, 111)
        ],
        dtype=float,
    )
    x = np.array(
        [rows[119][j] if isinstance(rows[119][j], (int, float)) else 0.0
         for j in range(2, 107)],
        dtype=float,
    )
    # Final demand: total final consumption, GFCF, inventories, valuables,
    # exports to the EU, exports to the rest of the world, exports of services.
    fd_cols = [108, 112, 113, 114, 115, 116, 117]
    F = np.array(
        [
            [rows[i][j] if isinstance(rows[i][j], (int, float)) else 0.0
             for j in fd_cols]
            for i in range(6, 111)
        ],
        dtype=float,
    )
    f = F.sum(axis=1)
    comp = np.array(
        [rows[115][j] if isinstance(rows[115][j], (int, float)) else 0.0
         for j in range(2, 107)],
        dtype=float,
    )
    if np.max(np.abs(x - (M.sum(axis=1) + f))) > 1e-6:
        raise SystemExit("ONS table does not balance; check parsing")
    return M, x, f, comp, codes


def aggregate(
    M: np.ndarray, x: np.ndarray, f: np.ndarray, comp: np.ndarray, codes: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(SECTORS)
    M10 = np.zeros((n, n))
    x10 = np.zeros(n)
    f10 = np.zeros(n)
    comp10 = np.zeros(n)
    members = [[] for _ in range(n)]
    for i, code in enumerate(codes):
        s = sector_of(code)
        members[s].append(i)
        x10[s] += x[i]
        f10[s] += f[i]
        comp10[s] += comp[i]
        for j, code_j in enumerate(codes):
            M10[s, sector_of(code_j)] += M[i, j]
    A10 = M10 / x10[None, :]
    l10 = comp10 / x10
    return A10, x10, f10, l10, np.array([len(m) for m in members])


def iterate(A: np.ndarray, b: np.ndarray, start: np.ndarray, tol: float = 1e-8,
            max_iter: int = 500) -> tuple[np.ndarray, list[float]]:
    x = start.astype(float).copy()
    history = []
    for _ in range(max_iter):
        x_new = A @ x + b
        rel = np.max(np.abs(x_new - x) / np.maximum(np.abs(x), 1e-12))
        history.append(float(rel))
        x = x_new
        if rel < tol:
            break
    return x, history


def main() -> int:
    M, x, f, comp, codes = load_iot()
    A = M / x[None, :]
    l = comp / x
    n = len(codes)
    nnz = int(np.count_nonzero(A))
    density = nnz / A.size
    col_nnz = np.count_nonzero(A, axis=0)

    A10, x10, f10, l10, members = aggregate(M, x, f, comp, codes)
    x10_plan, plan_hist = iterate(A10, f10, f10)
    p10_market, market_hist = iterate(A10.T, l10, l10)

    # Iterations to a loose and a tight tolerance.
    def steps_to(hist: list[float], tol: float) -> int:
        for i, v in enumerate(hist):
            if v < tol:
                return i + 1
        return len(hist)

    plan_steps = steps_to(plan_hist, 1e-6)
    market_steps = steps_to(market_hist, 1e-6)

    # Message accounting under the stated protocol.
    # plan: one report per coefficient and one per final-demand entry,
    #       then one quota per sector.
    # market: one price report per sector per iteration.
    plan_messages = n * n + n + n
    market_messages = n * market_steps

    # The same accounting at the ten-sector aggregation.
    plan_messages_10 = 10 * 10 + 10 + 10
    market_messages_10 = 10 * plan_steps  # use plan steps as a common horizon

    conv = pd.DataFrame(
        {
            "iteration": np.arange(1, max(len(plan_hist), len(market_hist)) + 1),
            "plan_relative_change": pd.Series(plan_hist),
            "market_relative_change": pd.Series(market_hist),
        }
    )
    conv.to_csv(os.path.join(DATA, "io_convergence.csv"), index=False)

    summary10 = pd.DataFrame(
        {
            "sector": SECTORS,
            "products": members,
            "output_million_gbp": x10,
            "final_demand_million_gbp": f10,
            "labour_coefficient": l10,
            "self_supply_coefficient": np.diag(A10),
            "column_sum": A10.sum(axis=0),
        }
    )
    summary10.to_csv(os.path.join(DATA, "io_10sector_summary.csv"), index=False)
    pd.DataFrame(A10, index=SECTORS, columns=SECTORS).to_csv(
        os.path.join(DATA, "io_10sector_matrix.csv")
    )

    pd.DataFrame(
        {
            "product_code": codes,
            "nonzero_inputs": col_nnz,
        }
    ).to_csv(os.path.join(DATA, "io_105_product_links.csv"), index=False)

    out = {
        "access_date": ACCESS_DATE,
        "source": "ONS UK Input-Output Analytical Tables 2019, product by product",
        "n_products": n,
        "nnz": nnz,
        "density": density,
        "column_nnz_min": int(col_nnz.min()),
        "column_nnz_mean": float(col_nnz.mean()),
        "column_nnz_max": int(col_nnz.max()),
        "spectral_radius_A": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "output_total_million_gbp": float(x.sum()),
        "intermediate_total_million_gbp": float(M.sum()),
        "final_demand_total_million_gbp": float(f.sum()),
        "n_sectors_10": 10,
        "plan_steps_1e6": plan_steps,
        "market_steps_1e6": market_steps,
        "plan_messages": plan_messages,
        "market_messages": market_messages,
        "plan_messages_10": plan_messages_10,
        "market_messages_10": market_messages_10,
        "plan_fixed_point_max_rel_error": float(
            np.max(np.abs(x10_plan - (A10 @ x10_plan + f10)) / x10_plan)
        ),
        "market_fixed_point_max_rel_error": float(
            np.max(np.abs(p10_market - (A10.T @ p10_market + l10)) / p10_market)
        ),
        "plan_hist_first_last": [plan_hist[0], plan_hist[-1]],
        "market_hist_first_last": [market_hist[0], market_hist[-1]],
        "sector_output_share": (x10 / x10.sum()).tolist(),
    }
    with open(os.path.join(OUT, "io_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("\nwrote data/io_10sector_summary.csv")
    print("wrote data/io_10sector_matrix.csv")
    print("wrote data/io_105_product_links.csv")
    print("wrote data/io_convergence.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
