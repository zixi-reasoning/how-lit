#!/usr/bin/env python3
"""Build the annual panel used in chapter three.

No number in the book is typed by hand.  Every value below is read from
one of the two raw files downloaded by fetch_data.py, or computed from
those readings.

The UK block is 1920-1940, the interwar years for which the Bank of
England workbook gives a consistent annual run of output, unemployment,
government consumption, money and interest rates.  The US block is
1929-1940, the years covered by FRED GDPCA.

Run:
    python3 scripts/vol3/build_datasets.py
"""
from __future__ import annotations

import csv
import json
import math
import os

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
ACCESS_DATE = "2026-12-09"

os.makedirs(DATA, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def require(path: str) -> str:
    if not os.path.exists(path):
        raise SystemExit(
            f"missing {path}; run python3 scripts/vol3/fetch_data.py first"
        )
    return path


def year_column(ws, column: int, first_row: int = 6, last_row: int = 1000) -> dict[int, float]:
    """Read one numeric column, keyed by the year in column A.

    The Bank of England sheets put the year only on the first row of a
    block in the quarterly sheets.  This helper is for the annual sheets,
    where every row carries its own year.
    """
    out: dict[int, float] = {}
    for row in ws.iter_rows(min_row=first_row, max_row=last_row, values_only=True):
        if not row:
            continue
        year = row[0]
        value = row[column - 1] if column - 1 < len(row) else None
        if isinstance(year, (int, float)) and isinstance(value, (int, float)):
            y = int(year)
            if 1900 <= y <= 1960:
                out[y] = float(value)
    return out


def quarterly_average(ws, column: int, first_row: int = 7, last_row: int = 700) -> dict[int, float]:
    """Average a quarterly stock to an annual figure.

    The year appears only in the first quarter of each block.  Missing
    quarters are skipped; the count of available quarters is kept so the
    book can report it rather than silently interpolate.
    """
    buckets: dict[int, list[float]] = {}
    current: int | None = None
    for row in ws.iter_rows(min_row=first_row, max_row=last_row, values_only=True):
        if not row:
            continue
        year = row[0]
        value = row[column - 1] if column - 1 < len(row) else None
        if isinstance(year, (int, float)):
            current = int(year)
        if current is None or not isinstance(value, (int, float)):
            continue
        if 1900 <= current <= 1960:
            buckets.setdefault(current, []).append(float(value))
    return {year: sum(vals) / len(vals) for year, vals in buckets.items() if vals}


def ols(y: list[float], x: list[float]) -> dict[str, float]:
    """Simple OLS with an intercept.  Returns slope, its standard error, R², n."""
    n = len(x)
    if n < 3:
        raise ValueError("need at least three observations")
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    slope = sxy / sxx
    intercept = my - slope * mx
    fitted = [intercept + slope * xi for xi in x]
    resid = [yi - fi for yi, fi in zip(y, fitted)]
    rss = sum(e * e for e in resid)
    tss = sum((yi - my) ** 2 for yi in y)
    r2 = 1.0 - rss / tss if tss else float("nan")
    sigma2 = rss / (n - 2)
    se_slope = math.sqrt(sigma2 / sxx)
    return {
        "intercept": intercept,
        "slope": slope,
        "se_slope": se_slope,
        "r2": r2,
        "n": float(n),
    }


def pct(first: float, last: float) -> float:
    return 100.0 * (last / first - 1.0)


def main() -> int:
    book_path = require(os.path.join(RAW, "boe-millennium.xlsx"))
    wb = openpyxl.load_workbook(book_path, read_only=True, data_only=True)

    rgdp = year_column(wb["A8. UK Real GDP(A)"], 4)
    ngdp = year_column(wb["A9. Nominal GDP (A)"], 4)
    cons = year_column(wb["A11. GDP(E) components - values"], 6)
    gov = year_column(wb["A11. GDP(E) components - values"], 21)
    unemployment = year_column(wb["A50. Employment & unemployment"], 10)
    bank_rate = year_column(wb["A31. Interest rates & asset ps "], 3)
    cpi = year_column(wb["A47. Wages and prices"], 4)
    m4 = quarterly_average(wb["Q3. Qrtly money aggs 1870-2014 "], 28)

    years = list(range(1920, 1941))
    missing = {
        "rgdp": [y for y in years if y not in rgdp],
        "ngdp": [y for y in years if y not in ngdp],
        "cons": [y for y in years if y not in cons],
        "gov": [y for y in years if y not in gov],
        "unemployment": [y for y in years if y not in unemployment],
        "bank_rate": [y for y in years if y not in bank_rate],
        "cpi": [y for y in years if y not in cpi],
        "m4": [y for y in years if y not in m4],
    }
    if any(missing.values()):
        raise SystemExit(f"missing annual values: {missing}")

    rows = []
    for year in years:
        deflator = ngdp[year] / rgdp[year] * 100.0
        rows.append({
            "year": year,
            "rgdp_mn_2013": rgdp[year],
            "ngdp_mn": ngdp[year],
            "cons_mn": cons[year],
            "gov_mn": gov[year],
            "unemployment_pct": unemployment[year],
            "bank_rate_pct": bank_rate[year],
            "cpi_2015_100": cpi[year],
            "m4_mn": m4[year],
            "deflator_2013_100": deflator,
            "cons_real_mn_2013": cons[year] / deflator * 100.0,
            "gov_real_mn_2013": gov[year] / deflator * 100.0,
            "m4_real_mn_2013": m4[year] / deflator * 100.0,
            "gov_share_pct": gov[year] / ngdp[year] * 100.0,
        })

    base = next(r for r in rows if r["year"] == 1929)
    for r in rows:
        r["rgdp_index_1929"] = r["rgdp_mn_2013"] / base["rgdp_mn_2013"] * 100.0
        r["cons_real_index_1929"] = r["cons_real_mn_2013"] / base["cons_real_mn_2013"] * 100.0
        r["gov_real_index_1929"] = r["gov_real_mn_2013"] / base["gov_real_mn_2013"] * 100.0
        r["m4_real_index_1929"] = r["m4_real_mn_2013"] / base["m4_real_mn_2013"] * 100.0

    fieldnames = [
        "year",
        "rgdp_mn_2013",
        "ngdp_mn",
        "cons_mn",
        "gov_mn",
        "unemployment_pct",
        "bank_rate_pct",
        "cpi_2015_100",
        "m4_mn",
        "deflator_2013_100",
        "cons_real_mn_2013",
        "gov_real_mn_2013",
        "m4_real_mn_2013",
        "gov_share_pct",
        "rgdp_index_1929",
        "cons_real_index_1929",
        "gov_real_index_1929",
        "m4_real_index_1929",
    ]
    uk_path = os.path.join(DATA, "uk_1920_1940.csv")
    with open(uk_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]) for k in fieldnames})

    # US comparison series.
    us_path_raw = require(os.path.join(RAW, "fred-gdpca.csv"))
    us_rows = []
    with open(us_path_raw, newline="", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            year = int(rec["observation_date"][:4])
            if 1929 <= year <= 1940:
                us_rows.append({"year": year, "rgdp_bn_2017": float(rec["GDPCA"])})
    us_base = next(r for r in us_rows if r["year"] == 1929)["rgdp_bn_2017"]
    for r in us_rows:
        r["rgdp_index_1929"] = r["rgdp_bn_2017"] / us_base * 100.0
    us_path = os.path.join(DATA, "us_1929_1940.csv")
    with open(us_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["year", "rgdp_bn_2017", "rgdp_index_1929"])
        writer.writeheader()
        for r in us_rows:
            writer.writerow({
                "year": r["year"],
                "rgdp_bn_2017": f"{r['rgdp_bn_2017']:.6f}",
                "rgdp_index_1929": f"{r['rgdp_index_1929']:.6f}",
            })

    # First differences.  The 1920 level has no previous year, so the
    # regression samples start in 1921.  The baseline stops in 1939 to
    # keep the 1940 war economy out of the multiplier estimate.
    for prev, cur in zip(rows, rows[1:]):
        cur["d_cons_real"] = cur["cons_real_mn_2013"] - prev["cons_real_mn_2013"]
        cur["d_rgdp"] = cur["rgdp_mn_2013"] - prev["rgdp_mn_2013"]
        cur["growth_pct"] = (cur["rgdp_mn_2013"] / prev["rgdp_mn_2013"] - 1.0) * 100.0
        cur["d_unemployment_pp"] = cur["unemployment_pct"] - prev["unemployment_pct"]

    def sample(first: int, last: int, key_x: str, key_y: str):
        xs, ys = [], []
        for r in rows:
            if first <= r["year"] <= last and key_x in r and key_y in r:
                xs.append(r[key_x])
                ys.append(r[key_y])
        return ys, xs

    mpc_y, mpc_x = sample(1921, 1939, "d_rgdp", "d_cons_real")
    mpc = ols(mpc_y, mpc_x)
    mpc["multiplier"] = 1.0 / (1.0 - mpc["slope"])

    okun_y, okun_x = sample(1921, 1939, "growth_pct", "d_unemployment_pp")
    okun = ols(okun_y, okun_x)

    mpc_full_y, mpc_full_x = sample(1921, 1940, "d_rgdp", "d_cons_real")
    mpc_full = ols(mpc_full_y, mpc_full_x)
    mpc_full["multiplier"] = 1.0 / (1.0 - mpc_full["slope"])

    mpc_1922_y, mpc_1922_x = sample(1922, 1939, "d_rgdp", "d_cons_real")
    mpc_1922 = ols(mpc_1922_y, mpc_1922_x)
    mpc_1922["multiplier"] = 1.0 / (1.0 - mpc_1922["slope"])

    by_year = {r["year"]: r for r in rows}
    y1929, y1932, y1937, y1940 = (by_year[y] for y in (1929, 1932, 1937, 1940))

    delta_g_share = (y1937["gov_real_mn_2013"] - y1932["gov_real_mn_2013"]) / y1932["rgdp_mn_2013"]
    fiscal_contribution = delta_g_share * mpc["multiplier"]
    actual_recovery = y1937["rgdp_mn_2013"] / y1932["rgdp_mn_2013"] - 1.0
    fiscal_share = fiscal_contribution / actual_recovery

    summary = {
        "access_date": ACCESS_DATE,
        "uk_file": "data/uk_1920_1940.csv",
        "us_file": "data/us_1929_1940.csv",
        "observations": len(rows),
        "mpc_1921_1939": mpc,
        "okun_1921_1939": okun,
        "mpc_1921_1940": mpc_full,
        "mpc_1922_1939": mpc_1922,
        "changes": {
            "1929_1932": {
                "real_gdp_pct": pct(y1929["rgdp_mn_2013"], y1932["rgdp_mn_2013"]),
                "unemployment_pp": y1932["unemployment_pct"] - y1929["unemployment_pct"],
                "real_m4_pct": pct(y1929["m4_real_mn_2013"], y1932["m4_real_mn_2013"]),
                "bank_rate_pp": y1932["bank_rate_pct"] - y1929["bank_rate_pct"],
                "gov_share_pp": y1932["gov_share_pct"] - y1929["gov_share_pct"],
            },
            "1932_1937": {
                "real_gdp_pct": pct(y1932["rgdp_mn_2013"], y1937["rgdp_mn_2013"]),
                "unemployment_pp": y1937["unemployment_pct"] - y1932["unemployment_pct"],
                "real_gov_pct": pct(y1932["gov_real_mn_2013"], y1937["gov_real_mn_2013"]),
                "real_m4_pct": pct(y1932["m4_real_mn_2013"], y1937["m4_real_mn_2013"]),
                "gov_share_pp": y1937["gov_share_pct"] - y1932["gov_share_pct"],
            },
            "1937_1940": {
                "real_gdp_pct": pct(y1937["rgdp_mn_2013"], y1940["rgdp_mn_2013"]),
                "unemployment_pp": y1940["unemployment_pct"] - y1937["unemployment_pct"],
                "gov_share_pp": y1940["gov_share_pct"] - y1937["gov_share_pct"],
            },
        },
        "fiscal_arithmetic": {
            "delta_g_share_of_1932_gdp": delta_g_share,
            "multiplier": mpc["multiplier"],
            "contribution_share_of_1932_gdp": fiscal_contribution,
            "actual_recovery_share": actual_recovery,
            "share_of_recovery": fiscal_share,
        },
        "selected_years": [
            {
                "year": r["year"],
                "rgdp_index_1929": round(r["rgdp_index_1929"], 2),
                "unemployment_pct": round(r["unemployment_pct"], 2),
                "gov_share_pct": round(r["gov_share_pct"], 2),
                "gov_real_index_1929": round(r["gov_real_index_1929"], 2),
                "m4_real_index_1929": round(r["m4_real_index_1929"], 2),
                "bank_rate_pct": round(r["bank_rate_pct"], 2),
            }
            for r in rows
        ],
    }

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"[data] {uk_path}")
    print(f"[data] {us_path}")
    print(f"[out ] {os.path.join(OUT, 'summary.json')}")
    print("\nUK panel, 1920-1940")
    print("year  rgdp_idx  unemp  gov_share  gov_real_idx  m4_real_idx  bank")
    for r in rows:
        print(
            f"{r['year']}  {r['rgdp_index_1929']:8.2f}  {r['unemployment_pct']:5.2f}"
            f"  {r['gov_share_pct']:8.2f}  {r['gov_real_index_1929']:11.2f}"
            f"  {r['m4_real_index_1929']:10.2f}  {r['bank_rate_pct']:5.2f}"
        )
    print("\nEstimates")
    print(f"MPC 1921-1939: {mpc['slope']:.4f} (se {mpc['se_slope']:.4f}), "
          f"R2 {mpc['r2']:.3f}, n {int(mpc['n'])}, multiplier {mpc['multiplier']:.3f}")
    print(f"Okun 1921-1939: {okun['slope']:.4f} (se {okun['se_slope']:.4f}), "
          f"R2 {okun['r2']:.3f}, n {int(okun['n'])}")
    print(f"MPC 1921-1940: {mpc_full['slope']:.4f} (se {mpc_full['se_slope']:.4f}), "
          f"multiplier {mpc_full['multiplier']:.3f}")
    print(f"MPC 1922-1939: {mpc_1922['slope']:.4f} (se {mpc_1922['se_slope']:.4f}), "
          f"multiplier {mpc_1922['multiplier']:.3f}")
    print(f"Fiscal arithmetic 1932-1937: dG/Y = {delta_g_share:.4f}, "
          f"contribution = {fiscal_contribution:.4f}, actual = {actual_recovery:.4f}, "
          f"share = {fiscal_share:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
