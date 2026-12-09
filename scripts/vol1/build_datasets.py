#!/usr/bin/env python3
"""Clean the downloaded workbooks into the small tables used in volume one.

No number in the book's "自己动手" sections is typed by hand: every
value below is read from one of the four raw workbooks, or computed
from those readings.  The cleaned tables are written to
scripts/vol1/data/ and are small enough to inspect in a diff.

Run:
    python3 scripts/vol1/build_datasets.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import openpyxl
import pandas as pd
import xlrd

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
            f"missing {path}; run python3 scripts/vol1/fetch_data.py first"
        )
    return path


def read_clark_annual() -> dict[int, dict[str, float]]:
    path = require(os.path.join(RAW, "england-nni-2015.xlsx"))
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Annual"]
    out: dict[int, dict[str, float]] = {}
    for row in ws.iter_rows(min_row=3, values_only=True):
        year = row[0]
        if not isinstance(year, (int, float)):
            continue
        out[int(year)] = {
            "population_england_m": row[2],
            "farm_wage_d_per_day": row[4],
            "average_wage_d_per_day": row[6],
            "work_days_per_year": row[7],
            "land_rent_million": row[9],
            "net_national_income_million": row[14],
            "cost_of_living_index": row[18],
        }
    return out


def read_clark_wheat() -> dict[int, float]:
    path = require(os.path.join(RAW, "farm2002.xls"))
    book = xlrd.open_workbook(path)
    sh = book.sheet_by_index(0)
    out: dict[int, float] = {}
    for r in range(1, sh.nrows):
        year = sh.cell_value(r, 0)
        wheat = sh.cell_value(r, 6)
        if isinstance(year, float) and isinstance(wheat, float) and wheat > 0:
            out[int(year)] = wheat
    return out


def read_boe_series() -> dict[int, dict[str, float]]:
    path = require(os.path.join(RAW, "boe-millennium.xlsx"))
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: dict[int, dict[str, float]] = defaultdict(dict)

    def absorb(sheet: str, column: int, key: str) -> None:
        ws = wb[sheet]
        for row in ws.iter_rows(min_row=7, values_only=True):
            year = row[0]
            value = row[column] if column < len(row) else None
            if isinstance(year, (int, float)) and isinstance(value, (int, float)):
                out[int(year)][key] = float(value)

    absorb("A48. Real Earnings ", 1, "real_earnings_index_1900")
    absorb("A50. Employment & unemployment", 1, "employment_thousands")
    absorb("A54. Hours worked", 47, "weekly_hours")
    absorb("A54. Hours worked", 48, "annual_hours")
    absorb("A8. UK Real GDP(A)", 3, "real_gdp_million_2013")
    absorb("A47. Wages and prices", 1, "weekly_earnings_gbp")
    absorb("A47. Wages and prices", 3, "cpi_2015")
    return dict(out)


def pct_change(first: float, last: float) -> float:
    return 100.0 * (last / first - 1.0)


def cagr(first: float, last: float, years: int) -> float:
    return 100.0 * ((last / first) ** (1.0 / years) - 1.0)


def decadal_mean(df: pd.DataFrame, start: int, end: int, cols: list[str]) -> pd.DataFrame:
    frame = df[(df["year"] >= start) & (df["year"] <= end)].copy()
    frame["decade"] = (frame["year"] // 10) * 10
    grouped = frame.groupby("decade")[cols].mean().reset_index()
    counts = frame.groupby("decade")["year"].count().reset_index(name="n_years")
    return grouped.merge(counts, on="decade")


def build_smith(clark: dict, wheat: dict) -> pd.DataFrame:
    rows = []
    for year in range(1700, 1801):
        c = clark.get(year, {})
        w = wheat.get(year)
        if not c or w is None:
            continue
        wage = c.get("farm_wage_d_per_day")
        days = c.get("work_days_per_year")
        if not wage or not days:
            continue
        rows.append(
            {
                "year": year,
                "wheat_s_per_bu": w,
                "farm_wage_d_per_day": wage,
                "work_days_per_year": days,
                "bushels_per_day_wage": (wage / 12.0) / w,
                "annual_wheat_bushels": (wage * days / 12.0) / w,
                "population_england_m": c.get("population_england_m"),
                "land_rent_million": c.get("land_rent_million"),
                "net_national_income_million": c.get("net_national_income_million"),
                "cost_of_living_index": c.get("cost_of_living_index"),
            }
        )
    return pd.DataFrame(rows)


def build_ricardo(clark: dict, wheat: dict) -> pd.DataFrame:
    rows = []
    for year in range(1770, 1821):
        c = clark.get(year, {})
        w = wheat.get(year)
        if not c or w is None:
            continue
        wage = c.get("farm_wage_d_per_day")
        days = c.get("work_days_per_year")
        nni = c.get("net_national_income_million")
        rent = c.get("land_rent_million")
        if not wage or not days or not nni or not rent:
            continue
        rows.append(
            {
                "year": year,
                "wheat_s_per_bu": w,
                "farm_wage_d_per_day": wage,
                "work_days_per_year": days,
                "bushels_per_day_wage": (wage / 12.0) / w,
                "annual_wheat_bushels": (wage * days / 12.0) / w,
                "land_rent_million": rent,
                "net_national_income_million": nni,
                "rent_share_pct": 100.0 * rent / nni,
                "population_england_m": c.get("population_england_m"),
                "cost_of_living_index": c.get("cost_of_living_index"),
            }
        )
    return pd.DataFrame(rows)


def build_marx(boe: dict) -> pd.DataFrame:
    rows = []
    for year in range(1855, 1901):
        b = boe.get(year, {})
        need = (
            "real_earnings_index_1900",
            "weekly_hours",
            "annual_hours",
            "real_gdp_million_2013",
            "employment_thousands",
        )
        if not all(k in b for k in need):
            continue
        gdp = b["real_gdp_million_2013"]
        emp = b["employment_thousands"]
        hours = b["annual_hours"]
        rows.append(
            {
                "year": year,
                "real_earnings_index_1900": b["real_earnings_index_1900"],
                "weekly_hours": b["weekly_hours"],
                "annual_hours": hours,
                "real_gdp_million_2013": gdp,
                "employment_thousands": emp,
                "output_per_worker_2013gbp": 1e6 * gdp / (1e3 * emp),
                "output_per_hour_2013gbp": 1e6 * gdp / (1e3 * emp * hours),
                "weekly_earnings_gbp": b.get("weekly_earnings_gbp"),
                "cpi_2015": b.get("cpi_2015"),
            }
        )
    df = pd.DataFrame(rows)
    df["real_earnings_idx1855"] = (
        100.0 * df["real_earnings_index_1900"] / df["real_earnings_index_1900"].iloc[0]
    )
    for col in [
        "real_earnings_index_1900",
        "output_per_worker_2013gbp",
        "output_per_hour_2013gbp",
    ]:
        df[col.replace("_1900", "_idx1855").replace("_2013gbp", "_idx1855")] = (
            100.0 * df[col] / df[col].iloc[0]
        )
    return df


def main() -> int:
    clark = read_clark_annual()
    wheat = read_clark_wheat()
    boe = read_boe_series()

    smith = build_smith(clark, wheat)
    ricardo = build_ricardo(clark, wheat)
    marx = build_marx(boe)

    smith.to_csv(os.path.join(DATA, "smith_1700_1800.csv"), index=False)
    ricardo.to_csv(os.path.join(DATA, "ricardo_1770_1820.csv"), index=False)
    marx.to_csv(os.path.join(DATA, "marx_1855_1900.csv"), index=False)

    smith_dec = decadal_mean(
        smith,
        1700,
        1799,
        [
            "wheat_s_per_bu",
            "farm_wage_d_per_day",
            "bushels_per_day_wage",
            "population_england_m",
        ],
    )
    ricardo_dec = decadal_mean(
        ricardo,
        1770,
        1820,
        [
            "wheat_s_per_bu",
            "farm_wage_d_per_day",
            "bushels_per_day_wage",
            "land_rent_million",
            "rent_share_pct",
            "population_england_m",
        ],
    )
    marx_dec = decadal_mean(
        marx,
        1855,
        1900,
        [
            "real_earnings_index_1900",
            "weekly_hours",
            "output_per_worker_2013gbp",
            "output_per_hour_2013gbp",
        ],
    )

    smith_dec.to_csv(os.path.join(DATA, "smith_decadal.csv"), index=False)
    ricardo_dec.to_csv(os.path.join(DATA, "ricardo_decadal.csv"), index=False)
    marx_dec.to_csv(os.path.join(DATA, "marx_decadal.csv"), index=False)

    # summary numbers used in the prose
    s_first, s_last = smith.iloc[0], smith.iloc[-1]
    r_1770 = ricardo[ricardo.year == 1770].iloc[0]
    r_1815 = ricardo[ricardo.year == 1815].iloc[0]
    r_1820 = ricardo[ricardo.year == 1820].iloc[0]
    m_first, m_last = marx.iloc[0], marx.iloc[-1]

    summary = {
        "access_date": ACCESS_DATE,
        "smith": {
            "years": [int(s_first.year), int(s_last.year)],
            "n_years": int(len(smith)),
            "wheat_first_last": [s_first.wheat_s_per_bu, s_last.wheat_s_per_bu],
            "wheat_change_pct": pct_change(s_first.wheat_s_per_bu, s_last.wheat_s_per_bu),
            "bushels_per_day_wage_first_last": [
                s_first.bushels_per_day_wage,
                s_last.bushels_per_day_wage,
            ],
            "bushels_change_pct": pct_change(
                s_first.bushels_per_day_wage, s_last.bushels_per_day_wage
            ),
            "population_first_last_m": [
                s_first.population_england_m,
                s_last.population_england_m,
            ],
            "population_change_pct": pct_change(
                s_first.population_england_m, s_last.population_england_m
            ),
            "wheat_peak": {
                "year": int(smith.loc[smith.wheat_s_per_bu.idxmax(), "year"]),
                "value": float(smith.wheat_s_per_bu.max()),
            },
            "wage_peak": {
                "year": int(smith.loc[smith.farm_wage_d_per_day.idxmax(), "year"]),
                "value": float(smith.farm_wage_d_per_day.max()),
            },
        },
        "ricardo": {
            "years": [int(ricardo.year.min()), int(ricardo.year.max())],
            "n_years": int(len(ricardo)),
            "wheat_1770_1815": [r_1770.wheat_s_per_bu, r_1815.wheat_s_per_bu],
            "wheat_change_pct_1770_1815": pct_change(
                r_1770.wheat_s_per_bu, r_1815.wheat_s_per_bu
            ),
            "rent_share_1770_1815": [r_1770.rent_share_pct, r_1815.rent_share_pct],
            "rent_share_1820": float(r_1820.rent_share_pct),
            "bushels_1770_1815": [
                r_1770.bushels_per_day_wage,
                r_1815.bushels_per_day_wage,
            ],
            "bushels_change_pct_1770_1815": pct_change(
                r_1770.bushels_per_day_wage, r_1815.bushels_per_day_wage
            ),
            "wheat_peak": {
                "year": int(ricardo.loc[ricardo.wheat_s_per_bu.idxmax(), "year"]),
                "value": float(ricardo.wheat_s_per_bu.max()),
            },
            "rent_share_peak": {
                "year": int(ricardo.loc[ricardo.rent_share_pct.idxmax(), "year"]),
                "value": float(ricardo.rent_share_pct.max()),
            },
        },
        "marx": {
            "years": [int(m_first.year), int(m_last.year)],
            "n_years": int(len(marx)),
            "real_earnings_first_last": [
                m_first.real_earnings_index_1900,
                m_last.real_earnings_index_1900,
            ],
            "real_earnings_change_pct": pct_change(
                m_first.real_earnings_index_1900, m_last.real_earnings_index_1900
            ),
            "weekly_hours_first_last": [m_first.weekly_hours, m_last.weekly_hours],
            "weekly_hours_change_pct": pct_change(
                m_first.weekly_hours, m_last.weekly_hours
            ),
            "output_per_worker_first_last": [
                m_first.output_per_worker_2013gbp,
                m_last.output_per_worker_2013gbp,
            ],
            "output_per_worker_change_pct": pct_change(
                m_first.output_per_worker_2013gbp,
                m_last.output_per_worker_2013gbp,
            ),
            "output_per_hour_first_last": [
                m_first.output_per_hour_2013gbp,
                m_last.output_per_hour_2013gbp,
            ],
            "output_per_hour_change_pct": pct_change(
                m_first.output_per_hour_2013gbp, m_last.output_per_hour_2013gbp
            ),
            "output_per_worker_cagr_pct": cagr(
                m_first.output_per_worker_2013gbp,
                m_last.output_per_worker_2013gbp,
                int(m_last.year - m_first.year),
            ),
            "real_earnings_cagr_pct": cagr(
                m_first.real_earnings_index_1900,
                m_last.real_earnings_index_1900,
                int(m_last.year - m_first.year),
            ),
            "output_per_hour_cagr_pct": cagr(
                m_first.output_per_hour_2013gbp,
                m_last.output_per_hour_2013gbp,
                int(m_last.year - m_first.year),
            ),
        },
    }

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nwrote")
    for name in [
        "smith_1700_1800.csv",
        "smith_decadal.csv",
        "ricardo_1770_1820.csv",
        "ricardo_decadal.csv",
        "marx_1855_1900.csv",
        "marx_decadal.csv",
    ]:
        path = os.path.join(DATA, name)
        print(f"  {path}  {sum(1 for _ in open(path)) - 1} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
