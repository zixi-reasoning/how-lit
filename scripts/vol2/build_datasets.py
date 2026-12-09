#!/usr/bin/env python3
"""Build the chapter-2 wheat price and wage tables from public workbooks.

Sources
-------
Bank of England, *A Millennium of Macroeconomic Data for the UK*,
sheet ``A47. Wages and prices``:
  - ``Composite Average Weekly Earnings series``, pounds per week;
  - ``Consumer Price Index (CPI) - preferred measure``, index 2015 = 100.

Gregory Clark, *Prices of 22 domestic farm products, 1500-1914*,
sheet ``Sheet1``:
  - ``Wheat (s./bu.)``, shillings per bushel.

The merged annual panel covers 1700-1913 with no missing values.  The
20-year bins are arithmetic means of the annual levels; volatility is the
standard deviation of annual log changes, in percent.

Run:
    python3 scripts/vol2/build_datasets.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
os.makedirs(DATA, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

START = 1700
END = 1913
BINS = [
    (1700, 1719), (1720, 1739), (1740, 1759), (1760, 1779),
    (1780, 1799), (1800, 1819), (1820, 1839), (1840, 1859),
    (1860, 1879), (1880, 1899), (1900, 1913),
]


def read_wages_and_prices() -> pd.DataFrame:
    """Read the A47 sheet and keep year, weekly earnings, and CPI."""
    path = os.path.join(RAW, "boe-millennium.xlsx")
    frame = pd.read_excel(
        path, sheet_name="A47. Wages and prices", header=None, skiprows=6
    )
    frame = frame[[0, 1, 3]].copy()
    frame.columns = ["year", "weekly_earnings_gbp", "cpi_2015"]
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame = frame.dropna(subset=["year"])
    frame["year"] = frame["year"].astype(int)
    for column in ["weekly_earnings_gbp", "cpi_2015"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    # The workbook stores the 2015=100 index as a decimal fraction
    # (1700 = 0.774667).  Rescale to the conventional 77.47.
    frame["cpi_2015"] = frame["cpi_2015"] * 100.0
    return frame.dropna(subset=["weekly_earnings_gbp", "cpi_2015"])


def read_wheat() -> pd.DataFrame:
    """Read the Clark farm-price workbook and keep the wheat column."""
    path = os.path.join(RAW, "farm2002.xls")
    frame = pd.read_excel(path, sheet_name="Sheet1")
    frame = frame[["Unnamed: 0", "Wheat (s./bu.)"]].copy()
    frame.columns = ["year", "wheat_s_per_bu"]
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame["wheat_s_per_bu"] = pd.to_numeric(
        frame["wheat_s_per_bu"], errors="coerce"
    )
    return frame.dropna()


def build_panel() -> pd.DataFrame:
    frame = read_wages_and_prices().merge(read_wheat(), on="year", how="inner")
    frame = frame[(frame.year >= START) & (frame.year <= END)].copy()
    frame = frame.sort_values("year").reset_index(drop=True)
    if frame[["weekly_earnings_gbp", "cpi_2015", "wheat_s_per_bu"]].isna().any().any():
        raise ValueError("merged panel contains missing values")
    if len(frame) != END - START + 1:
        raise ValueError(f"expected {END - START + 1} years, got {len(frame)}")

    frame["wheat_gbp_per_bu"] = frame["wheat_s_per_bu"] / 20.0
    frame["real_wheat_2015_gbp_per_bu"] = (
        frame["wheat_gbp_per_bu"] / (frame["cpi_2015"] / 100.0)
    )
    frame["real_wheat_idx_1700"] = (
        frame["real_wheat_2015_gbp_per_bu"]
        / frame.loc[frame.year == START, "real_wheat_2015_gbp_per_bu"].iloc[0]
        * 100.0
    )
    frame["wheat_wage_bu_per_week"] = (
        frame["weekly_earnings_gbp"] / frame["wheat_gbp_per_bu"]
    )
    frame["dlog_real_wheat_pct"] = (
        np.log(frame["real_wheat_2015_gbp_per_bu"]).diff() * 100.0
    )
    frame["dlog_wheat_wage_pct"] = (
        np.log(frame["wheat_wage_bu_per_week"]).diff() * 100.0
    )
    return frame


def decadal_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start, end in BINS:
        part = frame[(frame.year >= start) & (frame.year <= end)]
        rows.append(
            {
                "period_start": start,
                "period_end": end,
                "n_years": len(part),
                "wheat_s_per_bu": part["wheat_s_per_bu"].mean(),
                "cpi_2015": part["cpi_2015"].mean(),
                "real_wheat_idx_1700": part["real_wheat_idx_1700"].mean(),
                "weekly_earnings_shillings": part["weekly_earnings_gbp"].mean() * 20.0,
                "wheat_wage_bu_per_week": part["wheat_wage_bu_per_week"].mean(),
                "price_vol_pct": part["dlog_real_wheat_pct"].std(),
                "wage_vol_pct": part["dlog_wheat_wage_pct"].std(),
            }
        )
    return pd.DataFrame(rows)


def period_stats(frame: pd.DataFrame, start: int, end: int) -> dict:
    part = frame[(frame.year >= start) & (frame.year <= end)]
    return {
        "start": start,
        "end": end,
        "n_years": int(len(part)),
        "wheat_s_per_bu": round(float(part.wheat_s_per_bu.mean()), 4),
        "real_wheat_idx_1700": round(float(part.real_wheat_idx_1700.mean()), 4),
        "weekly_earnings_shillings": round(
            float(part.weekly_earnings_gbp.mean() * 20.0), 4
        ),
        "wheat_wage_bu_per_week": round(
            float(part.wheat_wage_bu_per_week.mean()), 4
        ),
        "price_vol_pct": round(float(part.dlog_real_wheat_pct.std()), 4),
        "wage_vol_pct": round(float(part.dlog_wheat_wage_pct.std()), 4),
    }


def main() -> int:
    frame = build_panel()
    table = decadal_table(frame)

    frame.to_csv(os.path.join(DATA, "wheat_1700_1913.csv"), index=False)
    table.to_csv(os.path.join(DATA, "wheat_20year.csv"), index=False)

    min_row = frame.loc[frame.wheat_wage_bu_per_week.idxmin()]
    max_row = frame.loc[frame.wheat_wage_bu_per_week.idxmax()]
    summary = {
        "start": START,
        "end": END,
        "n_years": int(len(frame)),
        "missing_values": 0,
        "columns": list(frame.columns),
        "periods": {
            "1700-1799": period_stats(frame, 1700, 1799),
            "1800-1845": period_stats(frame, 1800, 1845),
            "1846-1870": period_stats(frame, 1846, 1870),
            "1871-1913": period_stats(frame, 1871, 1913),
        },
        "wheat_wage_min": {
            "year": int(min_row.year),
            "value": round(float(min_row.wheat_wage_bu_per_week), 4),
        },
        "wheat_wage_max": {
            "year": int(max_row.year),
            "value": round(float(max_row.wheat_wage_bu_per_week), 4),
        },
        "first_year": {
            "wheat_s_per_bu": round(float(frame.wheat_s_per_bu.iloc[0]), 4),
            "real_wheat_idx_1700": round(float(frame.real_wheat_idx_1700.iloc[0]), 4),
            "wheat_wage_bu_per_week": round(
                float(frame.wheat_wage_bu_per_week.iloc[0]), 4
            ),
        },
        "last_year": {
            "wheat_s_per_bu": round(float(frame.wheat_s_per_bu.iloc[-1]), 4),
            "real_wheat_idx_1700": round(float(frame.real_wheat_idx_1700.iloc[-1]), 4),
            "wheat_wage_bu_per_week": round(
                float(frame.wheat_wage_bu_per_week.iloc[-1]), 4
            ),
        },
        "corr_log_real_wheat_log_wheat_wage": round(
            float(
                np.corrcoef(
                    np.log(frame.real_wheat_2015_gbp_per_bu),
                    np.log(frame.wheat_wage_bu_per_week),
                )[0, 1]
            ),
            4,
        ),
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"[data] {len(frame)} annual rows, {START}-{END}")
    print(table.round(2).to_string(index=False))
    print(json.dumps(summary["periods"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
