#!/usr/bin/env python3
"""Build the state-level minimum-wage and restaurant-employment panel.

Inputs (downloaded by fetch_data.py):

- raw/qcew_722_YYYY.csv: BLS QCEW annual averages, private ownership,
  NAICS 722, all areas.  We keep state totals (area_fips ends in 000).
- raw/dol_minwage_history.html: DOL state minimum-wage table.

Outputs:

- data/state_minwage_restaurant_2017_2024.csv
- data/state_changes_2019_2024.csv
- data/quartiles_2019_2024.csv
- data/qcew_2025_check.csv

Cleaning rules are documented in scripts/vol5/README.md.  No values are
imputed, interpolated or simulated.

Run:
    python3 scripts/vol5/build_dataset.py
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
DATA = os.path.join(HERE, "data")
YEARS = range(2017, 2025)
FEDERAL = 7.25

# FIPS state code (area_fips prefix), postal abbreviation, census region.
STATES = {
    "01000": ("Alabama", "AL", "South"),
    "02000": ("Alaska", "AK", "West"),
    "04000": ("Arizona", "AZ", "West"),
    "05000": ("Arkansas", "AR", "South"),
    "06000": ("California", "CA", "West"),
    "08000": ("Colorado", "CO", "West"),
    "09000": ("Connecticut", "CT", "Northeast"),
    "10000": ("Delaware", "DE", "South"),
    "11000": ("District of Columbia", "DC", "South"),
    "12000": ("Florida", "FL", "South"),
    "13000": ("Georgia", "GA", "South"),
    "15000": ("Hawaii", "HI", "West"),
    "16000": ("Idaho", "ID", "West"),
    "17000": ("Illinois", "IL", "Midwest"),
    "18000": ("Indiana", "IN", "Midwest"),
    "19000": ("Iowa", "IA", "Midwest"),
    "20000": ("Kansas", "KS", "Midwest"),
    "21000": ("Kentucky", "KY", "South"),
    "22000": ("Louisiana", "LA", "South"),
    "23000": ("Maine", "ME", "Northeast"),
    "24000": ("Maryland", "MD", "South"),
    "25000": ("Massachusetts", "MA", "Northeast"),
    "26000": ("Michigan", "MI", "Midwest"),
    "27000": ("Minnesota", "MN", "Midwest"),
    "28000": ("Mississippi", "MS", "South"),
    "29000": ("Missouri", "MO", "Midwest"),
    "30000": ("Montana", "MT", "West"),
    "31000": ("Nebraska", "NE", "Midwest"),
    "32000": ("Nevada", "NV", "West"),
    "33000": ("New Hampshire", "NH", "Northeast"),
    "34000": ("New Jersey", "NJ", "Northeast"),
    "35000": ("New Mexico", "NM", "West"),
    "36000": ("New York", "NY", "Northeast"),
    "37000": ("North Carolina", "NC", "South"),
    "38000": ("North Dakota", "ND", "Midwest"),
    "39000": ("Ohio", "OH", "Midwest"),
    "40000": ("Oklahoma", "OK", "South"),
    "41000": ("Oregon", "OR", "West"),
    "42000": ("Pennsylvania", "PA", "Northeast"),
    "44000": ("Rhode Island", "RI", "Northeast"),
    "45000": ("South Carolina", "SC", "South"),
    "46000": ("South Dakota", "SD", "Midwest"),
    "47000": ("Tennessee", "TN", "South"),
    "48000": ("Texas", "TX", "South"),
    "49000": ("Utah", "UT", "West"),
    "50000": ("Vermont", "VT", "Northeast"),
    "51000": ("Virginia", "VA", "South"),
    "53000": ("Washington", "WA", "West"),
    "54000": ("West Virginia", "WV", "South"),
    "55000": ("Wisconsin", "WI", "Midwest"),
    "56000": ("Wyoming", "WY", "West"),
}
NAME_TO_FIPS = {name: fips for fips, (name, _, _) in STATES.items()}


def parse_minwage(cell: object) -> float:
    """Return the effective state minimum wage from a DOL table cell.

    Cells contain plain numbers, ranges (Nevada, Minnesota), two-tier rates
    (Oklahoma), and footnotes.  We take the largest number in the cell,
    which is the higher/standard tier, then apply the federal floor.
    """
    text = str(cell).replace("$", "").replace(",", "")
    numbers = [float(x) for x in re.findall(r"\d+\.\d+|\d+", text)]
    if not numbers:
        return FEDERAL
    return round(max(max(numbers), FEDERAL), 2)


def read_minwage() -> pd.DataFrame:
    tables = pd.read_html(os.path.join(RAW, "dol_minwage_history.html"))
    # Table 4 covers 2014-2019; table 5 covers 2020-2024.
    rows: list[tuple[str, int, str]] = []
    for table, years in ((tables[4], range(2017, 2020)), (tables[5], range(2020, 2025))):
        for _, row in table.iterrows():
            state = str(row["State or other jurisdiction"]).strip()
            if state == "Federal (FLSA)" or state.startswith("State or"):
                continue
            for year in years:
                rows.append((state, year, str(row[str(year)])))
    frame = pd.DataFrame(rows, columns=["state", "year", "raw"])
    frame["minwage"] = frame["raw"].map(parse_minwage)
    frame["area_fips"] = frame["state"].map(NAME_TO_FIPS)
    frame = frame.dropna(subset=["area_fips"]).copy()
    return frame[["area_fips", "state", "year", "minwage"]]


def read_qcew(year: int) -> pd.DataFrame:
    path = os.path.join(RAW, f"qcew_722_{year}.csv")
    frame = pd.read_csv(path, dtype={"area_fips": str})
    frame = frame[
        (frame["own_code"] == 5)
        & (frame["agglvl_code"] == 55)
        & (frame["industry_code"].astype(str) == "722")
        & (frame["area_fips"].isin(STATES))
    ].copy()
    frame["year"] = int(year)
    frame["disclosure_code"] = frame["disclosure_code"].fillna("").astype(str)
    frame.loc[frame["disclosure_code"].str.contains("N"), "annual_avg_emplvl"] = np.nan
    frame = frame.rename(
        columns={
            "annual_avg_emplvl": "employment",
            "annual_avg_estabs": "establishments",
            "avg_annual_pay": "avg_annual_pay",
        }
    )
    return frame[
        ["area_fips", "year", "employment", "establishments", "avg_annual_pay", "disclosure_code"]
    ]


def main() -> int:
    os.makedirs(DATA, exist_ok=True)
    minwage = read_minwage()
    qcew = pd.concat([read_qcew(year) for year in range(2017, 2026)], ignore_index=True)

    panel = qcew.merge(minwage, on=["area_fips", "year"], how="left")
    panel["state"] = panel["area_fips"].map(lambda x: STATES[x][0])
    panel["abbrev"] = panel["area_fips"].map(lambda x: STATES[x][1])
    panel["region"] = panel["area_fips"].map(lambda x: STATES[x][2])
    panel["log_minwage"] = np.log(panel["minwage"])
    panel["log_employment"] = np.log(panel["employment"])

    main = panel[panel["year"].isin(YEARS)].copy()
    main = main.sort_values(["area_fips", "year"]).reset_index(drop=True)
    assert main.shape[0] == 51 * 8, main.shape
    assert main["employment"].notna().all(), "missing employment in 2017-2024"
    assert main["minwage"].notna().all(), "missing minimum wage in 2017-2024"
    assert (main["minwage"] >= FEDERAL - 1e-9).all()

    columns = [
        "area_fips",
        "state",
        "abbrev",
        "region",
        "year",
        "minwage",
        "log_minwage",
        "employment",
        "log_employment",
        "establishments",
        "avg_annual_pay",
    ]
    main[columns].to_csv(
        os.path.join(DATA, "state_minwage_restaurant_2017_2024.csv"), index=False
    )

    wide_mw = main.pivot(index="area_fips", columns="year", values="minwage")
    wide_emp = main.pivot(index="area_fips", columns="year", values="employment")
    changes = pd.DataFrame(
        {
            "area_fips": list(wide_mw.index),
            "state": [STATES[f][0] for f in wide_mw.index],
            "abbrev": [STATES[f][1] for f in wide_mw.index],
            "region": [STATES[f][2] for f in wide_mw.index],
            "minwage_2019": wide_mw[2019],
            "minwage_2024": wide_mw[2024],
            "employment_2019": wide_emp[2019],
            "employment_2020": wide_emp[2020],
            "employment_2021": wide_emp[2021],
            "employment_2024": wide_emp[2024],
        }
    )
    changes["delta_minwage"] = changes["minwage_2024"] - changes["minwage_2019"]
    changes["delta_log_minwage"] = np.log(changes["minwage_2024"]) - np.log(
        changes["minwage_2019"]
    )
    changes["log_emp_2019"] = np.log(changes["employment_2019"])
    changes["log_emp_2024"] = np.log(changes["employment_2024"])
    changes["delta_log_emp"] = changes["log_emp_2024"] - changes["log_emp_2019"]
    changes["shock_2020"] = np.log(changes["employment_2020"]) - changes["log_emp_2019"]
    changes["recovery_2021_2024"] = np.log(changes["employment_2024"]) - np.log(
        changes["employment_2021"]
    )
    changes["delta_log_minwage_2021_2024"] = np.log(changes["minwage_2024"]) - np.log(
        wide_mw[2021]
    )
    changes["log_emp_2021"] = np.log(changes["employment_2021"])
    changes["weight_2019"] = changes["employment_2019"]
    changes = changes.sort_values("delta_log_minwage", ascending=False)
    changes.to_csv(os.path.join(DATA, "state_changes_2019_2024.csv"), index=False)

    changes["quartile"] = pd.qcut(
        changes["delta_log_minwage"].rank(method="first"),
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
    )
    quartiles = (
        changes.groupby("quartile", observed=True)
        .agg(
            states=("state", "size"),
            mean_delta_minwage=("delta_minwage", "mean"),
            mean_delta_log_minwage=("delta_log_minwage", "mean"),
            mean_delta_log_emp=("delta_log_emp", "mean"),
            mean_shock_2020=("shock_2020", "mean"),
            employment_2019=("employment_2019", "sum"),
        )
        .reset_index()
    )
    quartiles.to_csv(os.path.join(DATA, "quartiles_2019_2024.csv"), index=False)

    check_2025 = panel[panel["year"] == 2025].copy()
    check_2025.to_csv(os.path.join(DATA, "qcew_2025_check.csv"), index=False)

    print(f"panel rows: {len(main):,}; states: {main['area_fips'].nunique()}")
    print(f"years: {main['year'].min()}-{main['year'].max()}")
    print(f"2025 rows: {len(check_2025)}; nondisclosed: {check_2025['employment'].isna().sum()}")
    print(changes[["abbrev", "minwage_2019", "minwage_2024", "delta_minwage"]].head(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
