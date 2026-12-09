#!/usr/bin/env python3
"""Estimate the minimum-wage / restaurant-employment exercise.

The design is deliberately simple and deliberately fragile:

- a long difference from 2019 to 2024, with treatment intensity equal to
  the log change in the state minimum wage;
- the same long difference weighted by 2019 restaurant employment;
- a two-way fixed-effects panel over 2019-2024;
- a continuous-treatment event study over 2017-2024, with 2019 as the
  base year and state-clustered standard errors;
- a binary event study comparing the top and bottom quartiles of minimum
  wage growth.

The point is not to produce a definitive causal estimate.  The point is
to show how the same table changes its answer when the comparison window,
the weights or the pandemic control change.

Run:
    python3 scripts/vol5/estimate.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")


def fit(formula: str, data: pd.DataFrame, cluster: str | None = None, weights: str | None = None):
    if weights is None:
        model = smf.ols(formula, data=data)
    else:
        model = smf.wls(formula, data=data, weights=data[weights])
    if cluster is None:
        return model.fit(cov_type="HC1")
    return model.fit(cov_type="cluster", cov_kwds={"groups": data[cluster]})


def row(model, term: str, label: str, note: str = "") -> dict:
    return {
        "model": label,
        "term": term,
        "coef": float(model.params[term]),
        "se": float(model.bse[term]),
        "p": float(model.pvalues[term]),
        "ci_low": float(model.conf_int().loc[term, 0]),
        "ci_high": float(model.conf_int().loc[term, 1]),
        "n": int(model.nobs),
        "r2": float(model.rsquared),
        "note": note,
    }


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    panel = pd.read_csv(
        os.path.join(DATA, "state_minwage_restaurant_2017_2024.csv"),
        dtype={"area_fips": str},
    )
    changes = pd.read_csv(
        os.path.join(DATA, "state_changes_2019_2024.csv"),
        dtype={"area_fips": str},
    )
    if "quartile" not in changes:
        changes["quartile"] = pd.qcut(
            changes["delta_log_minwage"].rank(method="first"),
            4,
            labels=["Q1", "Q2", "Q3", "Q4"],
        )
    changes["high"] = (changes["quartile"] == "Q4").astype(int)
    changes["low"] = (changes["quartile"] == "Q1").astype(int)

    estimates: list[dict] = []
    specs = [
        ("delta_log_emp ~ delta_log_minwage", None, "LD, unweighted", "no controls"),
        (
            "delta_log_emp ~ delta_log_minwage + log_emp_2019",
            None,
            "LD, unweighted, size control",
            "controls for 2019 log employment",
        ),
        (
            "delta_log_emp ~ delta_log_minwage",
            "weight_2019",
            "LD, weighted",
            "weights: 2019 restaurant employment",
        ),
        (
            "delta_log_emp ~ delta_log_minwage + log_emp_2019",
            "weight_2019",
            "LD, weighted, size control",
            "weights: 2019 restaurant employment",
        ),
        (
            "delta_log_emp ~ delta_log_minwage + log_emp_2019 + shock_2020",
            "weight_2019",
            "LD, weighted, size and 2020 shock",
            "shock_2020 = log employment change 2019-2020",
        ),
        (
            "delta_log_emp ~ delta_log_minwage + log_emp_2019 + C(region)",
            "weight_2019",
            "LD, weighted, size and region",
            "four census regions",
        ),
        (
            "recovery_2021_2024 ~ delta_log_minwage_2021_2024 + log_emp_2021",
            "weight_2019",
            "LD, 2021-2024 recovery",
            "outcome starts in 2021; not comparable to 2019-2024",
        ),
    ]
    for formula, weight, label, note in specs:
        model = fit(formula, changes, weights=weight)
        term = "delta_log_minwage" if "delta_log_minwage" in model.params else "delta_log_minwage_2021_2024"
        estimates.append(row(model, term, label, note))

    subset = changes[(changes["high"] == 1) | (changes["low"] == 1)].copy()
    for controls in ("", " + shock_2020"):
        model = fit(
            "delta_log_emp ~ high + log_emp_2019" + controls,
            subset,
            weights="weight_2019",
        )
        estimates.append(
            row(
                model,
                "high",
                "LD, top vs bottom quartile" + (" + shock" if controls else ""),
                "high = Q4 of minimum-wage growth; omitted = Q1",
            )
        )

    twfe = fit(
        "log_employment ~ log_minwage + C(area_fips) + C(year)",
        panel[panel["year"].between(2019, 2024)],
        cluster="area_fips",
    )
    estimates.append(row(twfe, "log_minwage", "TWFE, 2019-2024", "state and year fixed effects; clustered by state"))

    # Event study, continuous treatment intensity.
    event_panel = panel.copy()
    event_panel = event_panel.merge(
        changes[["area_fips", "delta_log_minwage", "high"]], on="area_fips", how="left"
    )
    event_panel = event_panel[event_panel["year"].between(2017, 2024)].copy()
    for year in sorted(event_panel["year"].unique()):
        if year != 2019:
            event_panel[f"D_{year}"] = event_panel["delta_log_minwage"] * (
                event_panel["year"] == year
            )
    terms = " + ".join(f"D_{year}" for year in sorted(event_panel["year"].unique()) if year != 2019)
    event_model = fit(
        f"log_employment ~ {terms} + C(area_fips) + C(year)",
        event_panel,
        cluster="area_fips",
    )
    event_rows = []
    for year in sorted(event_panel["year"].unique()):
        if year == 2019:
            event_rows.append(
                {
                    "year": year,
                    "coef": 0.0,
                    "se": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "p": np.nan,
                    "n": int(event_model.nobs),
                }
            )
            continue
        term = f"D_{year}"
        event_rows.append(
            {
                "year": year,
                "coef": float(event_model.params[term]),
                "se": float(event_model.bse[term]),
                "ci_low": float(event_model.conf_int().loc[term, 0]),
                "ci_high": float(event_model.conf_int().loc[term, 1]),
                "p": float(event_model.pvalues[term]),
                "n": int(event_model.nobs),
            }
        )
    pd.DataFrame(event_rows).to_csv(os.path.join(OUT, "event_study.csv"), index=False)

    # Binary event study, top versus bottom quartile.
    binary = event_panel[(event_panel["high"] == 1) | (event_panel["high"] == 0)].copy()
    binary = binary[binary["area_fips"].isin(subset["area_fips"])]
    for year in sorted(binary["year"].unique()):
        if year != 2019:
            binary[f"H_{year}"] = binary["high"] * (binary["year"] == year)
    terms = " + ".join(f"H_{year}" for year in sorted(binary["year"].unique()) if year != 2019)
    binary_model = fit(
        f"log_employment ~ {terms} + C(area_fips) + C(year)",
        binary,
        cluster="area_fips",
    )
    binary_rows = []
    for year in sorted(binary["year"].unique()):
        if year == 2019:
            binary_rows.append(
                {"year": year, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p": np.nan, "n": int(binary_model.nobs)}
            )
            continue
        term = f"H_{year}"
        binary_rows.append(
            {
                "year": year,
                "coef": float(binary_model.params[term]),
                "se": float(binary_model.bse[term]),
                "ci_low": float(binary_model.conf_int().loc[term, 0]),
                "ci_high": float(binary_model.conf_int().loc[term, 1]),
                "p": float(binary_model.pvalues[term]),
                "n": int(binary_model.nobs),
            }
        )
    pd.DataFrame(binary_rows).to_csv(os.path.join(OUT, "event_study_binary.csv"), index=False)

    pd.DataFrame(estimates).to_csv(os.path.join(OUT, "estimates.csv"), index=False)

    total = panel.groupby("year")["employment"].sum()
    descriptives = {
        "national_employment_2019": int(total.loc[2019]),
        "national_employment_2020": int(total.loc[2020]),
        "national_employment_2024": int(total.loc[2024]),
        "national_change_2019_2020_pct": float(100 * (total.loc[2020] / total.loc[2019] - 1)),
        "national_change_2019_2024_pct": float(100 * (total.loc[2024] / total.loc[2019] - 1)),
        "states": int(changes.shape[0]),
        "zero_change_states": int((changes["delta_minwage"] == 0).sum()),
        "median_delta_minwage": float(changes["delta_minwage"].median()),
        "mean_delta_minwage": float(changes["delta_minwage"].mean()),
        "max_delta_minwage": float(changes["delta_minwage"].max()),
        "max_delta_state": changes.loc[changes["delta_minwage"].idxmax(), "abbrev"],
        "min_delta_minwage": float(changes["delta_minwage"].min()),
    }
    pd.DataFrame([descriptives]).to_csv(os.path.join(OUT, "descriptives.csv"), index=False)

    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("# vol5 estimates\n\n")
        handle.write("## Descriptives\n\n")
        for key, value in descriptives.items():
            handle.write(f"- {key}: {value}\n")
        handle.write("\n## Long difference and TWFE\n\n")
        handle.write(pd.DataFrame(estimates).to_string(index=False))
        handle.write("\n\n## Event study\n\n")
        handle.write(pd.DataFrame(event_rows).to_string(index=False))
        handle.write("\n\n## Binary event study\n\n")
        handle.write(pd.DataFrame(binary_rows).to_string(index=False))
        handle.write("\n")
    print(pd.DataFrame(estimates).to_string(index=False))
    print("\nEvent study")
    print(pd.DataFrame(event_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
