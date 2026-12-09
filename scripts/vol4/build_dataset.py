#!/usr/bin/env python3
"""Build the aggregated serve tables for chapter four.

The unit of observation is one first serve.  A serve is kept when

  * the first-serve cell starts with a known direction (4 wide, 5 body, 6 T);
  * the point belongs to a regular game, not a tiebreak;
  * the server's handedness is recorded as R or L.

A first serve that faults is still a serve attempt: the direction was chosen
before the ball landed, so dropping faults would overstate the value of the
risky targets.  The attempt-level payoff therefore combines

  P(serve in) * [P(no return) + P(return) * P(win | return placement)]
  + P(fault) * P(win after the second serve).

Run:
    python3 scripts/vol4/build_dataset.py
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

ACCESS_DATE = "2026-12-09"
DIRS = ["wide", "body", "T"]
PLACES = ["FH", "MID", "BH"]
SCORE = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}
DIR_CODE = {"4": "wide", "5": "body", "6": "T"}


def regular_court(points: str) -> str | None:
    """Deuce or ad court from the score, or None for a tiebreak score."""
    parts = str(points).split("-")
    if len(parts) != 2 or parts[0] not in SCORE or parts[1] not in SCORE:
        return None
    total = SCORE[parts[0]] + SCORE[parts[1]]
    return "deuce" if total % 2 == 0 else "ad"


def parse_serve(code: str) -> tuple[str, str | None]:
    """Return (status, return direction digit) for a first-serve cell.

    status is one of 'known', 'unknown', 'no_return', 'missing'.
    """
    s = str(code).lstrip("c")
    if not s or s[0] not in DIR_CODE:
        return "missing", None
    i = 1
    if i < len(s) and s[i] == "+":
        i += 1
    if i >= len(s):
        return "missing", None
    c = s[i]
    if c in "*#":
        return "no_return", None
    if not c.isalpha():
        return "missing", None
    i += 1
    while i < len(s) and s[i] in "-=;^":
        i += 1
    if i < len(s) and s[i] in "123":
        return "known", s[i]
    return "unknown", None


def load_points() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, "charting-m-points-2020s.csv"),
                     low_memory=False)
    df = df.sort_values(["match_id", "Pt"]).reset_index(drop=True)
    matches = pd.read_csv(os.path.join(RAW, "charting-m-matches.csv"),
                          low_memory=False)
    matches = matches[
        ["match_id", "Player 1", "Player 2", "Date", "Tournament", "Surface",
         "Pl 1 hand", "Pl 2 hand"]
    ].drop_duplicates("match_id")
    d = df.merge(matches, on="match_id", how="left")

    serve = d["1st"].astype(str)
    d["serve_dir"] = serve.str[0].map(DIR_CODE)
    d["court"] = d["Pts"].map(regular_court)
    d["server"] = np.where(d["Svr"] == 1, d["Player 1"], d["Player 2"])
    hand = pd.Series(
        np.where(d["Svr"] == 1, d["Pl 1 hand"], d["Pl 2 hand"]), index=d.index
    )
    d["srv_hand"] = hand.astype(str).str.upper().str[0]

    d = d[
        d["serve_dir"].notna()
        & d["court"].notna()
        & d["srv_hand"].isin(["R", "L"])
        & d["server"].notna()
    ].copy()

    parsed = d["1st"].map(parse_serve)
    d["ret_status"] = [p[0] for p in parsed]
    d["ret_dir"] = [p[1] for p in parsed]
    d["in_play"] = d["2nd"].isna()
    d.loc[~d["in_play"], "ret_status"] = "fault"
    d.loc[~d["in_play"], "ret_dir"] = None
    d["srv_won"] = (d["PtWinner"] == d["Svr"]).astype(int)

    def place(row: pd.Series) -> float:
        if row["ret_dir"] is None:
            return np.nan
        if row["ret_dir"] == "2":
            return "MID"
        if row["ret_dir"] == "1":
            return "FH" if row["srv_hand"] == "R" else "BH"
        return "BH" if row["srv_hand"] == "R" else "FH"

    d["ret_place"] = d.apply(place, axis=1)
    d["year"] = d["Date"].astype(str).str[:4]
    return d


def direction_table(d: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """Attempts, in-rate, win rate and no-return share by direction."""
    rows = []
    groups = [(None, d)] if group is None else list(d.groupby(group, sort=True))
    for key, g in groups:
        for direction in DIRS:
            s = g[g["serve_dir"] == direction]
            n = len(s)
            if n == 0:
                continue
            p = s["srv_won"].mean()
            se = np.sqrt(p * (1 - p) / n)
            in_play = s["in_play"].sum()
            no_return = ((s["ret_status"] == "no_return") & s["in_play"]).sum()
            rows.append({
                "group": key if key is not None else "all",
                "direction": direction,
                "attempts": int(n),
                "share": float(n / len(g)),
                "in_play": int(in_play),
                "in_rate": float(in_play / n),
                "win_rate": float(p),
                "se": float(se),
                "no_return_share": float(no_return / in_play) if in_play else np.nan,
                "fault_win_rate": float(s.loc[~s["in_play"], "srv_won"].mean())
                if (~s["in_play"]).any() else np.nan,
            })
    return pd.DataFrame(rows)


def payoff_matrix(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conditional win rates and attempt-level payoffs for the 3x3 game."""
    ins = d[d["in_play"]]
    known = ins[ins["ret_status"] == "known"]
    cond = known.pivot_table(index="serve_dir", columns="ret_place",
                             values="srv_won", aggfunc="mean")
    counts = known.pivot_table(index="serve_dir", columns="ret_place",
                               values="srv_won", aggfunc="count")
    cond = cond.reindex(index=DIRS, columns=PLACES)
    counts = counts.reindex(index=DIRS, columns=PLACES)

    pin = d.groupby("serve_dir")["in_play"].mean().reindex(DIRS)
    fault = d[~d["in_play"]].groupby("serve_dir")["srv_won"].mean().reindex(DIRS)
    no_ret = ins.groupby("serve_dir")["ret_status"].apply(
        lambda s: (s == "no_return").mean()
    ).reindex(DIRS)

    rows = []
    for direction in DIRS:
        for place in PLACES:
            u = cond.loc[direction, place]
            inside = no_ret[direction] + (1 - no_ret[direction]) * u
            payoff = pin[direction] * inside + (1 - pin[direction]) * fault[direction]
            rows.append({
                "direction": direction,
                "placement": place,
                "n": int(counts.loc[direction, place]),
                "win_rate": float(u),
                "attempt_payoff": float(payoff),
            })
    return pd.DataFrame(rows), cond


def solve_zero_sum(matrix: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Mixed equilibrium of a zero-sum game; row player maximises."""
    from scipy.optimize import linprog

    m, n = matrix.shape
    c = np.zeros(m + 1)
    c[-1] = -1
    a_ub = np.hstack([-matrix.T, np.ones((n, 1))])
    b_ub = np.zeros(n)
    a_eq = np.hstack([np.ones((1, m)), np.zeros((1, 1))])
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1],
                  bounds=[(0, None)] * m + [(None, None)])
    x = res.x[:m]
    value = res.x[-1]

    c2 = np.zeros(n + 1)
    c2[-1] = 1
    a_ub2 = np.hstack([matrix, -np.ones((m, 1))])
    res2 = linprog(c2, A_ub=a_ub2, b_ub=np.zeros(m),
                   A_eq=np.hstack([np.ones((1, n)), np.zeros((1, 1))]),
                   b_eq=[1], bounds=[(0, None)] * n + [(None, None)])
    y = res2.x[:n]
    return x, float(value), y


def main() -> int:
    d = load_points()
    attempts = len(d)
    in_play = int(d["in_play"].sum())
    status = d["ret_status"].value_counts()
    print(f"points: {len(d):,}  matches: {d['match_id'].nunique():,}")
    print(f"attempts: {attempts:,}  in play: {in_play:,}")
    print(status.to_string())

    summary = {
        "access_date": ACCESS_DATE,
        "max_date": str(d["Date"].max()),
        "matches": int(d["match_id"].nunique()),
        "points": int(pd.read_csv(os.path.join(RAW, "charting-m-points-2020s.csv"),
                                  usecols=["match_id"]).shape[0]),
        "attempts": int(attempts),
        "in_play": in_play,
        "return_known": int(status.get("known", 0)),
        "return_unknown": int(status.get("unknown", 0)),
        "no_return": int(status.get("no_return", 0)),
        "missing": int(status.get("missing", 0)),
        "direction": {},
        "court": {},
        "surface": {},
        "players": {},
        "matrix": {},
    }

    by_dir = direction_table(d)
    by_dir.to_csv(os.path.join(DATA, "serve_summary.csv"), index=False)
    for _, row in by_dir.iterrows():
        summary["direction"][row["direction"]] = {
            k: (None if pd.isna(row[k]) else float(row[k]))
            for k in ["attempts", "share", "in_play", "in_rate", "win_rate",
                      "se", "no_return_share", "fault_win_rate"]
        }

    by_court = direction_table(d, "court")
    by_court.to_csv(os.path.join(DATA, "serve_by_court.csv"), index=False)
    for court in ["deuce", "ad"]:
        summary["court"][court] = {}
        for _, row in by_court[by_court["group"] == court].iterrows():
            summary["court"][court][row["direction"]] = {
                k: (None if pd.isna(row[k]) else float(row[k]))
                for k in ["attempts", "in_rate", "win_rate", "se"]
            }

    by_surface = direction_table(d, "Surface")
    by_surface.to_csv(os.path.join(DATA, "serve_by_surface.csv"), index=False)
    for surface in ["Hard", "Clay", "Grass"]:
        summary["surface"][surface] = {}
        for _, row in by_surface[by_surface["group"] == surface].iterrows():
            summary["surface"][surface][row["direction"]] = {
                k: (None if pd.isna(row[k]) else float(row[k]))
                for k in ["attempts", "in_rate", "win_rate", "se"]
            }

    matrix, cond = payoff_matrix(d)
    matrix.to_csv(os.path.join(DATA, "payoff_matrix.csv"), index=False)
    attempt = matrix.pivot(index="direction", columns="placement",
                           values="attempt_payoff").reindex(index=DIRS,
                                                           columns=PLACES)
    x, value, y = solve_zero_sum(attempt.values)

    observed_server = d["serve_dir"].value_counts(normalize=True).reindex(DIRS)
    known = d[(d["in_play"]) & (d["ret_status"] == "known")]
    observed_return = known["ret_place"].value_counts(normalize=True).reindex(PLACES)

    w = d.groupby("serve_dir")["srv_won"].mean().reindex(DIRS)
    u_obs = float((observed_server * w).sum())
    best = float(w.max())
    summary["matrix"] = {
        "conditional": {
            direction: {
                place: {
                    "n": int(matrix[(matrix.direction == direction)
                                    & (matrix.placement == place)]["n"].iloc[0]),
                    "win_rate": float(cond.loc[direction, place]),
                }
                for place in PLACES
            }
            for direction in DIRS
        },
        "attempt_payoff": {
            direction: {place: float(attempt.loc[direction, place])
                        for place in PLACES}
            for direction in DIRS
        },
        "equilibrium": {
            "server": {dir_: float(v) for dir_, v in zip(DIRS, x)},
            "returner": {p: float(v) for p, v in zip(PLACES, y)},
            "value": float(value),
        },
        "observed": {
            "server": {k: float(v) for k, v in observed_server.items()},
            "returner": {k: float(v) for k, v in observed_return.items()},
        },
        "observed_payoff": u_obs,
        "best_pure_payoff": best,
        "regret": best - u_obs,
        "wide_t_diff": float(w["wide"] - w["T"]),
        "wide_t_se": float(np.sqrt(
            w["wide"] * (1 - w["wide"]) / (d["serve_dir"] == "wide").sum()
            + w["T"] * (1 - w["T"]) / (d["serve_dir"] == "T").sum()
        )),
        "wide_body_diff": float(w["wide"] - w["body"]),
        "wide_body_se": float(np.sqrt(
            w["wide"] * (1 - w["wide"]) / (d["serve_dir"] == "wide").sum()
            + w["body"] * (1 - w["body"]) / (d["serve_dir"] == "body").sum()
        )),
    }

    # Player-level summaries, used only for the dispersion paragraph.
    g = d.groupby(["server", "serve_dir"])["srv_won"].agg(["count", "mean"]).unstack()
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g["attempts"] = g[[f"count_{x}" for x in DIRS]].sum(axis=1)
    g = g[g["attempts"] >= 800].dropna(subset=[f"mean_{x}" for x in DIRS])
    shares = g[[f"count_{x}" for x in DIRS]].div(g["attempts"], axis=0)
    g["u_obs"] = sum(shares[f"count_{x}"] * g[f"mean_{x}"] for x in DIRS)
    g["best"] = g[[f"mean_{x}" for x in DIRS]].max(axis=1)
    g["regret"] = g["best"] - g["u_obs"]
    g["wide_t_gap"] = (g["mean_wide"] - g["mean_T"]).abs()
    g["body_lower"] = (g["mean_body"] < g[["mean_wide", "mean_T"]].min(axis=1))
    players = g[[f"count_{x}" for x in DIRS] + [f"mean_{x}" for x in DIRS]
                + ["attempts", "u_obs", "best", "regret", "wide_t_gap",
                   "body_lower"]].copy()
    players.columns = (["n_wide", "n_body", "n_T", "w_wide", "w_body", "w_T"]
                       + ["attempts", "u_obs", "best", "regret", "wide_t_gap",
                          "body_lower"])
    players.sort_values("attempts", ascending=False).to_csv(
        os.path.join(DATA, "player_summary.csv"), index=False
    )
    summary["players"] = {
        "min_attempts": 800,
        "n": int(len(players)),
        "median_regret": float(players["regret"].median()),
        "share_regret_1pp": float((players["regret"] < 0.01).mean()),
        "body_lower_share": float(players["body_lower"].mean()),
        "mean_abs_wide_t": float(players["wide_t_gap"].mean()),
        "share_wide_t_2pp": float((players["wide_t_gap"] < 0.02).mean()),
    }

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary["matrix"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
