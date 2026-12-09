"""Run POST /plan on two real tables and save the answers.

Table 1 (identity): domestic and imported shares of China's annual box
office, in tenths of a percentage point.  The two columns sum to 1000 by
construction, so an exact equation exists.

Table 2 (no exact law): annual admissions (millions) and box office
(million yuan), 2020-2025.  The relation is not an exact integer-linear
equation; /plan should return an empty list.  That empty list is the point:
the operator computes identities and exact integer relations, not causal
elasticities.

The script starts the FastAPI app on port 8791, posts both tables, and
writes data/plan_results.json.  Run from the repository root:
    python3 scripts/final/operator/run_plan.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader((DATA / "film.csv").open(encoding="utf-8")))
identity_rows = []
for r in rows:
    domestic = int(float(r["domestic_share_pct"]) * 10 + 0.5)
    identity_rows.append([domestic, 1000 - domestic])

admission_rows = []
for r in rows:
    admissions_m = round(float(r["admissions_100m"]) * 100)
    box_m_yuan = round(float(r["box_office_100m_yuan"]) * 100)
    admission_rows.append([admissions_m, box_m_yuan])

IDENTITY = {
    "columns": [
        {"name": "domestic_tenths", "bits": 12, "transform": "id"},
        {"name": "imported_tenths", "bits": 12, "transform": "id"},
    ],
    "rows": identity_rows,
    "outcome": "imported_tenths",
    "coef_min": -2,
    "coef_max": 0,
    "intercept_min": 0,
    "intercept_max": 2000,
}
NO_LAW = {
    "columns": [
        {"name": "admissions_m", "bits": 12, "transform": "id"},
        {"name": "box_m_yuan", "bits": 16, "transform": "id"},
    ],
    "rows": admission_rows,
    "outcome": "box_m_yuan",
    "coef_min": -100,
    "coef_max": 100,
    "intercept_min": -10000,
    "intercept_max": 10000,
}


def post(payload: dict) -> dict:
    req = urllib.request.Request(
        "http://127.0.0.1:8791/plan",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    server = subprocess.Popen(
        ["uvicorn", "lit_operator.data_api:app", "--port", "8791", "--log-level", "warning"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen("http://127.0.0.1:8791/health", timeout=1)
                break
            except Exception:
                time.sleep(0.25)
        identity = post(IDENTITY)
        no_law = post(NO_LAW)
    finally:
        server.terminate()
        server.wait(timeout=10)

    result = {
        "identity": identity,
        "no_exact_law": no_law,
        "identity_rows": identity_rows,
        "admission_rows": admission_rows,
    }
    (DATA / "plan_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
