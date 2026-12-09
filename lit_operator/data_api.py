"""Data API: POST a table, get exact equations.

This is not fitting.  The caller states the lattice, the rows, and the
outcome; the backend searches the integer parameter lattice for an
assignment that satisfies every row exactly.  A partial assignment is
pruned only when the remaining interval cannot cover the residual, so
the search is exhaustive and exact.

The tree is the assignment order: a coefficient is set once and never
reset, so set-then-unset (a detour) is not a branch.

    uvicorn lit_operator.data_api:app --port 8000
    python3 -m lit_operator.data_api          # offline demo

POST /plan
{
  "columns": [{"name": "p", "bits": 8, "transform": "log"},
              {"name": "q", "bits": 8, "transform": "log"}],
  "rows": [[3, 5], [4, 7]],
  "outcome": "q"
}
"""

from itertools import combinations
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class Column(BaseModel):
    """One variable.  `bits` is its lattice width; `transform` maps the
    raw observation to the lattice (identity or log2)."""

    name: str
    bits: int = Field(8, ge=1, le=64)
    transform: Literal["id", "log"] = "id"


class Dataset:
    def __init__(self, columns, rows, outcome, actions=None):
        self.columns = columns
        self.rows = [tuple(r) for r in rows]
        self.outcome = outcome
        names = [c.name for c in columns]
        if len(set(names)) != len(names):
            raise ValueError("duplicate column name")
        if outcome not in names:
            raise ValueError("outcome is not a column")
        self.actions = list(actions) if actions is not None else [
            n for n in names if n != outcome]
        if any(a not in names for a in self.actions):
            raise ValueError("action is not a column")
        if sum(c.bits for c in columns) > 64:
            raise ValueError("columns exceed 64 bits; direct mapping impossible")
        for row in self.rows:
            if len(row) != len(columns):
                raise ValueError("row width does not match columns")
            for c, v in zip(columns, row):
                if not 0 <= v < (1 << c.bits):
                    raise ValueError("%s out of range: %r" % (c.name, v))

    def pack(self, row) -> int:
        """Direct 64-bit packing: bit fields, little-endian.  No hash."""
        word = shift = 0
        for c, v in zip(self.columns, row):
            word |= v << shift
            shift += c.bits
        return word

    def column(self, name):
        i = [c.name for c in self.columns].index(name)
        return [row[i] for row in self.rows]

    def label(self, name):
        c = next(c for c in self.columns if c.name == name)
        return name if c.transform == "id" else "log2(%s)" % name


class Equation:
    def __init__(self, outcome, terms, intercept):
        self.outcome = outcome
        self.terms = tuple(terms)
        self.intercept = intercept

    def text(self):
        body = " ".join("%+d*%s" % (c, n) for n, c in self.terms)
        return "%s = %s %+d" % (self.outcome, body or "0", self.intercept)


def _bounds(col, lo, hi, n):
    """Per-row interval of one term over the coefficient range."""
    a = [min(lo * x, hi * x) for x in col]
    b = [max(lo * x, hi * x) for x in col]
    return a, b


def solve(ds, *, max_terms=None, coef_range=(-16, 16),
          intercept_range=(-16, 16)):
    """Exact integer search.  Returns (equations, nodes).

    Every non-outcome column is a candidate term; `max_terms` defaults
    to all of them.  The DFS assigns coefficients in a fixed order and
    prunes by the interval the remaining terms can still cover.
    """
    y = ds.column(ds.outcome)
    terms = [(ds.label(n), ds.column(n)) for n in ds.actions
             if n != ds.outcome]
    k_max = len(terms) if max_terms is None else min(max_terms, len(terms))
    n = len(y)
    lo, hi = coef_range
    blo, bhi = intercept_range
    found, nodes = [], 0

    for k in range(1, k_max + 1):
        for combo in combinations(range(len(terms)), k):
            chosen = [terms[i] for i in combo]
            suf_lo = [[0] * n for _ in range(k + 1)]
            suf_hi = [[0] * n for _ in range(k + 1)]
            for i in range(k - 1, -1, -1):
                col = chosen[i][1]
                a, b = _bounds(col, lo, hi, n)
                for j in range(n):
                    suf_lo[i][j] = suf_lo[i + 1][j] + a[j]
                    suf_hi[i][j] = suf_hi[i + 1][j] + b[j]

            def dfs(i, partial, coefs):
                nonlocal nodes
                nodes += 1
                if i == k:
                    b = y[0] - partial[0]
                    if not blo <= b <= bhi:
                        return
                    if all(y[j] - partial[j] == b for j in range(n)):
                        found.append(Equation(
                            ds.outcome,
                            [(chosen[t][0], coefs[t]) for t in range(k)], b))
                    return
                col = chosen[i][1]
                for c in range(lo, hi + 1):
                    if c == 0:
                        continue  # zero is the smaller structure, already searched
                    nxt = [partial[j] + c * col[j] for j in range(n)]
                    ok = True
                    for j in range(n):
                        need = y[j] - nxt[j]
                        if (need < suf_lo[i + 1][j] + blo
                                or need > suf_hi[i + 1][j] + bhi):
                            ok = False
                            break
                    if ok:
                        dfs(i + 1, nxt, coefs + [c])

            dfs(0, [0] * n, [])

    found.sort(key=lambda e: (len(e.terms),
                              sum(abs(c) for _, c in e.terms),
                              e.intercept))
    return found, nodes


# ---------------------------------------------------------------- API

class ColumnIn(Column):
    pass


class PlanRequest(BaseModel):
    columns: list[ColumnIn]
    rows: list[list[int]]
    outcome: str
    actions: list[str] | None = None
    max_terms: int | None = None
    coef_min: int = -16
    coef_max: int = 16
    intercept_min: int = -16
    intercept_max: int = 16


class EquationOut(BaseModel):
    text: str
    terms: list[tuple[str, int]]
    intercept: int


class PlanResponse(BaseModel):
    equations: list[EquationOut]


app = FastAPI(title="LIT data API")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/plan", response_model=PlanResponse)
def plan(req: PlanRequest):
    try:
        ds = Dataset([Column(**c.model_dump()) for c in req.columns],
                     req.rows, req.outcome, req.actions)
        eqs, _ = solve(
            ds, max_terms=req.max_terms,
            coef_range=(req.coef_min, req.coef_max),
            intercept_range=(req.intercept_min, req.intercept_max))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return PlanResponse(
        equations=[EquationOut(text=e.text(),
                               terms=list(e.terms),
                               intercept=e.intercept) for e in eqs])


if __name__ == "__main__":
    rows = [(lp, li, 2 * lp - li + 3)
            for lp in range(6) for li in range(6)]
    rows = [r for r in rows if 0 <= r[2] < 256]
    ds = Dataset(
        [Column(name="p", transform="log"),
         Column(name="income", transform="log"),
         Column(name="q", transform="log")],
        rows, "q")
    eqs, nodes = solve(ds)
    print("nodes", nodes)
    for e in eqs[:5]:
        print(e.text())
