"""Build the H2b state panel: python -m src.clean.states

One row per state and year (2003-2025): NY Fed balances and delinquency by loan type (fourth
quarter of each year), BEA per capita income and spending (annual), and the derived variables.

Derived (amendment 2026-11-29):
  debt_ex_student   total debt per capita minus student loan debt per capita (dollars)
  burden            debt_ex_student / per capita personal income (a debt-to-income ratio; the NY Fed
                    divides by consumers with a credit file and BEA by residents, so levels are
                    comparable within a state over time, which is what state fixed effects use)
  credit_growth     100 * change in log debt_ex_student
  dq_ex_student     percent of auto, card and mortgage balances 90+ days late, weighted by balances
  spending_growth   100 * change in log per capita spending
  income_growth     100 * change in log per capita income
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from src.config import PATHS, sources

YEARS = range(2003, 2026)


def read_sheet(path: Path, sheet: str, codes: list[str]) -> pd.DataFrame:
    """A states x years table from one sheet of the NY Fed annual workbook."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    head_i = next(i for i, r in enumerate(rows) if r and r[0] == "state")
    head = rows[head_i]
    years = {j: int(str(c).split("_")[1]) for j, c in enumerate(head) if c and str(c).startswith("Q4_")}
    data = {}
    for r in rows[head_i + 1:]:
        if r and r[0] in codes:
            data[r[0]] = {years[j]: (float(r[j]) if r[j] not in (None, "") else np.nan) for j in years}
    df = pd.DataFrame(data).T
    df.index.name, df.columns.name = "state", "year"
    return df


def long(df: pd.DataFrame, name: str) -> pd.Series:
    return df.stack(future_stack=True).rename(name)


def read_fred_annual(path: Path) -> pd.Series:
    """Annual values by year; a quarterly series contributes its fourth-quarter value (matching the NY Fed's Q4 snapshot)."""
    df = pd.read_csv(path, parse_dates=["date"])
    if df["date"].dt.month.nunique() > 1:
        df = df[df["date"].dt.month == 10]
    return pd.Series(df["value"].values, index=df["date"].dt.year)


def build(raw: Path | None = None) -> pd.DataFrame:
    raw = raw or PATHS["raw"] / "states"
    cfg = sources()["states"]
    codes = cfg["codes"]
    sheets = cfg["nyfed_annual"]["sheets"]
    book = raw / "area_report_by_year.xlsx"
    parts = [long(read_sheet(book, sheet, codes), key) for key, sheet in sheets.items()]
    panel = pd.concat(parts, axis=1)

    for kind, tmpl in cfg["fred_templates"].items():
        vals = {}
        for st in codes:
            path = raw / "fred" / f"{tmpl['id'].format(st=st)}.csv"
            if not path.exists():   # optional series (house prices) not yet fetched
                continue
            s = read_fred_annual(path)
            for y, v in s.items():
                vals[(st, int(y))] = v
        panel[kind] = pd.Series(vals, dtype=float)
    panel.index.names = ["state", "year"]
    panel = panel.sort_index()
    panel = panel[panel.index.get_level_values("year").isin(YEARS)]

    g = lambda s: 100 * np.log(s).groupby(level="state").diff()
    panel["debt_ex_student"] = panel["total"] - panel["student"]
    panel["burden"] = panel["debt_ex_student"] / panel["income"]
    panel["credit_growth"] = g(panel["debt_ex_student"])
    w = panel[["auto", "card", "mortgage"]]
    dq = panel[["auto_dq", "card_dq", "mortgage_dq"]].values
    panel["dq_ex_student"] = (dq * w.values).sum(axis=1) / w.sum(axis=1)
    panel["spending_growth"] = g(panel["spending"])
    panel["income_growth"] = g(panel["income"])
    # house price growth: FHFA index, fourth quarter to fourth quarter (post-hoc check, 2026-11-29)
    if "house_prices" in panel and panel["house_prices"].notna().any():
        panel["house_price_growth"] = g(panel["house_prices"])
    return panel


def check(panel: pd.DataFrame) -> list[str]:
    problems = []
    codes = sources()["states"]["codes"]
    states = panel.index.get_level_values("state").unique()
    if set(states) != set(codes):
        problems.append(f"states missing: {sorted(set(codes) - set(states))}")
    core = ["total", "student", "auto", "card", "mortgage", "auto_dq", "card_dq", "mortgage_dq", "income"]
    gaps = panel[core].isna().sum()
    if gaps.any():
        problems.append(f"missing values: {gaps[gaps > 0].to_dict()}")
    if (panel["debt_ex_student"] <= 0).any():
        problems.append("non-positive debt excluding student loans")
    b = panel["burden"].dropna()
    if not b.between(0.1, 5).all():
        problems.append(f"burden outside 0.1-5: {b[~b.between(0.1, 5)].head().to_dict()}")
    for c in ["auto_dq", "card_dq", "mortgage_dq"]:
        if not panel[c].dropna().between(0, 40).all():
            problems.append(f"{c} outside 0-40 percent")
    return problems


def main() -> int:
    panel = build()
    problems = check(panel)
    PATHS["processed"].mkdir(parents=True, exist_ok=True)
    out = PATHS["processed"] / "state_panel.csv"
    panel.to_csv(out)
    years = panel.index.get_level_values("year")
    print(f"State panel: {panel.index.get_level_values('state').nunique()} states, {years.min()}-{years.max()}, {len(panel)} rows")
    spend_last = panel["spending"].dropna().index.get_level_values("year").max()
    inc_last = panel["income"].dropna().index.get_level_values("year").max()
    print(f"Last year with spending: {spend_last}; with income: {inc_last}")
    print(panel[["burden", "credit_growth", "dq_ex_student", "spending_growth"]].describe().round(2).to_string())
    print(f"Written: {out}")
    if problems:
        print("CHECKS FAILED:"); [print("  -", p) for p in problems]
        return 1
    print("All state-panel checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
