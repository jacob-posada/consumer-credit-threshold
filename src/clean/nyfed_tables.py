"""Read the NY Fed workbooks into tidy quarterly tables.

Sheets are found by the title in cell A1, not by page number, because page numbers shift
between releases. Each table's column headers are checked against what the code expects, so
a layout change fails loudly instead of silently mislabelling columns.
"""

from __future__ import annotations

import re
from pathlib import Path

import openpyxl
import pandas as pd

LABEL = re.compile(r"^(\d\d):Q([1-4])$")

# name -> (title must contain, title must not contain, expected column headers, clean names)
TABLES = {
    "balances": (
        ["total debt balance and its composition"], [],
        ["mortgage", "he revolving", "auto loan", "credit card", "student loan", "other", "total"],
        ["mortgage", "heloc", "auto", "cc", "student", "other", "total"],
    ),
    "flow_loan_type": (
        ["seriously delinquent", "by loan type"], [],
        ["auto", "cc", "mortgage", "heloc", "student loan", "other", "all"],
        ["auto", "cc", "mortgage", "heloc", "student", "other", "all"],
    ),
    "age_all": (
        ["transition into serious delinquency", "by age"], [" for "],
        ["18-29", "30-39", "40-49", "50-59", "60-69", "70+", "all"],
        ["18_29", "30_39", "40_49", "50_59", "60_69", "70plus", "all"],
    ),
    "age_mortgage": (
        ["transition into serious delinquency", "for mortgages by age"], [],
        ["18-29", "30-39", "40-49", "50-59", "60-69", "70+", "all"],
        ["18_29", "30_39", "40_49", "50_59", "60_69", "70plus", "all"],
    ),
    "age_auto": (
        ["transition into serious delinquency", "for auto loans by age"], [],
        ["18-29", "30-39", "40-49", "50-59", "60-69", "70+", "all"],
        ["18_29", "30_39", "40_49", "50_59", "60_69", "70plus", "all"],
    ),
    "age_cc": (
        ["transition into serious delinquency", "for credit cards by age"], [],
        ["18-29", "30-39", "40-49", "50-59", "60-69", "70+", "all"],
        ["18_29", "30_39", "40_49", "50_59", "60_69", "70plus", "all"],
    ),
    # Student loans use different age bands (50+), so they cannot be lined up with the others.
    "age_student": (
        ["transition into serious delinquency", "for student loans by age"], [],
        ["18-29", "30-39", "40-49", "50+", "all"],
        ["18_29", "30_39", "40_49", "50plus", "all"],
    ),
}


def parse_label(label: str) -> pd.Period:
    """'26:Q3' -> 2026Q3 (two-digit years up to 49 are 2000s)."""
    m = LABEL.match(str(label).strip())
    if not m:
        raise ValueError(f"not a quarter label: {label!r}")
    yy = int(m.group(1))
    return pd.Period(f"{2000 + yy if yy < 50 else 1900 + yy}Q{m.group(2)}")


def _title(ws) -> str:
    first = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), (None,))
    return str(first[0] or "").strip().lower()


def find_sheet(wb, must: list[str], must_not: list[str] = ()) -> str:
    hits = []
    for name in wb.sheetnames:
        if not name.startswith("Page"):
            continue
        title = _title(wb[name])
        if all(p in title for p in must) and not any(p in title for p in must_not):
            hits.append(name)
    if len(hits) != 1:
        raise ValueError(f"expected exactly one sheet with title containing {must}, found {hits}")
    return hits[0]


def read_table(wb, table: str) -> pd.DataFrame:
    must, must_not, expected, names = TABLES[table]
    sheet = find_sheet(wb, must, must_not)
    header, rows = None, []
    for row in wb[sheet].iter_rows(values_only=True):
        if row[0] is not None and LABEL.match(str(row[0]).strip()):
            rows.append(row)
        elif not rows and any(c is not None for c in row):
            header = row  # the last non-empty row before the data starts
    if header is None or not rows:
        raise ValueError(f"{sheet}: no header or no data rows found")
    got = [str(c).strip().lower() for c in header[1 : 1 + len(expected)]]
    if got != expected:
        raise ValueError(f"{sheet}: column headers changed.\n  expected {expected}\n  found    {got}")
    df = pd.DataFrame(
        [r[1 : 1 + len(names)] for r in rows],
        columns=names,
        index=pd.PeriodIndex([parse_label(r[0]) for r in rows], freq="Q"),
    ).apply(pd.to_numeric, errors="coerce")
    if df.index.has_duplicates:
        raise ValueError(f"{sheet}: duplicate quarters")
    df.index.name = "quarter"
    return df


def load_quarterly_report(path: Path) -> dict[str, pd.DataFrame]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return {name: read_table(wb, name) for name in TABLES}
    finally:
        wb.close()


def load_income_quartiles(path: Path) -> pd.DataFrame:
    """Credit card flow into serious delinquency by zip-code income quartile (Chart 1)."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows, header = [], None
        sheets = [n for n in wb.sheetnames if n.strip().lower() == "chart 1"]
        if len(sheets) != 1:
            raise ValueError(f"expected one 'Chart 1' sheet, found {sheets}")
        for row in wb[sheets[0]].iter_rows(values_only=True):
            first = str(row[0]).strip() if row[0] is not None else ""
            if re.fullmatch(r"\d{4}Q[1-4]", first):
                rows.append(row)
            elif not rows and first.lower() == "quarter":
                header = [str(c).strip().lower() if c else "" for c in row[1:5]]
        expected = ["quartile 1 (lowest income)", "quartile 2", "quartile 3", "quartile 4 (highest income)"]
        if header != expected:
            raise ValueError(f"Chart 1: column headers changed.\n  expected {expected}\n  found    {header}")
        df = pd.DataFrame(
            [r[1:5] for r in rows],
            columns=["inc_q1", "inc_q2", "inc_q3", "inc_q4"],
            index=pd.PeriodIndex([str(r[0]).strip() for r in rows], freq="Q"),
        ).apply(pd.to_numeric, errors="coerce")
        df.index.name = "quarter"
        return df
    finally:
        wb.close()


def reconstruct_all(balances: pd.DataFrame, flows: pd.DataFrame, drop: tuple[str, ...] = ()) -> pd.Series:
    """Balance-weighted average of the loan-type flow rates.

    The NY Fed publishes only the all-debt rate, which includes student loans. To exclude
    them, rebuild the aggregate from the loan-type rates, weighting each type by its
    balance (the average over the previous four quarters, matching the four-quarter sum).
    Reconstructing with every type reproduces the published rate to within about 0.1 point,
    which is the check that licenses dropping a type.
    """
    types = [t for t in ["auto", "cc", "mortgage", "heloc", "student", "other"] if t not in drop]
    weights = balances[types].shift(1).rolling(4).mean()
    rates = flows[types]
    num = (weights * rates).sum(axis=1, min_count=1)
    den = weights.where(rates.notna()).sum(axis=1)
    return (num / den).rename("all_ex_" + "_".join(drop) if drop else "all_rebuilt")
