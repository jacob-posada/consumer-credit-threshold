"""Data-quality checks on the cleaned panel. Each returns problems as plain sentences.

These run every time the data is rebuilt (`make clean-data`) and in the test suite, so a
new release or a changed series cannot slip through unnoticed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.clean.nyfed_tables import reconstruct_all

CORE = ["PCECC96", "REVOLSL", "real_REVOLSL", "DSPIC96", "PCEPI", "UNRATE", "FEDFUNDS", "DRTSCLCC", "TDSP"]
RECONSTRUCTION_TOLERANCE = 0.15  # percentage points
MIN_INCOME_QUARTERS = 40


def check_index(df: pd.DataFrame, start: pd.Period) -> list[str]:
    problems = []
    if not isinstance(df.index, pd.PeriodIndex):
        return ["index is not a quarterly period index"]
    if df.index.has_duplicates:
        problems.append("duplicate quarters in the panel")
    if df.index.min() != start:
        problems.append(f"panel starts {df.index.min()}, expected {start}")
    gaps = pd.period_range(df.index.min(), df.index.max(), freq="Q").difference(df.index)
    if len(gaps):
        problems.append(f"missing quarters: {[str(g) for g in gaps]}")
    return problems


def check_core_columns(df: pd.DataFrame) -> list[str]:
    problems = []
    for col in CORE:
        if col not in df:
            problems.append(f"{col} is missing from the panel")
            continue
        valid = df[col].dropna()
        if valid.empty:
            problems.append(f"{col} has no observations")
            continue
        if valid.index.min() != df.index.min():
            problems.append(f"{col} starts {valid.index.min()}, after the sample start")
        inside = df.loc[valid.index.min() : valid.index.max(), col]
        if inside.isna().any():
            problems.append(f"{col} has gaps inside its range: {[str(q) for q in inside.index[inside.isna()]]}")
        if not np.isfinite(valid).all():
            problems.append(f"{col} has non-finite values")
    return problems


def check_indicators(df: pd.DataFrame, spec: dict) -> list[str]:
    problems = []
    expected = len(spec["sample"]["pandemic_quarters"])
    if int(df["pandemic"].sum()) != expected:
        problems.append(f"pandemic indicator marks {int(df['pandemic'].sum())} quarters, expected {expected}")
    if (df["real_REVOLSL"].dropna() <= 0).any():
        problems.append("real revolving credit has non-positive values")
    return problems


def check_nyfed(report: dict, income: pd.DataFrame, start: pd.Period) -> list[str]:
    problems = []
    last = report["flow_loan_type"].index.max()
    for name, df in report.items():
        if name == "balances":
            continue
        if df.index.max() != last:
            problems.append(f"{name} ends {df.index.max()}, the loan-type table ends {last}")
        if df.index.min() > start:
            problems.append(f"{name} starts {df.index.min()}, after the sample start {start}")
        gaps = pd.period_range(df.index.min(), df.index.max(), freq="Q").difference(df.index)
        if len(gaps):
            problems.append(f"{name} is missing quarters {[str(g) for g in gaps]}")
        values = df.stack()
        if ((values < 0) | (values > 40)).any():
            problems.append(f"{name} has rates outside 0-40 percent")

    if len(income) < MIN_INCOME_QUARTERS:
        problems.append(f"income quartile file has only {len(income)} quarters")
    if income.index.max() != last:
        problems.append(f"income file ends {income.index.max()}, the report ends {last}")
    if len(pd.period_range(income.index.min(), income.index.max(), freq="Q").difference(income.index)):
        problems.append("income file is missing quarters")
    if income.isna().any().any():
        problems.append("income file has blank cells")

    # The loan-type and age tables are two cuts of the same measure and must agree.
    for left, right, label in [
        (report["flow_loan_type"]["all"], report["age_all"]["all"], "all debt"),
        (report["flow_loan_type"]["cc"], report["age_cc"]["all"], "credit cards"),
    ]:
        joined = pd.concat([left, right], axis=1, join="inner").dropna()
        if joined.corr().iloc[0, 1] < 0.99:
            problems.append(f"loan-type and age tables disagree on {label} (correlation {joined.corr().iloc[0, 1]:.3f})")
    return problems


def reconstruction_error(report: dict) -> float:
    """Largest gap between the published all-debt rate and the rate rebuilt from loan types."""
    rebuilt = reconstruct_all(report["balances"], report["flow_loan_type"])
    return float((rebuilt - report["flow_loan_type"]["all"]).abs().max())


def check_reconstruction(report: dict) -> list[str]:
    err = reconstruction_error(report)
    if not err <= RECONSTRUCTION_TOLERANCE:
        return [
            f"rebuilding the all-debt rate from loan types is off by up to {err:.2f} points "
            f"(limit {RECONSTRUCTION_TOLERANCE}); the ex-student aggregate cannot be trusted"
        ]
    return []


def run_all(panel: pd.DataFrame, spec: dict, report: dict, income: pd.DataFrame) -> list[str]:
    start = pd.Period(spec["sample"]["start"])
    return (
        check_index(panel, start)
        + check_core_columns(panel)
        + check_indicators(panel, spec)
        + check_nyfed(report, income, start)
        + check_reconstruction(report)
    )


def coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """First and last observation and count of missing quarters, per column."""
    rows = []
    for col in panel:
        valid = panel[col].dropna()
        rows.append(
            {
                "column": col,
                "first": str(valid.index.min()) if len(valid) else "",
                "last": str(valid.index.max()) if len(valid) else "",
                "n": len(valid),
                "missing_in_sample": int(panel[col].isna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("column")
