"""Tests for cleaning and data-quality checks.

The unit tests use small synthetic inputs. The last test runs the whole build on the real
downloads and is skipped until `make fetch` has been run.
"""

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.clean import checks
from src.clean.macro import to_quarterly
from src.clean.nyfed_tables import (
    find_sheet, parse_label, read_table, reconstruct_all,
)
from src.config import PATHS, spec


# ---- quarter labels ----------------------------------------------------------------------
def test_parse_label_centuries():
    assert parse_label("26:Q3") == pd.Period("2026Q3")
    assert parse_label("03:Q1") == pd.Period("2003Q1")
    assert parse_label("99:Q4") == pd.Period("1999Q4")


def test_parse_label_rejects_other_text():
    with pytest.raises(ValueError):
        parse_label("Source: New York Fed")


# ---- monthly to quarterly ----------------------------------------------------------------
def monthly(start, values):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float)


def test_monthly_series_is_averaged_within_quarters():
    out, partial = to_quarterly(monthly("2020-01-01", [1, 2, 3, 4, 5, 6]))
    assert list(out) == [2.0, 5.0] and partial == []


def test_missing_month_inside_sample_is_flagged_not_dropped():
    s = monthly("2020-01-01", [1, 2, 3, 4, 5, 6, 7, 8, 9]).drop(pd.Timestamp("2020-05-01"))
    out, partial = to_quarterly(s)
    assert out[pd.Period("2020Q2")] == pytest.approx(5.0)  # mean of Apr (4) and Jun (6)
    assert partial == [pd.Period("2020Q2")]


def test_trailing_incomplete_quarter_is_dropped():
    out, _ = to_quarterly(monthly("2020-01-01", [1, 2, 3, 4, 5, 6, 7]))
    assert out.index.max() == pd.Period("2020Q2")


def test_quarterly_series_passes_through():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-04-01"]))
    out, partial = to_quarterly(s)
    assert list(out) == [1.0, 2.0] and partial == []


# ---- reading the NY Fed layout -----------------------------------------------------------
AGE_HEADER = ["quarter", "18-29", "30-39", "40-49", "50-59", "60-69", "70+", "all"]


def workbook(title, header, rows, sheet="Page 27 Data"):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    ws.append([title])
    ws.append(["Percent"])
    ws.append(header)
    for r in rows:
        ws.append(r)
    ws.append(["Note: footnote text"])
    return wb


ROWS = [["25:Q4"] + [1.0] * 7, ["26:Q1"] + [2.0] * 7]
TITLE = "Transition into Serious Delinquency (90+) for Credit Cards by Age"


def test_read_table_parses_quarters_and_names():
    df = read_table(workbook(TITLE, AGE_HEADER, ROWS), "age_cc")
    assert list(df.index) == [pd.Period("2025Q4"), pd.Period("2026Q1")]
    assert list(df.columns)[:2] == ["18_29", "30_39"] and df["all"].tolist() == [1.0, 2.0]


def test_read_table_fails_loudly_when_headers_change():
    bad = AGE_HEADER[:]
    bad[4] = "50-64"
    with pytest.raises(ValueError, match="column headers changed"):
        read_table(workbook(TITLE, bad, ROWS), "age_cc")


def test_find_sheet_requires_exactly_one_match():
    wb = workbook(TITLE, AGE_HEADER, ROWS)
    dup = wb.create_sheet("Page 28 Data")
    dup.append([TITLE])
    with pytest.raises(ValueError, match="exactly one"):
        find_sheet(wb, ["for credit cards by age"])
    with pytest.raises(ValueError, match="exactly one"):
        find_sheet(wb, ["no such title"])


def test_all_loans_age_table_is_not_confused_with_product_tables():
    wb = workbook("Transition into Serious Delinquency (90+) by Age", AGE_HEADER, ROWS, sheet="Page 24 Data")
    other = wb.create_sheet("Page 27 Data")
    other.append([TITLE])
    assert find_sheet(wb, ["transition into serious delinquency", "by age"], [" for "]) == "Page 24 Data"


# ---- excluding student loans -------------------------------------------------------------
def synthetic_flows(periods=12):
    idx = pd.period_range("2010Q1", periods=periods, freq="Q")
    types = ["auto", "cc", "mortgage", "heloc", "student", "other"]
    balances = pd.DataFrame({t: np.linspace(1, 2, periods) * (i + 1) for i, t in enumerate(types)}, index=idx)
    rates = pd.DataFrame({t: np.full(periods, float(i + 1)) for i, t in enumerate(types)}, index=idx)
    return balances, rates


def test_reconstruct_all_matches_a_constant_weighted_average():
    balances, rates = synthetic_flows()
    # Balances grow proportionally, so the weights are constant: sum(w*r)/sum(w) with w = i+1.
    w = np.arange(1, 7)
    expected = (w * w).sum() / w.sum()
    rebuilt = reconstruct_all(balances, rates).dropna()
    assert rebuilt.iloc[-1] == pytest.approx(expected)


def test_dropping_student_loans_changes_the_aggregate():
    balances, rates = synthetic_flows()
    full = reconstruct_all(balances, rates).dropna().iloc[-1]
    ex = reconstruct_all(balances, rates, drop=("student",)).dropna().iloc[-1]
    w = np.array([1, 2, 3, 4, 6])  # student (weight 5, rate 5) removed
    r = np.array([1, 2, 3, 4, 6.0])
    assert ex == pytest.approx((w * r).sum() / w.sum()) and ex != pytest.approx(full)


# ---- the checks themselves catch problems ------------------------------------------------
def panel(start="2005Q1", periods=8):
    idx = pd.period_range(start, periods=periods, freq="Q")
    df = pd.DataFrame({c: np.arange(1.0, periods + 1) for c in checks.CORE}, index=idx)
    df["pandemic"] = 0
    df["real_REVOLSL"] = df["REVOLSL"]
    return df


def test_clean_panel_has_no_problems_in_core_checks():
    df = panel()
    assert checks.check_index(df, pd.Period("2005Q1")) == []
    assert checks.check_core_columns(df) == []


def test_gap_in_the_index_is_flagged():
    df = panel().drop(pd.Period("2005Q3"))
    assert any("missing quarters" in p for p in checks.check_index(df, pd.Period("2005Q1")))


def test_late_start_and_internal_gaps_are_flagged():
    df = panel()
    df.loc[pd.Period("2005Q1"), "UNRATE"] = np.nan
    df.loc[pd.Period("2005Q4"), "PCECC96"] = np.nan
    problems = " ".join(checks.check_core_columns(df))
    assert "UNRATE starts" in problems and "PCECC96 has gaps" in problems


def test_trailing_missing_values_are_allowed():
    df = panel()
    df.loc[df.index[-1], "TDSP"] = np.nan  # the burden series publishes later than spending
    assert checks.check_core_columns(df) == []


def test_pandemic_indicator_count_is_checked():
    df = panel()
    assert any("pandemic" in p for p in checks.check_indicators(df, spec()))


# ---- the real data -----------------------------------------------------------------------
@pytest.mark.skipif(not PATHS["manifest"].exists(), reason="raw data not downloaded yet (make fetch)")
def test_real_data_passes_every_check():
    from src.clean.__main__ import build

    panel_, report, income, _ = build()
    assert checks.run_all(panel_, spec(), report, income) == []
    # Spot checks that guard against silent mislabelling of columns:
    assert panel_["lt_all_ex_student"].notna().all()
    assert panel_.loc["2026Q3", "bal_total"] == pytest.approx(19.1, abs=0.1)  # trillions
