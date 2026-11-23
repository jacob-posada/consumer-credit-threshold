"""FRED series to a quarterly macro panel.

Rules, applied the same way to every series:
  * monthly series are averaged within the quarter;
  * a quarter with fewer months than usual (the 2025 unemployment gap) keeps the average of
    what exists and is flagged; trailing quarters that are still incomplete are dropped;
  * nominal credit is deflated by the PCE price index, so credit is in constant dollars.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_fred(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")["value"].astype(float).sort_index()


def to_quarterly(s: pd.Series) -> tuple[pd.Series, list[pd.Period]]:
    """Average to quarters. Returns (quarterly series, quarters built from incomplete data)."""
    grouped = s.groupby(s.index.to_period("Q"))
    out, n = grouped.mean(), grouped.count()
    partial: list[pd.Period] = []
    if n.mode().iloc[0] == 3:  # a genuinely monthly series
        full = n[n == 3]
        last_full = full.index.max()
        out = out[out.index <= last_full]  # drop the trailing, still-incomplete quarter
        partial = list(n[(n < 3) & (n.index <= last_full)].index)
    return out, partial


def build_macro(raw_dir: Path, spec: dict, fred_sources: dict) -> tuple[pd.DataFrame, dict]:
    """Quarterly panel of every FRED series plus real credit and the pandemic indicator."""
    columns, partial = {}, {}
    for sid in fred_sources:
        series = read_fred(raw_dir / "fred" / f"{sid}.csv")
        columns[sid], partial[sid] = to_quarterly(series)
    panel = pd.DataFrame(columns).sort_index()

    price = panel["PCEPI"] / 100.0  # PCE price index, 2017 = 100
    panel["real_REVOLSL"] = panel["REVOLSL"] / price
    panel["real_TOTALSL"] = panel["TOTALSL"] / price

    pandemic = {pd.Period(q) for q in spec["sample"]["pandemic_quarters"]}
    panel["pandemic"] = [int(p in pandemic) for p in panel.index]
    panel["UNRATE_partial"] = [int(p in set(partial.get("UNRATE", []))) for p in panel.index]

    start = pd.Period(spec["sample"]["start"])
    last = panel[spec["variables"]["spending"]].dropna().index.max()
    panel = panel.loc[start:last]
    panel.index.name = "quarter"
    return panel, {k: v for k, v in partial.items() if v}
