"""Step 7: unit-root and cointegration diagnostics.  python -m src.models.diagnostics

Every series is tested in levels and in first differences (log levels and log differences
for the series that enter the models in logs). Four tests per form:

  ADF   (constant, and constant + trend)   null: unit root         lag chosen by AIC, max 8
  KPSS  (level, and trend)                 null: stationary        Bartlett kernel, 'auto' bandwidth

Reading rule, fixed here before the results are seen: a series form is called
  stationary   if ADF rejects at 5% and KPSS does not reject at 5%
  unit root    if ADF does not reject and KPSS rejects
  ambiguous    otherwise (both reject, or neither does)
Each series gets one call per form, using the constant-only specification unless the
series visibly trends (the log-level series), where the trend specification is used.
The decision on differencing is the researcher's; this module tabulates and flags.

Zivot-Andrews (one endogenous break) is reported for levels because 2008 may be hiding
stationarity. Johansen trace tests are run on the groups of I(1) series that matter for H1.

Outputs: outputs/tables/unit_roots.csv, outputs/tables/cointegration.csv
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

from src.config import PATHS

ALPHA = 0.05
MAX_LAG = 8
MIN_OBS = 30

# series -> how it enters the models. "log" series are tested as 100*log; others as they are.
LOG_SERIES = ["PCECC96", "DSPIC96", "PCEPI", "real_REVOLSL", "real_TOTALSL"]
LEVEL_SERIES = ["UNRATE", "TDSP", "CDSP", "FEDFUNDS", "DRTSCLCC", "TERMCBCCALLNS", "PSAVERT", "lt_all_ex_student"]
# Delinquency series by group are rates; they are tested in levels (and differences).
GROUP_PREFIXES = ("age_cc_", "inc_q")

# Johansen groups: the series that would enter a levels VAR for H1.
COINTEGRATION_GROUPS = {
    "spending, income, real revolving credit": ["PCECC96", "DSPIC96", "real_REVOLSL"],
    "spending, real revolving credit": ["PCECC96", "real_REVOLSL"],
}


def prepare(panel: pd.DataFrame) -> dict[str, tuple[pd.Series, bool]]:
    """Return {name: (series, trending)} for every series to test, NaNs dropped."""
    out: dict[str, tuple[pd.Series, bool]] = {}
    for col in LOG_SERIES:
        if col in panel:
            s = (100 * np.log(panel[col].where(panel[col] > 0))).dropna()
            out[f"log {col}"] = (s, True)
    for col in LEVEL_SERIES:
        if col in panel:
            out[col] = (panel[col].dropna(), False)
    for col in panel.columns:
        if col.startswith(GROUP_PREFIXES):
            out[col] = (panel[col].dropna(), False)
    return out


def _adf(s: pd.Series, regression: str) -> tuple[float, float, int]:
    from statsmodels.tsa.stattools import adfuller

    stat, p, lag, *_ = adfuller(s.values, maxlag=MAX_LAG, regression=regression, autolag="AIC")
    return float(stat), float(p), int(lag)


def _kpss(s: pd.Series, regression: str) -> tuple[float, float]:
    from statsmodels.tsa.stattools import kpss

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels warns when p is outside its table
        stat, p, *_ = kpss(s.values, regression=regression, nlags="auto")
    return float(stat), float(p)


def _zivot_andrews(s: pd.Series, regression: str) -> tuple[float, float, str]:
    from statsmodels.tsa.stattools import zivot_andrews

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, _crit, _baselag, bpidx = zivot_andrews(s.values, maxlag=4, regression=regression, autolag="AIC")
    bpidx = int(bpidx)
    return float(stat), float(p), str(s.index[bpidx]) if 0 <= bpidx < len(s) else ""


def call(adf_p: float, kpss_p: float) -> str:
    """The pre-stated reading rule."""
    adf_rejects = adf_p < ALPHA
    kpss_rejects = kpss_p < ALPHA
    if adf_rejects and not kpss_rejects:
        return "stationary"
    if not adf_rejects and kpss_rejects:
        return "unit root"
    return "ambiguous"


def test_series(name: str, s: pd.Series, trending: bool, form: str) -> dict:
    """All tests for one series in one form ('level' or 'difference')."""
    s = s.dropna()
    row = {"series": name, "form": form, "n": len(s), "first": str(s.index.min()) if len(s) else "",
           "last": str(s.index.max()) if len(s) else ""}
    if len(s) < MIN_OBS:
        row["call"] = "too short"
        return row
    reg_adf, reg_kpss = ("ct", "ct") if (trending and form == "level") else ("c", "c")
    row["spec"] = "constant + trend" if reg_adf == "ct" else "constant"
    row["adf_stat"], row["adf_p"], row["adf_lags"] = _adf(s, reg_adf)
    row["kpss_stat"], row["kpss_p"] = _kpss(s, reg_kpss)
    row["call"] = call(row["adf_p"], row["kpss_p"])
    if form == "level":
        try:
            row["za_stat"], row["za_p"], row["za_break"] = _zivot_andrews(s, "ct" if trending else "c")
        except Exception as err:  # ZA can fail on short or degenerate series; record, do not stop
            row["za_break"] = f"failed: {type(err).__name__}"
    return row


def unit_root_table(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (s, trending) in prepare(panel).items():
        rows.append(test_series(name, s, trending, "level"))
        rows.append(test_series(name, s.diff(), False, "difference"))
    cols = ["series", "form", "spec", "n", "first", "last", "adf_stat", "adf_p", "adf_lags",
            "kpss_stat", "kpss_p", "call", "za_stat", "za_p", "za_break"]
    table = pd.DataFrame(rows)
    return table.reindex(columns=[c for c in cols if c in table.columns])


def order_of_integration(table: pd.DataFrame) -> pd.DataFrame:
    """One line per series: level call, difference call and a plain summary."""
    wide = table.pivot(index="series", columns="form", values="call")
    def summary(r):
        lv, df = r.get("level"), r.get("difference")
        if lv == "stationary":
            return "I(0)"
        if lv == "unit root" and df == "stationary":
            return "I(1)"
        if lv == "too short" or df == "too short":
            return "too short"
        return "check by hand"
    wide["summary"] = wide.apply(summary, axis=1)
    return wide[["level", "difference", "summary"]]


def johansen_table(panel: pd.DataFrame, k_ar_diff: int = 2) -> pd.DataFrame:
    """Johansen trace test per group: number of cointegrating relations at 5%."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    series = {name: s for name, (s, _) in prepare(panel).items()}
    rows = []
    for label, cols in COINTEGRATION_GROUPS.items():
        names = [f"log {c}" if f"log {c}" in series else c for c in cols]
        if any(n not in series for n in names):
            continue
        data = pd.concat([series[n] for n in names], axis=1, keys=names).dropna()
        if len(data) < MIN_OBS:
            continue
        res = coint_johansen(data.values, det_order=0, k_ar_diff=k_ar_diff)
        rank = 0
        for r in range(len(names)):
            if res.lr1[r] > res.cvt[r, 1]:  # column 1 = 5% critical value
                rank = r + 1
            else:
                break
        for r in range(len(names)):
            rows.append({
                "group": label, "series": ", ".join(names), "n": len(data), "k_ar_diff": k_ar_diff,
                "null_rank_le": r, "trace_stat": float(res.lr1[r]), "crit_5pct": float(res.cvt[r, 1]),
                "rejects": bool(res.lr1[r] > res.cvt[r, 1]), "rank_at_5pct": rank,
            })
    return pd.DataFrame(rows)


def load_panel() -> pd.DataFrame:
    path = PATHS["processed"] / "analysis_quarterly.csv"
    if not path.exists():
        raise SystemExit("Run `make data` first: data/processed/analysis_quarterly.csv is missing.")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="Q")
    return df


def main() -> int:
    panel = load_panel()
    PATHS["tables"].mkdir(parents=True, exist_ok=True)

    table = unit_root_table(panel)
    table.to_csv(PATHS["tables"] / "unit_roots.csv", index=False)
    summary = order_of_integration(table)
    print("Order of integration (rule: ADF and KPSS must agree; see src/models/diagnostics.py)\n")
    print(summary.to_string())

    joh = johansen_table(panel)
    joh.to_csv(PATHS["tables"] / "cointegration.csv", index=False)
    if len(joh):
        print("\nJohansen trace test (5%): cointegrating relations found")
        print(joh.drop_duplicates("group")[["group", "n", "rank_at_5pct"]].to_string(index=False))

    ambiguous = summary[summary["summary"] == "check by hand"].index.tolist()
    if ambiguous:
        print(f"\nNeeds your judgement ({len(ambiguous)}): {', '.join(ambiguous)}")
    print(f"\nWritten: {PATHS['tables'] / 'unit_roots.csv'} and cointegration.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
