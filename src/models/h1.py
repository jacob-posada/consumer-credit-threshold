"""H1: how long does credit growth sustain real spending?  python -m src.models.h1

Step 9: recursive credit shock and local projections (spec/main_spec.yaml).
Later steps add the VAR (10), the instrument (11) and the placebo (12) to this file.

Variables enter as the spec's ordering says. The model series are I(1) (step 7), so real
income, prices, spending and credit enter as quarterly log changes in percent; the
unemployment rate, the debt-service ratio and the federal funds rate enter in levels.
Outcome: cumulative change in 100*log real spending, from the quarter before the shock.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import PATHS, spec
from src.models import lp


def build_system(panel: pd.DataFrame) -> pd.DataFrame:
    """The seven system variables, in the spec's order, in model form."""
    v = spec()["variables"]
    dlog = lambda s: 100 * np.log(s).diff()
    return pd.DataFrame({
        "unemployment": panel["UNRATE"],
        "income_growth": dlog(panel["DSPIC96"]),
        "inflation": dlog(panel["PCEPI"]),
        "spending_growth": dlog(panel[v["spending"]]),
        "credit_growth": dlog(panel["real_" + v["credit"]]),
        "burden": panel[v["burden"]],
        "policy_rate": panel["FEDFUNDS"],
    })


def run_lp(panel: pd.DataFrame, lags: int | None = None, se: str = "hc1", drop_pandemic: bool = False) -> pd.DataFrame:
    cfg = spec()["local_projections"]
    system = build_system(panel)
    outcome = 100 * np.log(panel[spec()["variables"]["spending"]])
    flag = panel["pandemic"]
    if drop_pandemic:
        system = system.where(flag == 0)
        outcome = outcome.where(flag == 0)
        flag = None
    before = ["unemployment", "income_growth", "inflation", "spending_growth"]
    return lp.project(
        outcome_log=outcome,
        shock=system["credit_growth"],
        contemporaneous=system[before],
        system=system,
        horizons=cfg["horizons"],
        lags=lags or cfg["lags"],
        flag=flag,
        se=se,
        bands=tuple(cfg["bands"]),
    )


def summarize(res: pd.DataFrame) -> dict:
    """What the spec asks H1 to report, defined before reading the results where possible.

    Support needs a positive response whose 90% band excludes zero in quarters 1-4. The support
    ends at the first later horizon whose 90% band includes zero. The headline is the 20-quarter
    cumulative response with its bands. (A draft that took the global maximum over all horizons as
    the "peak" was dropped: in a thin sample it picks up noise.)
    """
    lo, hi = spec()["local_projections"]["support_horizons"]
    early = res.loc[lo:hi]
    sig_early = early[early["lo90"] > 0]
    first = int(sig_early.index[0]) if len(sig_early) else None
    ends = None
    if first is not None:
        later = res.loc[first + 1:]
        lost = later[later["lo90"] <= 0]
        ends = int(lost.index[0]) if len(lost) else None
    h_last = int(res.index.max())
    return {
        "positive_significant_in_1_4": first is not None,
        "first_significant_horizon": first,
        "response_at_first_significant": float(res.loc[first, "response"]) if first is not None else None,
        "significance_lost_at": ends,
        "net_effect_20q": float(res.loc[h_last, "response"]),
        "net_effect_20q_90band": (float(res.loc[h_last, "lo90"]), float(res.loc[h_last, "hi90"])),
        "net_effect_20q_68band": (float(res.loc[h_last, "lo68"]), float(res.loc[h_last, "hi68"])),
    }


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

    res = run_lp(panel)
    res.to_csv(PATHS["tables"] / "h1_local_projections.csv")
    show = res[["response", "lo68", "hi68", "lo90", "hi90", "n", "k"]].round(3)
    print("Cumulative response of real spending (100*log points) to a one-sd credit shock\n")
    print(show.to_string())
    s = summarize(res)
    print("\nSummary")
    for key, val in s.items():
        print(f"  {key}: {val}")
    thin = res[res["n"] < 3 * res["k"]]
    if len(thin):
        print(f"\nCaution: at horizons {int(thin.index.min())}-{int(thin.index.max())} there are fewer than 3 observations "
              f"per coefficient (n={int(thin['n'].min())}-{int(thin['n'].max())}, k={int(thin['k'].max())}); "
              "read the bands, not the point estimates.")
    print(f"\nWritten: {PATHS['tables'] / 'h1_local_projections.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
