"""H2: is there a debt-service threshold?  python -m src.models.h2

Step 14: threshold regression on last quarter's debt-service ratio (spec: threshold), with the
pre-registered identification checks (detrended burden, crisis quarters dropped) and the
trimming and burn-in sensitivity. Step 15 (regime-split projections) and later steps extend this file.

Equations (amendment 2026-11-29 fixes what the frozen spec left open):
  main      change in the flow into serious delinquency, all loans except student loans
  parallel  real spending growth
  switching regressors  constant, real revolving credit growth (the coefficient H2 is about)
  fixed controls        the outcome lagged one quarter, the change in unemployment, pandemic indicator
  threshold variable    TDSP lagged one quarter
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import PATHS, spec
from src.models import threshold as th
from src.models.h1 import load_panel

OUTCOMES = {"delinquency": "main", "spending": "parallel"}
EXPECTED_SIGN = {"delinquency": +1, "spending": -1}   # H2: above the threshold credit raises delinquency more, spending less


def equation(panel: pd.DataFrame, outcome: str) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    dlog = lambda s: 100 * np.log(s).diff()
    y = panel["lt_all_ex_student"].diff() if outcome == "delinquency" else dlog(panel[spec()["variables"]["spending"]])
    Xs = pd.DataFrame({"const": 1.0, "credit_growth": dlog(panel["real_" + spec()["variables"]["credit"]])}, index=panel.index)
    Xf = pd.DataFrame({"outcome_L1": y.shift(1), "d_unemployment": panel["UNRATE"].diff(),
                       "pandemic": panel["pandemic"].astype(float)}, index=panel.index)
    return y, Xs, Xf


def burden(panel: pd.DataFrame, detrended: bool = False, burn_in: int | None = None) -> pd.Series:
    cfg = spec()["threshold"]
    s = panel[cfg["variable"]]
    if detrended:
        d = cfg["identification"]["checks"]["detrended_burden"]
        s = th.hp_gap(s, d["hp_lambda"], d["burn_in_quarters"] if burn_in is None else burn_in).reindex(panel.index)
    return s.shift(cfg["lag"])


def crisis_mask(index: pd.PeriodIndex) -> np.ndarray:
    a, b = (pd.Period(x, freq="Q") for x in spec()["threshold"]["identification"]["checks"]["exclude_crisis"]["drop_quarters"])
    return np.array([(p < a) or (p > b) for p in index])


def run(panel: pd.DataFrame, outcome: str, reps: int | None = None) -> dict:
    cfg = spec()["threshold"]
    reps = cfg["bootstrap_reps"] if reps is None else reps
    y, Xs, Xf = equation(panel, outcome)
    res = {"main": th.fit(y, Xs, Xf, burden(panel), cfg["trim"], reps, focus="credit_growth")}
    res["detrended"] = th.fit(y, Xs, Xf, burden(panel, detrended=True), cfg["trim"], reps, focus="credit_growth")
    keep = crisis_mask(panel.index)
    res["without_crisis"] = th.split_difference(y[keep], Xs[keep], Xf[keep], burden(panel)[keep],
                                                res["main"]["threshold"], "credit_growth")
    return res


def sensitivity(panel: pd.DataFrame, outcome: str, reps: int | None = None) -> pd.DataFrame:
    cfg = spec()["threshold"]
    reps = cfg["bootstrap_reps"] if reps is None else reps
    y, Xs, Xf = equation(panel, outcome)
    rows = []
    for trim in (0.10, 0.20):
        r = th.fit(y, Xs, Xf, burden(panel), trim, reps, focus="credit_growth")
        rows.append({"check": f"level, trim {trim:.2f}", **_row(r)})
    for b in (8, 16):
        r = th.fit(y, Xs, Xf, burden(panel, True, b), cfg["trim"], reps, focus="credit_growth")
        rows.append({"check": f"detrended, burn-in {b}", **_row(r)})
    return pd.DataFrame(rows).set_index("check")


def _row(r: dict) -> dict:
    return {k: r.get(k) for k in ("threshold", "interval", "p_value", "n_low", "n_high", "difference", "p_difference")}


def verdict(res: dict, outcome: str) -> str:
    """Spec support rule for the threshold part of H2 (the response comparison is step 15)."""
    alpha = spec()["inference"]["threshold_null_pvalue"]
    m, d, c = res["main"], res["detrended"], res["without_crisis"]
    if m["p_value"] > alpha:
        return "refuted: no threshold (bootstrap p > 0.10)"
    sign = np.sign(m["difference"])
    if sign != EXPECTED_SIGN[outcome]:
        return "threshold found, but the regime difference has the opposite sign to H2"
    if d["p_value"] > alpha or np.sign(d["difference"]) != sign:
        return "not separable from the crisis: the detrended-burden test does not confirm it"
    if "difference" not in c or np.sign(c["difference"]) != sign:
        return "not separable from the crisis: the sign does not hold without the crisis quarters"
    return "threshold part supported (responses compared in step 15)"


def describe(name: str, r: dict) -> str:
    lo, hi = r["interval"]
    return (f"  {name:<14} threshold {r['threshold']:.2f} (90% interval {lo:.2f} to {hi:.2f}), bootstrap p = {r['p_value']:.3f}, "
            f"quarters low/high {r['n_low']}/{r['n_high']}, {r['first']} to {r['last']}\n"
            f"  {'':<14} credit coefficient low {r['coef_low']:.3f}, high {r['coef_high']:.3f}, "
            f"difference {r['difference']:.3f} (p = {r['p_difference']:.3f})")


def main() -> int:
    panel = load_panel()
    PATHS["tables"].mkdir(parents=True, exist_ok=True)
    rows = []
    for outcome, role in OUTCOMES.items():
        print(f"\n{outcome.upper()} ({role} equation): threshold in last quarter's debt-service ratio")
        res = run(panel, outcome)
        print(describe("level", res["main"]))
        print(describe("detrended gap", res["detrended"]))
        c = res["without_crisis"]
        if "difference" in c:
            print(f"  without crisis  same threshold, quarters low/high {c['n_low']}/{c['n_high']}: difference "
                  f"{c['difference']:.3f} (p = {c['p_difference']:.3f})")
        else:
            print(f"  without crisis  quarters low/high {c['n_low']}/{c['n_high']}: {c['note']}")
        v = verdict(res, outcome)
        print(f"  Verdict ({role}): {v}")
        sens = sensitivity(panel, outcome)
        print("  Sensitivity:"); print(sens.round(3).to_string())
        sens.to_csv(PATHS["tables"] / f"h2_threshold_sensitivity_{outcome}.csv")
        for name in ("main", "detrended"):
            rows.append({"outcome": outcome, "check": name, **_row(res[name])})
            res[name]["lr_path"].rename("LR").to_csv(PATHS["tables"] / f"h2_lr_path_{outcome}_{name}.csv")
        rows.append({"outcome": outcome, "check": "without_crisis", **{k: c.get(k) for k in ("n_low", "n_high", "difference", "p_difference")}})
        rows.append({"outcome": outcome, "check": "verdict", "threshold": None, "interval": v})
    pd.DataFrame(rows).to_csv(PATHS["tables"] / "h2_threshold.csv", index=False)
    print(f"\nWritten: {PATHS['tables'] / 'h2_threshold.csv'} and the sensitivity and LR-path tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
