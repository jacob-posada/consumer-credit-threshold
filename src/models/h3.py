"""H3: does stress build in some borrower groups before others?  python -m src.models.h3

Steps 18-19 (spec: h3, amendment 2026-11-29). Primary groups: credit card delinquency by age (six
bands, 2005Q1 on) and by zip-code income quartile (2016Q1 on). Secondary: delinquency by loan type
(reported, does not decide). All series are NY Fed flows into serious delinquency, four-quarter
moving sums. Main tests use first differences (step 7); levels are a robustness check.

Lead test, per group g:
    d_agg[t] = c + sum_{j=1..4} a_j d_agg[t-j] + b_1 d_g[t-1] + sum_{j=2..4} b_j d_g[t-j] + pandemic[t] + e
  "g leads the aggregate by at least two quarters" = b_2..b_4 jointly non-zero (Wald, Newey-West
  errors with 4 lags because the moving sums overlap), Holm-adjusted across the primary groups,
  adjusted p <= 0.05. The aggregate excludes g: the equal-weighted mean of the other groups in the
  same family (loan types: weighted by lagged balances). Cross-correlations at leads 0-8 and the
  reverse test (aggregate leads g) are reported alongside.

Divergence: eigenvalues of the correlation matrix of the standardized group series, run separately
for age and for income. A component passes if its eigenvalue exceeds the 95th percentile of the
same eigenvalue in 5,000 comparator data sets in which each series is circular-block-resampled
(blocks of 8 quarters) on its own: same length and autocorrelation, no shared movement. Groups
diverge beyond noise if a component beyond the first passes. The first component's score is the
stress index; its variance share is tracked in rolling 32-quarter windows.

H3: full support if both a primary group leads and divergence passes; partial if one; refuted if neither.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PATHS, spec
from src.models.h1 import load_panel
from src.models.lp import newey_west_cov, ols

AGE = ["age_cc_18_29", "age_cc_30_39", "age_cc_40_49", "age_cc_50_59", "age_cc_60_69", "age_cc_70plus"]
INCOME = ["inc_q1", "inc_q2", "inc_q3", "inc_q4"]
LOAN = {"lt_auto": "bal_auto", "lt_cc": "bal_cc", "lt_mortgage": "bal_mortgage", "lt_heloc": "bal_heloc"}
LAGS, MIN_LEAD, NW_LAGS, ALPHA = 4, 2, 4, 0.05


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def excluded_aggregate(panel: pd.DataFrame, cols: list[str], g: str, weights: dict[str, str] | None = None) -> pd.Series:
    others = [c for c in cols if c != g]
    if weights is None:
        return panel[others].mean(axis=1, skipna=False)
    w = pd.concat([panel[weights[c]].shift(1) for c in others], axis=1, keys=others)
    return (panel[others] * w).sum(axis=1, min_count=len(others)) / w.sum(axis=1, min_count=len(others))


def transform(s: pd.Series, form: str) -> pd.Series:
    return s.diff() if form == "differences" else s


def cross_correlations(group: pd.Series, agg: pd.Series, kmax: int) -> pd.Series:
    """corr(group[t-k], agg[t]): a peak at k > 0 means the group moves first."""
    return pd.Series({k: group.shift(k).corr(agg) for k in range(kmax + 1)}, name="corr")


def lead_test(group: pd.Series, agg: pd.Series, pandemic: pd.Series, lags: int = LAGS, min_lead: int = MIN_LEAD) -> dict:
    """Wald test that lags min_lead..lags of `group` predict `agg`, given agg's own lags and group lag 1."""
    parts = {"y": agg}
    for j in range(1, lags + 1):
        parts[f"agg_L{j}"] = agg.shift(j)
        parts[f"g_L{j}"] = group.shift(j)
    parts["pandemic"] = pandemic.astype(float)
    d = pd.DataFrame(parts).dropna()
    regs = [c for c in d.columns if c != "y"]
    if d["pandemic"].nunique() < 2:
        regs.remove("pandemic")
    X = np.column_stack([np.ones(len(d)), d[regs].values])
    beta, resid, xtx_inv = ols(d["y"].values, X)
    cov = newey_west_cov(X, resid, xtx_inv, NW_LAGS)
    idx = [1 + regs.index(f"g_L{j}") for j in range(min_lead, lags + 1)]
    b, V = beta[idx], cov[np.ix_(idx, idx)]
    F = float(b @ np.linalg.pinv(V) @ b) / len(idx)
    dof = len(d) - X.shape[1]
    return {"F": F, "p": float(1 - stats.f.cdf(F, len(idx), dof)), "n": len(d), "k": X.shape[1],
            "sum_lead_coefs": float(b.sum())}


def lead_lag_family(panel: pd.DataFrame, cols: list[str], form: str, weights: dict | None = None) -> pd.DataFrame:
    kmax = spec()["h3"]["lead_lag_max"]
    rows = []
    for g in cols:
        agg = transform(excluded_aggregate(panel, cols, g, weights), form)
        grp = transform(panel[g], form)
        cc = cross_correlations(grp, agg, kmax)
        fwd = lead_test(grp, agg, panel["pandemic"])
        rev = lead_test(agg, grp, panel["pandemic"])
        rows.append({"group": g, "lead_F": fwd["F"], "lead_p": fwd["p"], "reverse_p": rev["p"],
                     "sum_lead_coefs": fwd["sum_lead_coefs"], "n": fwd["n"],
                     "peak_k": int(cc.idxmax()), "peak_corr": float(cc.max()), "corr_k0": float(cc[0])})
    return pd.DataFrame(rows).set_index("group")


def block_resample(x: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
    return x[idx]


def eigenvalues(M: np.ndarray) -> np.ndarray:
    Z = (M - M.mean(0)) / M.std(0, ddof=1)
    return np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]


def parallel_analysis(data: pd.DataFrame, reps: int, block: int = 8, seed: int = 0) -> pd.DataFrame:
    M = data.dropna().values
    obs = eigenvalues(M)
    rng = np.random.default_rng(seed)
    sims = np.array([eigenvalues(np.column_stack([block_resample(M[:, j], block, rng) for j in range(M.shape[1])]))
                     for _ in range(reps)])
    p95 = np.quantile(sims, 0.95, axis=0)
    share = obs / obs.sum()
    return pd.DataFrame({"eigenvalue": obs, "share": share, "noise_95pct": p95, "passes": obs > p95},
                        index=pd.RangeIndex(1, len(obs) + 1, name="component"))


def stress_index(data: pd.DataFrame, window: int = 32) -> tuple[pd.Series, pd.Series]:
    d = data.dropna()
    Z = (d - d.mean()) / d.std(ddof=1)
    vals, vecs = np.linalg.eigh(np.corrcoef(Z.values, rowvar=False))
    v = vecs[:, -1] * np.sign(vecs[:, -1].sum())
    index = pd.Series(Z.values @ v, index=d.index, name="stress_index")
    roll = {}
    for end in range(window, len(d) + 1):
        roll[d.index[end - 1]] = eigenvalues(d.values[end - window:end])[0] / d.shape[1]
    return index, pd.Series(roll, name="first_component_share")


def verdict(primary: pd.DataFrame, divergence: dict[str, pd.DataFrame]) -> str:
    leads = (primary["lead_p_holm"] <= ALPHA).any()
    diverge = any(pa["passes"].iloc[1:].any() for pa in divergence.values())
    if leads and diverge:
        return "fully supported: a primary group leads the aggregate and groups diverge beyond noise"
    if leads or diverge:
        return "partially supported: " + ("a primary group leads the aggregate" if leads else "groups diverge beyond noise")
    return "refuted: no primary group leads and no component beyond the first exceeds noise"


def run(panel: pd.DataFrame, form: str = "differences", reps: int | None = None) -> dict:
    reps = spec()["h3"]["parallel_analysis_reps"] if reps is None else reps
    age = lead_lag_family(panel, AGE, form)
    inc = lead_lag_family(panel, INCOME, form)
    primary = pd.concat([age, inc])
    adj = holm(primary["lead_p"].to_dict())
    primary["lead_p_holm"] = pd.Series(adj)
    loans = lead_lag_family(panel, list(LOAN), form, weights=LOAN)
    div = {name: parallel_analysis(panel[cols].apply(lambda s: transform(s, form)), reps)
           for name, cols in [("age", AGE), ("income", INCOME)]}
    return {"primary": primary, "loans": loans, "divergence": div, "verdict": verdict(primary, div)}


def stress_beta_contrast(panel: pd.DataFrame, high: str, low: str, reference: list[str],
                         form: str = "points") -> dict:
    """H3b (amendment 2026-11-29): does `high` move more than `low` per point of common movement?

    Regress (d high - d low) on d reference, where reference is the equal-weighted mean of groups that are
    neither, plus the pandemic indicator; the slope is beta_high - beta_low, in percentage points of
    delinquency per point of reference movement. Newey-West errors (4 lags). Each group's own beta is
    reported too (its change on d reference).

    form="logs" is the POST-HOC check (amendment 2026-12-09): every series, and the reference mean, in
    natural logs before differencing, so slopes are elasticities (percent change per percent change in
    the reference). It cannot change the H3b verdict. Each group's mean level is reported with it.
    """
    if form not in ("points", "logs"):
        raise ValueError(f"form must be 'points' or 'logs', not {form!r}")
    f = np.log if form == "logs" else (lambda s: s)
    ref = f(panel[reference].mean(axis=1, skipna=False)).diff()
    dh, dl = f(panel[high]).diff(), f(panel[low]).diff()
    out = {"high": high, "low": low, "reference": ", ".join(reference), "form": form}
    if form == "logs":
        both = panel[[high, low]].dropna()
        out["mean_level_high"], out["mean_level_low"] = float(both[high].mean()), float(both[low].mean())
    for name, y in [("beta_high", dh), ("beta_low", dl), ("difference", dh - dl)]:
        d = pd.DataFrame({"y": y, "ref": ref, "pandemic": panel["pandemic"].astype(float)}).dropna()
        cols = ["ref"] + (["pandemic"] if d["pandemic"].nunique() > 1 else [])
        X = np.column_stack([np.ones(len(d)), d[cols].values])
        beta, resid, xtx_inv = ols(d["y"].values, X)
        cov = newey_west_cov(X, resid, xtx_inv, NW_LAGS)
        b, se = float(beta[1]), float(np.sqrt(cov[1, 1]))
        out[name], out[f"se_{name}"] = b, se
        if name == "difference":
            out["p_difference"] = float(2 * (1 - stats.t.cdf(abs(b / se), len(d) - X.shape[1])))
            out["n"] = len(d)
    return out


H3B_CONTRASTS = {
    "income: lowest vs highest quartile (main)": ("inc_q1", "inc_q4", ["inc_q2", "inc_q3"]),
    "age: 18-29 vs 60-69": ("age_cc_18_29", "age_cc_60_69", ["age_cc_30_39", "age_cc_40_49", "age_cc_50_59"]),
}


def run_h3b(panel: pd.DataFrame, form: str = "points") -> pd.DataFrame:
    rows = [{"contrast": k, **stress_beta_contrast(panel, *v, form=form)} for k, v in H3B_CONTRASTS.items()]
    return pd.DataFrame(rows).set_index("contrast")


def main() -> int:
    if "--h3b" in sys.argv:
        panel = load_panel()
        PATHS["tables"].mkdir(parents=True, exist_ok=True)
        res = run_h3b(panel)
        res.to_csv(PATHS["tables"] / "h3b_stress_beta.csv")
        print("H3b: stress beta, change in a group's delinquency per point of change in the reference groups (first differences)")
        print(res.drop(columns="reference").round(3).T.to_string())
        main_p = res.iloc[0]["p_difference"]; main_d = res.iloc[0]["difference"]
        ok = main_p <= ALPHA and main_d > 0
        print(f"\nVerdict (main contrast, needs difference > 0 with p <= {ALPHA}): "
              + ("supported: low-income areas' delinquency moves more than high-income areas' with the same common movement" if ok
                 else "refuted: no larger response in low-income areas"))
        logs = run_h3b(panel, form="logs")
        logs.to_csv(PATHS["tables"] / "h3b_stress_beta_logs_posthoc.csv")
        print("\nPOST-HOC (amendment 2026-12-09; cannot change the verdict above): the same regressions in logs,"
              "\nso slopes are percent changes per percent change in the reference groups")
        print(logs.drop(columns=["reference", "form"]).round(3).T.to_string())
        print(f"\nWritten: {PATHS['tables']}/h3b_stress_beta.csv and h3b_stress_beta_logs_posthoc.csv")
        return 0
    panel = load_panel()
    PATHS["tables"].mkdir(parents=True, exist_ok=True)
    for form in ("differences", "levels"):
        label = "MAIN (first differences)" if form == "differences" else "ROBUSTNESS (levels)"
        res = run(panel, form)
        print(f"\n{label}")
        print("  Lead tests: do lags 2-4 of the group predict the aggregate of the other groups? (Holm across 10 primary groups)")
        print(res["primary"].round(3).to_string())
        print("\n  Secondary, loan types (aggregate of the others weighted by lagged balances):")
        print(res["loans"].round(3).to_string())
        for name, pa in res["divergence"].items():
            print(f"\n  Parallel analysis, {name} (comparator: each series block-resampled on its own)")
            print(pa.round(3).to_string())
        print(f"\n  Verdict ({form}): {res['verdict']}")
        res["primary"].to_csv(PATHS["tables"] / f"h3_lead_tests_{form}.csv")
        res["loans"].to_csv(PATHS["tables"] / f"h3_loan_types_{form}.csv")
        for name, pa in res["divergence"].items():
            pa.to_csv(PATHS["tables"] / f"h3_parallel_{name}_{form}.csv")
    for name, cols in [("age", AGE), ("income", INCOME)]:
        idx, share = stress_index(panel[cols].diff())
        pd.concat([idx, share], axis=1).to_csv(PATHS["tables"] / f"h3_stress_index_{name}.csv")
    print(f"\nWritten: {PATHS['tables']}/h3_*.csv (lead tests, parallel analysis, stress index)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
