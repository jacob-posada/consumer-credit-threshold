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
from src.models import iv, lp, var


def build_system(panel: pd.DataFrame, burden: bool = True, saving: bool = False) -> pd.DataFrame:
    """The system variables, in the spec's order, in model form (burden=False drops the debt-service ratio)."""
    v = spec()["variables"]
    dlog = lambda s: 100 * np.log(s).diff()
    system = pd.DataFrame({
        "unemployment": panel["UNRATE"],
        "income_growth": dlog(panel["DSPIC96"]),
        "inflation": dlog(panel["PCEPI"]),
        "spending_growth": dlog(panel[v["spending"]]),
        "credit_growth": dlog(panel["real_" + v["credit"]]),
        "burden": panel[v["burden"]],
        "policy_rate": panel["FEDFUNDS"],
    })
    system = system if burden else system.drop(columns="burden")
    if saving:  # amendment 2026-11-22: saving rate ordered after income, before prices and spending
        system.insert(list(system.columns).index("income_growth") + 1, "saving_rate", panel["PSAVERT"])
    return system


def run_lp(panel: pd.DataFrame, lags: int | None = None, se: str = "hc1", drop_pandemic: bool = False,
           burden: bool = True, saving: bool = False) -> pd.DataFrame:
    cfg = spec()["local_projections"]
    system = build_system(panel, burden, saving)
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
        bands=tuple(cfg["bands"]) + (1 - spec()["inference"]["alpha"],),
    )


def summarize(res: pd.DataFrame) -> dict:
    """What the spec asks H1 to report. "Significant" means the 95% band (alpha = 0.05 in the spec) excludes zero.

    Support needs a positive significant response in quarters 1-4. Support ends at the first later
    horizon whose band includes zero. The headline is the 20-quarter cumulative response with its bands.
    (A draft that took the global maximum over all horizons as the "peak" was dropped: in a thin sample
    it picks up noise. An earlier draft also used the 90% band as the test; the spec's level is 5%.)
    """
    lo, hi = spec()["local_projections"]["support_horizons"]
    early = res.loc[lo:hi]
    sig_early = early[early["lo95"] > 0]
    first = int(sig_early.index[0]) if len(sig_early) else None
    ends = None
    if first is not None:
        later = res.loc[first + 1:]
        lost = later[later["lo95"] <= 0]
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


def significant_horizons(res: pd.DataFrame) -> list[int]:
    """Horizons 1..H where the 95% band excludes zero (h=0 is zero by construction)."""
    r = res.loc[1:]
    return [int(h) for h in r.index[(r["lo95"] > 0) | (r["hi95"] < 0)]]


def kill_condition_met(lp_res: pd.DataFrame, var_res: pd.DataFrame) -> dict:
    """Spec: H1 is refuted if there is no significant response at any horizon in both LP and VAR."""
    a, b = significant_horizons(lp_res), significant_horizons(var_res)
    return {"kill_condition_met": not a and not b, "lp_significant_horizons": a, "var_significant_horizons": b}


def run_var(panel: pd.DataFrame, lags: int | None = None, reps: int | None = None, burden: bool = True,
            saving: bool = False) -> dict:
    """Least-squares VAR in the spec's ordering: stability, credit-shock response of spending, variance shares."""
    cfg = spec()["var"]
    p = lags or cfg["lags"]
    reps = reps if reps is not None else spec()["threshold"]["bootstrap_reps"]
    horizons = spec()["local_projections"]["horizons"]
    system = build_system(panel, burden, saving)
    exog = panel[["pandemic"]].astype(float)
    model = var.fit(system, p, exog)
    cols = model["columns"]
    spend, credit = cols.index("spending_growth"), cols.index("credit_growth")

    theta = var.irf(model["A"], model["sigma"], horizons)
    point = np.cumsum(theta[:, spend, credit])
    draws = var.bootstrap_irf(model, system, exog, horizons, spend, credit, cumulative=True, reps=reps)
    out = pd.DataFrame({"response": point}, index=pd.RangeIndex(horizons + 1, name="h"))
    for level in tuple(spec()["local_projections"]["bands"]) + (1 - spec()["inference"]["alpha"],):
        pct = int(round(level * 100))
        out[f"lo{pct}"] = np.nanquantile(draws, 0.5 - level / 2, axis=0)
        out[f"hi{pct}"] = np.nanquantile(draws, 0.5 + level / 2, axis=0)
    shares = var.fevd(model["A"], model["sigma"], horizons)[:, spend, :]
    fevd = pd.DataFrame(shares, columns=cols, index=pd.RangeIndex(horizons + 1, name="h")).loc[[1, 4, 8, 12, 20]]
    return {
        "irf": out,
        "fevd": fevd,
        "max_eigenvalue": var.max_eigenvalue_modulus(model["A"]),
        "n": model["n"], "k_per_equation": 1 + model["k"] * p + model["n_exog"],
        "sample": f"{model['index'][0]} to {model['index'][-1]}",
    }


def sign_agreement(lp_res: pd.DataFrame, var_res: pd.DataFrame) -> dict:
    """Spec rule: a hypothesis is supported only if LP and VAR agree in sign at the tested horizons (1-4)."""
    lo, hi = spec()["local_projections"]["support_horizons"]
    hs = range(lo, hi + 1)
    signs = {h: (float(np.sign(lp_res.loc[h, "response"])), float(np.sign(var_res.loc[h, "response"]))) for h in hs}
    return {"agree_at_all_tested_horizons": all(a == b for a, b in signs.values()), "signs_lp_var": signs}


def run_saving_state(panel: pd.DataFrame) -> pd.DataFrame:
    """Exploratory test (amendment 2026-11-22): is the spending response to a credit shock different when the
    household cushion is thin? State = saving rate in the previous quarter below its median over non-pandemic
    quarters. The rule is fixed here; it is not tuned."""
    cfg = spec()["local_projections"]
    system = build_system(panel, saving=True)
    saving = panel["PSAVERT"]
    median = saving[panel["pandemic"] == 0].median()
    state = (saving.shift(1) < median).astype(float).where(saving.shift(1).notna())
    outcome = 100 * np.log(panel[spec()["variables"]["spending"]])
    before = ["unemployment", "income_growth", "inflation", "spending_growth"]
    return lp.project_state(
        outcome, system["credit_growth"], state, system[before], system,
        horizons=cfg["horizons"], lags=cfg["lags"], flag=panel["pandemic"], bands=tuple(cfg["bands"]))


WEAK_F = 10.0  # the usual rule of thumb for a single instrument (Staiger and Stock)


def iv_controls(panel: pd.DataFrame, system: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(variables ordered before credit, extra controls). Spec: lagged delinquency and UNRATE;
    UNRATE is already in the system, and the delinquency is the card flow, lagged one quarter."""
    before = system[["unemployment", "income_growth", "inflation", "spending_growth"]]
    extra = panel[["lt_cc"]].shift(1).rename(columns={"lt_cc": "card_delinquency_L1"})
    return before, extra


def first_stage_by_lag(panel: pd.DataFrame, max_lag: int = 8) -> pd.DataFrame:
    """Robust first-stage F of DRTSCLCC lagged 0..max_lag, with the full control set. Uses no outcome."""
    system = build_system(panel)
    before, extra = iv_controls(panel, system)
    lags = spec()["local_projections"]["lags"] + 1
    w = pd.concat([before, lp.lagged(system, lags), extra, panel["pandemic"].rename("flag")], axis=1)
    rows = []
    for L in range(max_lag + 1):
        r = iv.first_stage(system["credit_growth"], panel["DRTSCLCC"].shift(L).rename("z").to_frame(), w)
        rows.append({"lag": L, "first_stage_F": r["F"], "coef": r["coef"][0], "n": r["n"]})
    return pd.DataFrame(rows).set_index("lag")


def run_iv(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Step 11. Instrument lag: the one with the largest first-stage F (amendment 2026-11-29), chosen
    before the second stage is run. Responses are scaled to the same one-sd shock as the recursive LP."""
    cfg = spec()["local_projections"]
    fs = first_stage_by_lag(panel)
    lag = int(fs["first_stage_F"].idxmax())
    system = build_system(panel)
    before, extra = iv_controls(panel, system)
    n_lags = cfg["lags"] + 1
    ctrl = pd.concat([before, lp.lagged(system, n_lags)], axis=1)
    sc = pd.concat([system["credit_growth"].rename("x"), ctrl], axis=1).dropna()
    _, rx, _ = lp.ols(sc["x"].values, np.column_stack([np.ones(len(sc)), sc.drop(columns="x").values]))
    sigma = float(rx.std(ddof=ctrl.shape[1] + 1))
    res = iv.project_iv(
        100 * np.log(panel[spec()["variables"]["spending"]]), system["credit_growth"],
        panel["DRTSCLCC"].shift(lag).rename("lending_standards").to_frame(), before, system,
        extra_controls=extra, horizons=cfg["horizons"], lags=cfg["lags"], flag=panel["pandemic"], scale=sigma)
    return res, fs, lag


def recursive_shock(panel: pd.DataFrame) -> pd.Series:
    """The H1 credit shock: credit growth minus what the variables ordered before it (same quarter)
    and five lags of the system explain. Same construction as the local projections."""
    system = build_system(panel)
    before = system[["unemployment", "income_growth", "inflation", "spending_growth"]]
    ctrl = pd.concat([before, lp.lagged(system, spec()["local_projections"]["lags"] + 1)], axis=1)
    data = pd.concat([system["credit_growth"].rename("x"), ctrl], axis=1).dropna()
    _, resid, _ = lp.ols(data["x"].values, np.column_stack([np.ones(len(data)), data.drop(columns="x").values]))
    return pd.Series(resid, index=data.index, name="credit_shock")


def _joint_test(y: pd.Series, regs: pd.DataFrame) -> dict:
    data = pd.concat([y.rename("y"), regs], axis=1).dropna()
    X = np.column_stack([np.ones(len(data)), data[regs.columns].values])
    beta, resid, xtx_inv = lp.ols(data["y"].values, X)
    cov = lp.hc1_cov(X, resid, xtx_inv)
    idx = list(range(1, X.shape[1]))
    F = iv.robust_wald(beta, cov, idx)
    from scipy import stats
    p = float(1 - stats.f.cdf(F, len(idx), len(data) - X.shape[1]))
    return {"F": F, "p": p, "n": len(data), "restrictions": len(idx)}


def placebo(panel: pd.DataFrame) -> pd.DataFrame:
    """Step 12. Can quarters before t predict the credit shock at t? If so, the shock is confounded.

    (a) As frozen: the shock on spending growth at t-4..t-1. Those lags are already controls in the
        shock, so this is zero by construction and is reported only to show that.
    (b) Amendment 2026-11-29: the shock on information it was not built from: spending growth at
        t-8..t-6 (beyond the five lags), and t-1..t-4 of the saving rate, lending standards and card
        delinquency. Rejection at 5% signals a confounded shock.
    """
    shock = recursive_shock(panel)
    g = 100 * np.log(panel[spec()["variables"]["spending"]]).diff()
    rows = {}
    rows["(a) spending growth t-4..t-1 (as frozen; zero by construction)"] = _joint_test(
        shock, pd.concat({f"g_L{k}": g.shift(k) for k in range(1, 5)}, axis=1))
    rows["(b1) spending growth t-8..t-6"] = _joint_test(
        shock, pd.concat({f"g_L{k}": g.shift(k) for k in range(6, 9)}, axis=1))
    outside = {"saving_rate": panel["PSAVERT"], "lending_standards": panel["DRTSCLCC"], "card_delinquency": panel["lt_cc"]}
    for name, s in outside.items():
        rows[f"(b) {name} t-4..t-1"] = _joint_test(shock, pd.concat({f"{name}_L{k}": s.shift(k) for k in range(1, 5)}, axis=1))
    allb = pd.concat([g.shift(k).rename(f"g_L{k}") for k in range(6, 9)]
                     + [s.shift(k).rename(f"{n}_L{k}") for n, s in outside.items() for k in range(1, 5)], axis=1)
    rows["(b) all of the above jointly"] = _joint_test(shock, allb)
    return pd.DataFrame(rows).T


def load_long_panel(start: str = "1970Q1") -> pd.DataFrame:
    """Macro series only, from `start`, built from the raw FRED files (the long-sample check)."""
    from src.clean.macro import build_macro
    from src.config import sources

    s = spec()
    long_spec = {**s, "sample": {**s["sample"], "start": start}}
    panel, _ = build_macro(PATHS["raw"], long_spec, sources()["fred"])
    return panel


def long_sample_report(start: str = "1970Q1", reps: int | None = None) -> tuple[pd.DataFrame, dict]:
    panel = load_long_panel(start)
    return run_lp(panel, burden=False), run_var(panel, reps=reps, burden=False)


def load_panel() -> pd.DataFrame:
    path = PATHS["processed"] / "analysis_quarterly.csv"
    if not path.exists():
        raise SystemExit("Run `make data` first: data/processed/analysis_quarterly.csv is missing.")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="Q")
    return df


def main() -> int:
    # With no flags, run everything (as `make h1` does); flags select sections after the main estimates.
    if not any(a.startswith("--") for a in sys.argv[1:]):
        sys.argv += ["--iv", "--placebo", "--saving", "--long"]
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

    print("\nVAR (least squares, spec ordering, 4 lags, pandemic indicator); bootstrap bands")
    v = run_var(panel)
    v["irf"].to_csv(PATHS["tables"] / "h1_var_irf.csv")
    v["fevd"].to_csv(PATHS["tables"] / "h1_var_fevd.csv")
    print(f"  sample {v['sample']}, n={v['n']}, {v['k_per_equation']} coefficients per equation")
    flag = "stable" if v["max_eigenvalue"] < 1 else "UNSTABLE: report this and do not read the long horizons"
    print(f"  largest eigenvalue modulus of the companion matrix: {v['max_eigenvalue']:.3f} ({flag})")
    print(v["irf"].loc[[1, 2, 3, 4, 8, 12, 16, 20]].round(3).to_string())
    print("\n  Share of the variance of spending growth due to each shock")
    print(v["fevd"].round(3).to_string())
    agree = sign_agreement(res, v["irf"])
    kill = kill_condition_met(res, v["irf"])
    print(f"\nH1 kill condition (no significant response at any horizon, 5% level, in both LP and VAR): {kill}")
    print(f"LP and VAR agree in sign at quarters 1-4: {agree['agree_at_all_tested_horizons']}  {agree['signs_lp_var']}")
    print(f"Written: {PATHS['tables'] / 'h1_var_irf.csv'} and h1_var_fevd.csv")

    if "--iv" in sys.argv:
        print("\nInstrument (step 11): banks' card lending standards (DRTSCLCC), two-stage least squares")
        res_iv, fs, lag = run_iv(panel)
        fs.to_csv(PATHS["tables"] / "h1_iv_first_stage.csv"); res_iv.to_csv(PATHS["tables"] / "h1_iv.csv")
        print("  First stage by lag (robust F; under 10 means weak):")
        print(fs.round(3).to_string())
        weak = fs.loc[lag, "first_stage_F"] < WEAK_F
        print(f"  Lag used: {lag}. Weak instrument: {weak}")
        pick = [0, 1, 2, 3, 4, 8, 12, 20]
        print(res_iv.loc[pick, ["response", "lo95", "hi95", "ar_p", "first_stage_F"]].round(3).to_string())
        if weak:
            print("  Spec rule (instrument.if_weak): the recursive estimates are the main H1 result. The 2SLS bands are not "
                  "reliable; the Anderson-Rubin p-values (ar_p) remain valid but have little power.")

    if "--placebo" in sys.argv:
        print("\nPlacebo (step 12): can earlier quarters predict the credit shock? (robust F; p < 0.05 = confounded)")
        pl = placebo(panel)
        pl.to_csv(PATHS["tables"] / "h1_placebo.csv")
        print(pl.round(3).to_string())

    if "--saving" in sys.argv:
        print("\nSaving-rate checks (amendment 2026-11-22), main sample")
        lp_s = run_lp(panel, saving=True)
        var_s = run_var(panel, saving=True)
        lp_s.to_csv(PATHS["tables"] / "h1_saving_lp.csv"); var_s["irf"].to_csv(PATHS["tables"] / "h1_saving_var_irf.csv")
        pick = [1, 2, 3, 4, 8, 12, 20]
        print(f"  LP with saving rate in the system (k={int(lp_s['k'].max())}); response and 95% band")
        print(lp_s.loc[pick, ["response", "lo95", "hi95"]].round(3).to_string())
        print(f"  VAR with saving rate (max eigenvalue {var_s['max_eigenvalue']:.3f}); response and 95% band")
        print(var_s["irf"].loc[pick, ["response", "lo95", "hi95"]].round(3).to_string())
        print(f"  Kill condition with the saving rate included: {kill_condition_met(lp_s, var_s['irf'])}")
        st = run_saving_state(panel)
        st.to_csv(PATHS["tables"] / "h1_saving_state.csv")
        print("\n  Thin-cushion quarters (state 1) versus the rest (state 0): response to a credit shock")
        cols = ["response_state1", "response_state0", "difference", "se_difference", "p_difference", "n_state1", "n_state0"]
        print(st.loc[pick, cols].round(3).to_string())

    if "--long" in sys.argv:
        print("\nLong-sample check (amendment 2026-11-22): 1970Q1 on, no debt-service ratio")
        long_lp, long_var = long_sample_report()
        long_lp.to_csv(PATHS["tables"] / "h1_long_lp.csv")
        long_var["irf"].to_csv(PATHS["tables"] / "h1_long_var_irf.csv")
        print(f"  LP: n={int(long_lp['n'].min())}-{int(long_lp['n'].max())}, k={int(long_lp['k'].max())};  "
              f"VAR: {long_var['sample']}, n={long_var['n']}, max eigenvalue {long_var['max_eigenvalue']:.3f}")
        pick = [1, 2, 3, 4, 8, 12, 20]
        print("  LP response and 90% band"); print(long_lp.loc[pick, ["response", "lo90", "hi90"]].round(3).to_string())
        print("  VAR response and 90% band"); print(long_var["irf"].loc[pick, ["response", "lo90", "hi90"]].round(3).to_string())
        print(f"  Same kill condition on the long sample: {kill_condition_met(long_lp, long_var['irf'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
