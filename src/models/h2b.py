"""H2b (amendment 2026-11-29): does credit's effect weaken as households get stretched?

    python -m src.models.h2b            national interaction and state panel
    python -m src.models.h2b --national only the national local projections (option 1)
    python -m src.models.h2b --panel    only the state panel

National (the frozen spec's "continuous interaction" cross-check): H1 local projections in which
the response to a credit shock changes with last quarter's debt-service ratio (and, separately,
its detrended gap). Primary reading: the interaction at horizon 4; every horizon is reported.

State panel: 50 states and DC, 2004-2025, annual, state and year fixed effects, standard errors
clustered by state. Burden = debt excluding student loans / per capita income, lagged one year.
  delinquency (main):  change in the share of auto, card and mortgage balances 90+ days late
  spending (secondary): per capita spending growth
  controls: income growth, the outcome lagged one year
Two tests per equation, Bonferroni across them: the interaction (p <= 0.025) and the panel threshold
(wild cluster bootstrap p <= 0.05). H2 expects credit to raise delinquency more, and spending less,
where burden is higher.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import PATHS, spec
from src.models import lp, panel as pm
from src.models.h1 import build_system, load_panel
from src.models.h2 import burden as national_burden

PICK = [1, 2, 4, 8, 12, 20]
EXPECTED = {"delinquency": +1, "spending": -1}
ALPHA_INTERACTION, ALPHA_THRESHOLD = 0.025, 0.05


def national(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cfg = spec()["local_projections"]
    system = build_system(panel)
    before = system[["unemployment", "income_growth", "inflation", "spending_growth"]]
    outcomes = {"spending": 100 * np.log(panel[spec()["variables"]["spending"]]), "delinquency": panel["lt_all_ex_student"]}
    states = {"level": national_burden(panel), "detrended": national_burden(panel, detrended=True)}
    out = {}
    for oname, o in outcomes.items():
        for sname, s in states.items():
            out[f"{oname}_{sname}"] = lp.project_interaction(o, system["credit_growth"], s, before, system,
                                                             horizons=cfg["horizons"], lags=cfg["lags"], flag=panel["pandemic"])
    return out


def load_state_panel() -> pd.DataFrame:
    path = PATHS["processed"] / "state_panel.csv"
    if not path.exists():
        raise SystemExit("Run `python -m src.fetch --source states` and `python -m src.clean.states` first.")
    df = pd.read_csv(path).set_index(["state", "year"]).sort_index()
    by = df.groupby(level="state")
    df["burden_L1"] = by["burden"].shift(1)
    df["d_dq"] = by["dq_ex_student"].diff()
    df["d_dq_L1"] = df.groupby(level="state")["d_dq"].shift(1)
    df["spending_growth_L1"] = by["spending_growth"].shift(1)
    return df


EQUATIONS = {
    "delinquency": ("d_dq", ["income_growth", "d_dq_L1"]),
    "spending": ("spending_growth", ["income_growth", "spending_growth_L1"]),
}


def state_panel(df: pd.DataFrame, reps: int | None = None) -> dict:
    cfg = spec()["threshold"]
    reps = cfg["bootstrap_reps"] if reps is None else reps
    res = {}
    for name, (y, controls) in EQUATIONS.items():
        res[name] = {"interaction": pm.interaction(df, y, "credit_growth", "burden_L1", controls),
                     "threshold": pm.threshold(df, y, "credit_growth", "burden_L1", controls, trim=cfg["trim"], reps=reps)}
    return res


POSTHOC_NOTE = ("Checks run after the main result was seen (2026-11-29). They are not pre-registered and "
                "cannot change the verdict; they show whether the result leans on the crisis, particular states, "
                "same-year timing or house prices.")


def posthoc(df: pd.DataFrame) -> pd.DataFrame:
    """The delinquency interaction under each post-hoc check."""
    y, controls = EQUATIONS["delinquency"]
    df = df.copy()
    df["d_dq_next"] = df.groupby(level="state")["d_dq"].shift(-1)
    years = df.index.get_level_values("year")
    st = df.index.get_level_values("state")
    cases = {
        "main result": (df, y, controls),
        "without 2007-2012": (df[(years < 2007) | (years > 2012)], y, controls),
        "without CA, NV, AZ, FL": (df[~st.isin(["CA", "NV", "AZ", "FL"])], y, controls),
        "without HI, UT": (df[~st.isin(["HI", "UT"])], y, controls),
        "next year's delinquency": (df, "d_dq_next", controls),
    }
    if "house_price_growth" in df:
        df["credit_x_house_prices"] = df["credit_growth"] * (df["house_price_growth"] - df["house_price_growth"].mean())
        cases["controlling for house price growth"] = (df, y, controls + ["house_price_growth"])
        cases["... and credit x house price growth"] = (df, y, controls + ["house_price_growth", "credit_x_house_prices"])
    rows = []
    for name, (d, yy, c) in cases.items():
        r = pm.interaction(d, yy, "credit_growth", "burden_L1", c)
        rows.append({"check": name, "interaction": r["coef_g_x_q"], "p": r["p_g_x_q"], "n": r["n"]})
    return pd.DataFrame(rows).set_index("check")


def verdict(r: dict, outcome: str) -> str:
    sign = EXPECTED[outcome]
    i, t = r["interaction"], r["threshold"]
    gradual = i["p_g_x_q"] <= ALPHA_INTERACTION and np.sign(i["coef_g_x_q"]) == sign
    sharp = t["p_value"] <= ALPHA_THRESHOLD and np.sign(t["difference"]) == sign
    if gradual and sharp:
        return "supported: gradual weakening and a threshold"
    if gradual:
        return "supported: credit's effect changes steadily with burden, no sharp threshold"
    if sharp:
        return "supported: a threshold in burden"
    wrong = (i["p_g_x_q"] <= ALPHA_INTERACTION and np.sign(i["coef_g_x_q"]) == -sign) or \
            (t["p_value"] <= ALPHA_THRESHOLD and np.sign(t["difference"]) == -sign)
    return "refuted: a significant effect with the opposite sign to H2" if wrong else "refuted: no significant change with burden"


def main() -> int:
    run_nat = "--panel" not in sys.argv
    run_panel = "--national" not in sys.argv
    PATHS["tables"].mkdir(parents=True, exist_ok=True)
    if run_nat:
        print("NATIONAL (option 1): credit-shock response that changes with last quarter's burden")
        print("  interaction = change in the response per point of burden; primary reading at horizon 4\n")
        for key, res in national(load_panel()).items():
            res.to_csv(PATHS["tables"] / f"h2b_national_{key}.csv")
            print(f"  {key}")
            print(res.loc[PICK, ["response", "interaction", "lo95_interaction", "hi95_interaction", "p_interaction", "n"]].round(3).to_string())
            print()
    if run_panel:
        df = load_state_panel()
        print("STATE PANEL: 50 states and DC, annual, state and year fixed effects, clustered by state")
        rows = []
        for name, r in state_panel(df).items():
            i, t = r["interaction"], r["threshold"]
            role = "main" if name == "delinquency" else "secondary"
            print(f"\n  {name.upper()} ({role}), n = {i['n']}, {i['states']} states, {i['years']}, mean burden {i['burden_mean']:.2f}")
            print(f"    credit at average burden {i['coef_credit_growth']:.4f} (p = {i['p_credit_growth']:.3f})")
            print(f"    interaction with burden  {i['coef_g_x_q']:.4f} (p = {i['p_g_x_q']:.3f}; needs <= {ALPHA_INTERACTION})")
            lo, hi = t["interval"]
            print(f"    threshold {t['threshold']:.3f} (90% interval {lo:.3f} to {hi:.3f}), bootstrap p = {t['p_value']:.3f} "
                  f"(needs <= {ALPHA_THRESHOLD}); state-years low/high {t['n_low']}/{t['n_high']}")
            print(f"    credit below {t['coef_low']:.4f}, above {t['coef_high']:.4f}, difference {t['difference']:.4f} (p = {t['p_difference']:.3f})")
            v = verdict(r, name)
            print(f"    Verdict: {v}")
            rows.append({"outcome": name, **{f"interaction_{k}": val for k, val in i.items()},
                         **{f"threshold_{k}": val for k, val in t.items()}, "verdict": v})
        pd.DataFrame(rows).to_csv(PATHS["tables"] / "h2b_state_panel.csv", index=False)
        ph = posthoc(df)
        ph.to_csv(PATHS["tables"] / "h2b_posthoc.csv")
        print("\n  " + POSTHOC_NOTE)
        print("  Delinquency: credit x burden interaction under each check")
        print(ph.round(4).to_string())
        if "house_price_growth" not in df:
            print("  (House-price checks skipped: run `python -m src.fetch --source states --only house_prices` "
                  "and `python -m src.clean.states` first.)")
        print(f"\nWritten: {PATHS['tables'] / 'h2b_state_panel.csv'} and h2b_national_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
