"""Tests for the local projection engine, on simulated data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from src.models import lp


def simulate(n=3000, effect=0.4, seed=0):
    """Credit growth is an iid shock e. Spending growth responds to last quarter's shock only,
    so under the recursive ordering (spending before credit) the true cumulative response is
    0 at h=0 and `effect` from h=1 on."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1900Q1", periods=n, freq="Q")
    e = rng.normal(size=n)
    noise = rng.normal(scale=0.5, size=n)
    spend_growth = noise.copy()
    spend_growth[1:] += effect * e[:-1]
    out = pd.Series(np.cumsum(spend_growth), index=idx)  # 100*log spending
    credit = pd.Series(e, index=idx)
    spend = pd.Series(spend_growth, index=idx)
    return out, credit, spend


def run(out, credit, spend, **kw):
    system = pd.DataFrame({"spending_growth": spend, "credit_growth": credit})
    return lp.project(out, credit, system[["spending_growth"]], system, horizons=4, lags=2, **kw)


def test_recovers_known_cumulative_response():
    out, credit, spend = simulate()
    res = run(out, credit, spend)
    assert res.loc[0, "response"] == 0.0 and np.isnan(res.loc[0, "se"])  # zero by construction at h=0
    for h in (1, 2, 3, 4):
        assert res.loc[h, "response"] == pytest.approx(0.4, abs=0.08)


def test_zero_effect_is_not_found_significant():
    out, credit, spend = simulate(effect=0.0, seed=3)
    res = run(out, credit, spend)
    later = res.loc[1:]
    assert (later["lo90"] < 0).all() and (later["hi90"] > 0).all()


def test_bands_are_ordered_and_90_is_wider_than_68():
    out, credit, spend = simulate(n=400)
    res = run(out, credit, spend)
    r = res.loc[1:]
    assert (r["lo90"] < r["lo68"]).all() and (r["hi90"] > r["hi68"]).all()
    assert ((r["lo68"] < r["response"]) & (r["response"] < r["hi68"])).all()


def test_response_is_per_one_sd_shock():
    """Scaling the shock variable by 10 must not change the estimated response."""
    out, credit, spend = simulate(n=500)
    a = run(out, credit, spend)
    b = run(out, credit * 10, spend)
    assert np.allclose(a["response"], b["response"], atol=1e-6)


def test_newey_west_and_hc1_agree_on_point_estimates():
    out, credit, spend = simulate(n=400)
    a, b = run(out, credit, spend), run(out, credit, spend, se="nw")
    assert np.allclose(a["response"], b["response"])
    assert (b.loc[1:, "se"] > 0).all()


def test_window_flag_marks_every_quarter_that_touches_a_flagged_one():
    idx = pd.period_range("2000Q1", periods=6, freq="Q")
    flag = pd.Series([0, 0, 1, 0, 0, 0], index=idx)
    assert list(lp.window_flag(flag, 0)) == [0, 0, 1, 0, 0, 0]
    assert list(lp.window_flag(flag, 2)) == [1, 1, 1, 0, 0, 0]


def test_lagged_names_and_alignment():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    out = lp.lagged(df, 2)
    assert list(out.columns) == ["a_L1", "a_L2"]
    assert out["a_L1"].iloc[2] == 2.0 and np.isnan(out["a_L2"].iloc[1])


def test_system_without_burden_drops_only_that_column():
    from src.models import h1

    idx = pd.period_range("2000Q1", periods=8, freq="Q")
    panel = pd.DataFrame({c: np.linspace(1, 2, 8) for c in
                          ["UNRATE", "DSPIC96", "PCEPI", "PCECC96", "real_REVOLSL", "TDSP", "FEDFUNDS"]}, index=idx)
    full, short = h1.build_system(panel), h1.build_system(panel, burden=False)
    assert "burden" in full and "burden" not in short
    assert list(short.columns) == [c for c in full.columns if c != "burden"]


def _frame(lo95, hi95):
    h = pd.RangeIndex(0, len(lo95), name="h")
    return pd.DataFrame({"lo95": lo95, "hi95": hi95, "response": 0.0}, index=h)


def test_kill_condition_needs_no_significant_horizon_in_both_models():
    from src.models import h1

    quiet = _frame([0, -1, -1, -1], [0, 1, 1, 1])
    loud = _frame([0, 0.1, -1, -1], [0, 1, 1, 1])
    assert h1.kill_condition_met(quiet, quiet)["kill_condition_met"] is True
    assert h1.kill_condition_met(loud, quiet)["kill_condition_met"] is False
    assert h1.kill_condition_met(quiet, loud)["lp_significant_horizons"] == []


def test_state_dependent_projection_finds_effect_only_in_its_state():
    """Credit moves spending one quarter later only when state == 1."""
    rng = np.random.default_rng(5)
    n = 4000
    idx = pd.period_range("1000Q1", periods=n, freq="Q")
    e = rng.normal(size=n)
    state = (rng.random(n) < 0.5).astype(float)
    g = rng.normal(scale=0.5, size=n)
    g[1:] += 0.5 * e[:-1] * state[:-1]
    out = pd.Series(np.cumsum(g), index=idx)
    system = pd.DataFrame({"spending_growth": g, "credit_growth": e}, index=idx)
    res = lp.project_state(out, system["credit_growth"], pd.Series(state, index=idx),
                           system[["spending_growth"]], system, horizons=3, lags=2)
    assert res.loc[2, "response_state1"] == pytest.approx(0.5, abs=0.1)
    assert res.loc[2, "response_state0"] == pytest.approx(0.0, abs=0.1)
    assert res.loc[2, "p_difference"] < 0.01


def test_saving_rate_is_ordered_after_income_and_before_prices():
    from src.models import h1

    idx = pd.period_range("2000Q1", periods=8, freq="Q")
    panel = pd.DataFrame({c: np.linspace(1, 2, 8) for c in
                          ["UNRATE", "DSPIC96", "PCEPI", "PCECC96", "real_REVOLSL", "TDSP", "FEDFUNDS", "PSAVERT"]}, index=idx)
    cols = list(h1.build_system(panel, saving=True).columns)
    assert cols.index("income_growth") + 1 == cols.index("saving_rate") < cols.index("inflation")


def test_joint_test_detects_predictability_and_ignores_noise():
    from src.models import h1

    rng = np.random.default_rng(7)
    idx = pd.period_range("1000Q1", periods=2000, freq="Q")
    a = pd.Series(rng.normal(size=2000), index=idx)
    y_pred = 0.3 * a.shift(1) + pd.Series(rng.normal(size=2000), index=idx)
    y_noise = pd.Series(rng.normal(size=2000), index=idx)
    regs = pd.DataFrame({"a_L1": a.shift(1), "a_L2": a.shift(2)})
    assert h1._joint_test(y_pred, regs)["p"] < 0.01
    assert h1._joint_test(y_noise, regs)["p"] > 0.01
