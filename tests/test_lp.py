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
