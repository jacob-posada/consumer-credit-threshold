"""Tests for 2SLS local projections on simulated data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from src.models import iv


def simulate(n=4000, effect=0.5, seed=0, strength=1.0):
    """Credit x is driven by an instrument z and by a confounder u that also moves the outcome.
    OLS is biased; 2SLS recovers `effect` (same-quarter effect, so cumulative response = effect at h=0)."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1000Q1", periods=n, freq="Q")
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    x = strength * z + u + rng.normal(size=n)
    g = effect * x + 1.5 * u + rng.normal(size=n)
    out = pd.Series(np.cumsum(g), index=idx)
    df = pd.DataFrame({"x": x, "z": z}, index=idx)
    return out, df


def run(out, df, **kw):
    system = pd.DataFrame({"other": np.zeros(len(df))}, index=df.index) + np.random.default_rng(9).normal(size=(len(df), 1))
    return iv.project_iv(out, df["x"], df[["z"]], system.iloc[:, :0], system, horizons=2, lags=1, **kw)


def test_2sls_removes_confounding_that_biases_ols():
    out, df = simulate()
    res = run(out, df)
    assert res.loc[0, "response"] == pytest.approx(0.5, abs=0.08)
    ols_slope = np.polyfit(df["x"], out.diff().fillna(0), 1)[0]
    assert ols_slope > 0.8           # OLS is pulled up by the confounder


def test_strong_instrument_has_large_first_stage_f_and_weak_one_small():
    out, df = simulate()
    assert run(out, df).loc[0, "first_stage_F"] > 100
    out, df = simulate(strength=0.0, seed=1)
    assert run(out, df).loc[0, "first_stage_F"] < 10


def test_anderson_rubin_rejects_true_effect_and_accepts_zero_effect():
    out, df = simulate()
    assert run(out, df).loc[0, "ar_p"] < 0.01
    noise = pd.Series(np.cumsum(np.random.default_rng(4).normal(size=len(df))), index=df.index)
    assert run(noise, df).loc[0, "ar_p"] > 0.01


def test_scale_multiplies_response_and_band():
    out, df = simulate(n=800)
    a, b = run(out, df), run(out, df, scale=2.0)
    assert np.allclose(b["response"], 2 * a["response"]) and np.allclose(b["se"], 2 * a["se"])
