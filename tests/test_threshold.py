"""Threshold regression tests: a threshold planted at a known level must be found, and none
must be found where there is none. This is the step-14 check on simulated data."""

import numpy as np
import pandas as pd
import pytest

from src.models import threshold as th


def simulate(n=300, gamma=12.0, low_slope=0.2, high_slope=0.8, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1900Q1", periods=n, freq="Q")
    q = pd.Series(rng.uniform(9, 15, n), index=idx)
    x = pd.Series(rng.normal(size=n), index=idx)
    slope = np.where(q <= gamma, low_slope, high_slope)
    y = pd.Series(slope * x + rng.normal(scale=0.5, size=n), index=idx)
    Xs = pd.DataFrame({"const": 1.0, "credit": x}, index=idx)
    Xf = pd.DataFrame({"ctrl": rng.normal(size=n)}, index=idx)
    return y, Xs, Xf, q


def test_finds_planted_threshold_and_rejects_no_threshold():
    y, Xs, Xf, q = simulate()
    r = th.fit(y, Xs, Xf, q, reps=200, focus="credit")
    assert r["threshold"] == pytest.approx(12.0, abs=0.4)
    assert r["p_value"] < 0.01
    assert r["interval"][0] <= 12.0 <= r["interval"][1] + 0.1
    assert r["difference"] == pytest.approx(0.6, abs=0.15)


def test_no_threshold_is_not_found_too_often():
    rejections = 0
    for seed in range(20):
        y, Xs, Xf, q = simulate(n=120, low_slope=0.5, high_slope=0.5, seed=100 + seed)
        rejections += th.fit(y, Xs, Xf, q, reps=99, seed=seed)["p_value"] <= 0.10
    assert rejections <= 5   # nominal 10% of 20 = 2; allow simulation noise


def test_trimming_keeps_enough_observations_in_each_regime():
    q = np.arange(100.0)
    g = th.grid(q, 0.15)
    assert ((q[:, None] <= g).sum(axis=0) >= 15).all() and ((q[:, None] > g).sum(axis=0) >= 15).all()


def test_lr_critical_values_match_hansen():
    assert th.lr_critical(0.90) == pytest.approx(5.94, abs=0.01)
    assert th.lr_critical(0.95) == pytest.approx(7.35, abs=0.01)


def test_one_sided_hp_uses_no_future_data():
    idx = pd.period_range("2000Q1", periods=40, freq="Q")
    s = pd.Series(np.sin(np.arange(40) / 4) + np.arange(40) * 0.1, index=idx)
    changed = s.copy(); changed.iloc[30:] += 50
    a, b = th.one_sided_hp(s, 400000), th.one_sided_hp(changed, 400000)
    assert np.allclose(a.iloc[:30], b.iloc[:30])
    assert not np.allclose(a.iloc[30:], b.iloc[30:])


def test_one_sided_hp_trend_of_a_line_is_the_line_and_burn_in_is_dropped():
    idx = pd.period_range("2000Q1", periods=30, freq="Q")
    line = pd.Series(2.0 + 0.3 * np.arange(30), index=idx)
    assert np.allclose(th.one_sided_hp(line, 400000), line, atol=1e-6)
    gap = th.hp_gap(line, 400000, burn_in=12)
    assert gap.iloc[:12].isna().all() and np.allclose(gap.iloc[12:], 0, atol=1e-6)


def test_verdict_follows_the_preregistered_rule():
    from src.models import h2

    good = {"p_value": 0.01, "difference": 0.5}
    assert h2.verdict({"main": good, "detrended": good, "without_crisis": {"difference": 0.2}}, "delinquency").startswith("threshold part supported")
    assert h2.verdict({"main": {"p_value": 0.4, "difference": 0.5}, "detrended": good, "without_crisis": {}}, "delinquency").startswith("refuted")
    weak = {"p_value": 0.5, "difference": 0.5}
    assert h2.verdict({"main": good, "detrended": weak, "without_crisis": {"difference": 0.2}}, "delinquency").startswith("not separable")
    assert h2.verdict({"main": good, "detrended": good, "without_crisis": {"difference": -0.2}}, "delinquency").startswith("not separable")
    assert "opposite sign" in h2.verdict({"main": good, "detrended": good, "without_crisis": {}}, "spending")
