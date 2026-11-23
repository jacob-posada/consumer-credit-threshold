"""Tests for the unit-root diagnostics. Synthetic series with a known answer.

The statistical tests need statsmodels; those tests are skipped where it is missing.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import diagnostics as d

sm = pytest.importorskip("statsmodels", reason="statsmodels not installed")


def idx(n):
    return pd.period_range("2000Q1", periods=n, freq="Q")


def test_call_rule_is_the_stated_one():
    assert d.call(0.01, 0.50) == "stationary"
    assert d.call(0.60, 0.01) == "unit root"
    assert d.call(0.01, 0.01) == "ambiguous"
    assert d.call(0.60, 0.50) == "ambiguous"


def test_random_walk_is_unit_root_and_noise_is_stationary():
    rng = np.random.default_rng(0)
    walk = pd.Series(np.cumsum(rng.normal(size=200)), index=idx(200))
    noise = pd.Series(rng.normal(size=200), index=idx(200))
    assert d.test_series("walk", walk, False, "level")["call"] == "unit root"
    assert d.test_series("noise", noise, False, "level")["call"] == "stationary"
    assert d.test_series("walk", walk.diff(), False, "difference")["call"] == "stationary"


def test_short_series_is_flagged_not_tested():
    s = pd.Series(np.arange(10.0), index=idx(10))
    assert d.test_series("x", s, False, "level")["call"] == "too short"


def test_johansen_finds_one_relation_for_cointegrated_pair():
    rng = np.random.default_rng(1)
    common = np.cumsum(rng.normal(size=250))
    a = common + rng.normal(scale=0.3, size=250)
    b = 2 * common + rng.normal(scale=0.3, size=250)
    panel = pd.DataFrame({"PCECC96": np.exp(a / 100) * 100, "real_REVOLSL": np.exp(b / 100) * 100}, index=idx(250))
    table = d.johansen_table(panel)
    assert table["rank_at_5pct"].iloc[0] == 1


def test_prepare_logs_the_model_series_and_skips_missing_columns():
    panel = pd.DataFrame({"PCECC96": [100.0, 101.0, 102.0], "UNRATE": [5.0, 5.1, 5.2]}, index=idx(3))
    out = d.prepare(panel)
    assert set(out) == {"log PCECC96", "UNRATE"}
    assert out["log PCECC96"][1] is True
