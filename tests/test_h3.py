"""H3 tests on simulated data with known answers."""

import numpy as np
import pandas as pd
import pytest

from src.models import h3


def idx(n):
    return pd.period_range("1990Q1", periods=n, freq="Q")


def test_holm_matches_hand_calculation():
    adj = h3.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_excluded_aggregate_leaves_out_the_tested_group():
    p = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "z": [5.0, 6.0]})
    assert list(h3.excluded_aggregate(p, ["x", "y", "z"], "x")) == [4.0, 5.0]


def test_lead_test_finds_a_group_that_moves_two_quarters_first():
    rng = np.random.default_rng(0)
    n = 400
    g = pd.Series(rng.normal(size=n), index=idx(n))
    agg = 0.6 * g.shift(2).fillna(0) + pd.Series(rng.normal(scale=0.5, size=n), index=idx(n))
    pandemic = pd.Series(0, index=idx(n))
    assert h3.lead_test(g, agg, pandemic)["p"] < 0.001
    assert h3.lead_test(agg, g, pandemic)["p"] > 0.01         # the reverse does not hold
    assert h3.cross_correlations(g, agg, 8).idxmax() == 2


def test_lead_test_ignores_same_quarter_and_one_quarter_movement():
    rng = np.random.default_rng(1)
    n = 400
    g = pd.Series(rng.normal(size=n), index=idx(n))
    agg = 0.8 * g.shift(1).fillna(0) + pd.Series(rng.normal(scale=0.5, size=n), index=idx(n))
    assert h3.lead_test(g, agg, pd.Series(0, index=idx(n)))["p"] > 0.01


def _factors(n, k, seed):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, k))
    load = np.zeros((6, k))
    load[:, 0] = 1.0
    if k > 1:
        load[:3, 1], load[3:, 1] = 1.0, -1.0
    return pd.DataFrame(f @ load.T + 0.4 * rng.normal(size=(n, 6)), index=idx(n))


def test_parallel_analysis_counts_planted_components():
    one = h3.parallel_analysis(_factors(200, 1, 2), reps=200)
    two = h3.parallel_analysis(_factors(200, 2, 3), reps=200)
    assert one["passes"].tolist()[:2] == [True, False]
    assert two["passes"].tolist()[:3] == [True, True, False]


def test_block_resample_keeps_length_and_values():
    rng = np.random.default_rng(4)
    x = np.arange(50.0)
    y = h3.block_resample(x, 8, rng)
    assert len(y) == 50 and set(y) <= set(x)


def test_verdict_rule():
    prim = pd.DataFrame({"lead_p_holm": [0.01, 0.5]})
    yes = pd.DataFrame({"passes": [True, True]})
    no = pd.DataFrame({"passes": [True, False]})
    assert h3.verdict(prim, {"age": yes}).startswith("fully")
    assert h3.verdict(prim, {"age": no}).startswith("partially")
    assert h3.verdict(pd.DataFrame({"lead_p_holm": [0.5]}), {"age": no}).startswith("refuted")


def test_stress_beta_contrast_recovers_planted_amplitudes():
    rng = np.random.default_rng(6)
    n = 300
    common = np.cumsum(rng.normal(size=n))
    p = pd.DataFrame({
        "hi": 2.0 * common + 0.2 * rng.normal(size=n).cumsum(),
        "lo": 0.5 * common + 0.2 * rng.normal(size=n).cumsum(),
        "r1": common + 0.2 * rng.normal(size=n).cumsum(),
        "r2": common + 0.2 * rng.normal(size=n).cumsum(),
        "pandemic": 0,
    }, index=idx(n))
    r = h3.stress_beta_contrast(p, "hi", "lo", ["r1", "r2"])
    assert r["beta_high"] == pytest.approx(2.0, abs=0.15) and r["beta_low"] == pytest.approx(0.5, abs=0.15)
    assert r["difference"] == pytest.approx(1.5, abs=0.2) and r["p_difference"] < 0.001


def test_stress_beta_contrast_in_logs_separates_base_from_sensitivity():
    # Planted: both groups have the same elasticity (1.0) to the common factor, but "hi" sits on a
    # base three times higher. In points "hi" moves about three times as much; in logs the difference is 0.
    rng = np.random.default_rng(7)
    n = 300
    common = 0.05 * np.cumsum(rng.normal(size=n))
    noise = lambda: 0.01 * rng.normal(size=n).cumsum()
    p = pd.DataFrame({
        "hi": 6.0 * np.exp(common + noise()),
        "lo": 2.0 * np.exp(common + noise()),
        "r1": 4.0 * np.exp(common + noise()),
        "r2": 4.0 * np.exp(common + noise()),
        "pandemic": 0,
    }, index=idx(n))
    pts = h3.stress_beta_contrast(p, "hi", "lo", ["r1", "r2"])
    logs = h3.stress_beta_contrast(p, "hi", "lo", ["r1", "r2"], form="logs")
    assert pts["difference"] > 0.5 and pts["p_difference"] < 0.001
    assert logs["beta_high"] == pytest.approx(1.0, abs=0.1) and logs["beta_low"] == pytest.approx(1.0, abs=0.1)
    assert abs(logs["difference"]) < 0.1 and logs["p_difference"] > 0.05
    assert logs["mean_level_high"] == pytest.approx(3 * logs["mean_level_low"], rel=0.15)


def test_stress_beta_contrast_rejects_unknown_form():
    p = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0], "c": [1.0, 2.0], "pandemic": 0})
    with pytest.raises(ValueError):
        h3.stress_beta_contrast(p, "a", "b", ["c"], form="percent")
