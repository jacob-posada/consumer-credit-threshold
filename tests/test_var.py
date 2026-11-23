"""Tests for the VAR code on simulated data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from src.models import var


def simulate(n=4000, seed=0):
    """y1 = 0.5 * y1[-1] + e1;  y2 = 0.3 * y2[-1] + 0.4 * y1[-1] + e2 (y1 ordered first)."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t, 0] = 0.5 * y[t - 1, 0] + rng.normal()
        y[t, 1] = 0.3 * y[t - 1, 1] + 0.4 * y[t - 1, 0] + rng.normal()
    return pd.DataFrame(y, columns=["a", "b"], index=pd.period_range("1000Q1", periods=n, freq="Q"))


def test_fit_recovers_coefficients():
    m = var.fit(simulate(), 1)
    A = m["A"][0]
    assert A == pytest.approx(np.array([[0.5, 0.0], [0.4, 0.3]]), abs=0.05)


def test_stability_modulus_matches_known_eigenvalues():
    assert var.max_eigenvalue_modulus([np.array([[0.5, 0], [0.4, 0.3]])]) == pytest.approx(0.5)
    assert var.max_eigenvalue_modulus([np.array([[1.1, 0], [0, 0.2]])]) > 1


def test_companion_with_two_lags_has_expected_shape():
    A = [np.eye(2) * 0.2, np.eye(2) * 0.1]
    assert var.companion(A).shape == (4, 4)


def test_impact_response_is_lower_triangular_and_respects_ordering():
    m = var.fit(simulate(), 1)
    theta = var.irf(m["A"], m["sigma"], 5)
    assert abs(theta[0, 0, 1]) < 1e-12            # the first variable does not react to the second on impact
    assert theta[0, 1, 0] == pytest.approx(0.0, abs=0.06)  # true impact of shock a on b is zero here


def test_response_at_horizon_one_matches_true_coefficient():
    m = var.fit(simulate(), 1)
    theta = var.irf(m["A"], m["sigma"], 3)
    # unit-variance shock to a raises b by 0.4 one quarter later
    assert theta[1, 1, 0] == pytest.approx(0.4, abs=0.05)


def test_fevd_rows_sum_to_one_and_first_variable_ignores_second_shock():
    m = var.fit(simulate(), 1)
    shares = var.fevd(m["A"], m["sigma"], 8)
    assert np.allclose(shares.sum(axis=2), 1.0)
    assert shares[0, 0, 1] < 1e-12          # on impact the first variable ignores the second shock
    assert shares[8, 0, 1] < 0.01           # later, only estimation noise


def test_exogenous_regressor_is_not_counted_as_a_lag():
    d = simulate(300)
    ex = pd.DataFrame({"pandemic": 0.0}, index=d.index)
    ex.iloc[100:105] = 1.0
    m = var.fit(d, 2, ex)
    assert m["n_exog"] == 1 and len(m["A"]) == 2


def test_bootstrap_band_covers_true_cumulative_response():
    d = simulate(300, seed=2)
    m = var.fit(d, 1)
    draws = var.bootstrap_irf(m, d, None, 4, response=1, shock=0, cumulative=True, reps=200, seed=1)
    # true cumulative response of b to a one-sd shock in a: Phi_h[1,0] cumulated
    A = np.array([[0.5, 0.0], [0.4, 0.3]])
    phi = [np.linalg.matrix_power(A, h)[1, 0] for h in range(5)]
    true = np.cumsum(phi)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    assert ((lo <= true + 0.15) & (true - 0.15 <= hi)).all()
