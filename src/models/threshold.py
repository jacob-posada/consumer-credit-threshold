"""Threshold regression (Hansen 1996, 2000), numpy only.

Model: y = Xs'theta_L * 1{q <= g} + Xs'theta_H * 1{q > g} + Xf'phi + e
Xs switches with the regime; Xf (controls) does not. g is chosen by grid search over the
observed values of q, keeping at least `trim` of the observations in each regime.

- Test of no threshold: sup-F = n (SSR0 - SSR(g_hat)) / SSR(g_hat). Its p-value comes from
  Hansen's (1996) fixed-regressor bootstrap with heteroskedastic errors: y* = e_hat * N(0, 1),
  re-estimated under both models at every grid point.
- Interval for g: Hansen (2000) likelihood-ratio inversion, LR(g) = n (SSR(g) - SSR(g_hat)) / SSR(g_hat);
  the set of g with LR(g) <= c, where c = -2 log(1 - sqrt(level)) (5.94 at 90%, 7.35 at 95%).
  This is the homoskedastic version; the bootstrap p-value is robust to heteroskedasticity.
- Regime difference: theta_H - theta_L for a named regressor, with an HC1 standard error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.models.lp import hc1_cov


def lr_critical(level: float) -> float:
    return float(-2 * np.log(1 - np.sqrt(level)))


def _ssr(y: np.ndarray, X: np.ndarray) -> float:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    return float(r @ r)


def grid(q: np.ndarray, trim: float) -> np.ndarray:
    """Candidate thresholds: observed q values leaving at least `trim` of observations in each regime."""
    n = len(q)
    m = int(np.ceil(trim * n))
    s = np.sort(q)
    cands = np.unique(s[m - 1: n - m])
    return np.array([g for g in cands if (q <= g).sum() >= m and (q > g).sum() >= m])


def _design(Xs: np.ndarray, Xf: np.ndarray, low: np.ndarray) -> np.ndarray:
    return np.column_stack([Xs * low[:, None], Xs * (~low)[:, None], Xf])


def ssr_path(y, Xs, Xf, q, gammas) -> np.ndarray:
    return np.array([_ssr(y, _design(Xs, Xf, q <= g)) for g in gammas])


def fit(y: pd.Series, Xs: pd.DataFrame, Xf: pd.DataFrame, q: pd.Series, trim: float = 0.15,
        reps: int = 1000, seed: int = 0, level: float = 0.90, focus: str | None = None) -> dict:
    """Estimate the threshold, test it, build its interval and the regime difference for `focus`."""
    data = pd.concat([y.rename("_y"), Xs, Xf, q.rename("_q")], axis=1).dropna()
    yv, qv = data["_y"].values, data["_q"].values
    S, F_ = data[Xs.columns].values, data[Xf.columns].values
    n = len(data)
    gammas = grid(qv, trim)
    if len(gammas) == 0:
        raise ValueError("no admissible threshold: sample too small for the trimming")

    X0 = np.column_stack([S, F_])
    ssr0 = _ssr(yv, X0)
    path = ssr_path(yv, S, F_, qv, gammas)
    i = int(np.argmin(path))
    g_hat, ssr1 = float(gammas[i]), float(path[i])
    sup_f = n * (ssr0 - ssr1) / ssr1

    # fixed-regressor bootstrap (heteroskedastic): residuals from the threshold model
    low = qv <= g_hat
    X1 = _design(S, F_, low)
    b1 = np.linalg.lstsq(X1, yv, rcond=None)[0]
    e = yv - X1 @ b1
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(reps):
        ys = e * rng.standard_normal(n)
        s0 = _ssr(ys, X0)
        s1 = ssr_path(ys, S, F_, qv, gammas).min()
        exceed += n * (s0 - s1) / s1 >= sup_f
    p_value = exceed / reps if reps else np.nan

    lr = n * (path - ssr1) / ssr1
    inside = gammas[lr <= lr_critical(level)]

    out = {"n": n, "threshold": g_hat, "sup_F": float(sup_f), "p_value": float(p_value),
           "interval": (float(inside.min()), float(inside.max())), "interval_level": level,
           "n_low": int(low.sum()), "n_high": int((~low).sum()),
           "first": str(data.index.min()), "last": str(data.index.max()),
           "grid": (float(gammas.min()), float(gammas.max())), "lr_path": pd.Series(lr, index=gammas)}
    if focus is not None:
        out.update(regime_difference(yv, S, F_, low, list(Xs.columns).index(focus)))
    return out


def regime_difference(yv, S, F_, low, j) -> dict:
    """theta_H - theta_L for column j of Xs, HC1 standard error, given a regime split `low`."""
    X = _design(S, F_, low)
    xtx_inv = np.linalg.pinv(X.T @ X)
    b = xtx_inv @ X.T @ yv
    r = yv - X @ b
    cov = hc1_cov(X, r, xtx_inv)
    k = S.shape[1]
    c = np.zeros(X.shape[1]); c[k + j], c[j] = 1.0, -1.0
    d, se = float(c @ b), float(np.sqrt(c @ cov @ c))
    dof = max(len(yv) - X.shape[1], 1)
    return {"coef_low": float(b[j]), "coef_high": float(b[k + j]), "difference": d, "se_difference": se,
            "p_difference": float(2 * (1 - stats.t.cdf(abs(d / se), dof))) if se > 0 else np.nan}


def split_difference(y: pd.Series, Xs: pd.DataFrame, Xf: pd.DataFrame, q: pd.Series, gamma: float, focus: str) -> dict:
    """Regime difference at a given threshold (used for the without-crisis check)."""
    data = pd.concat([y.rename("_y"), Xs, Xf, q.rename("_q")], axis=1).dropna()
    low = data["_q"].values <= gamma
    out = {"n": len(data), "n_low": int(low.sum()), "n_high": int((~low).sum())}
    if out["n_low"] < Xs.shape[1] + 2 or out["n_high"] < Xs.shape[1] + 2:
        out["note"] = "too few quarters in one regime to estimate"
        return out
    out.update(regime_difference(data["_y"].values, data[Xs.columns].values, data[Xf.columns].values,
                                 low, list(Xs.columns).index(focus)))
    return out


def one_sided_hp(s: pd.Series, lam: float) -> pd.Series:
    """Trend at each t from an HP filter run on data up to t only (no look-ahead)."""
    s = s.dropna()
    vals = s.values
    trend = np.full(len(vals), np.nan)
    for t in range(len(vals)):
        m = t + 1
        if m < 3:
            trend[t] = vals[t]
            continue
        D = np.zeros((m - 2, m))
        for i in range(m - 2):
            D[i, i:i + 3] = [1.0, -2.0, 1.0]
        tr = np.linalg.solve(np.eye(m) + lam * D.T @ D, vals[:m])
        trend[t] = tr[-1]
    return pd.Series(trend, index=s.index)


def hp_gap(s: pd.Series, lam: float, burn_in: int) -> pd.Series:
    """s minus its one-sided HP trend, with the first `burn_in` quarters set to missing."""
    s = s.dropna()
    gap = s - one_sided_hp(s, lam)
    gap.iloc[:burn_in] = np.nan
    return gap
