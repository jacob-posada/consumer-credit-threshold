"""Local projections with a recursively identified shock (numpy only).

For each horizon h = 0..H the cumulative response of an outcome is estimated by OLS:

    y[t+h] - y[t-1] = a + b_h * x[t] + c' z[t] + sum_k d_k' w[t-k] + e[t+h],  k = 1..L+1

x is the shocked variable (credit growth); z are the variables ordered before it, entered
contemporaneously, so b_h is the response to the part of x not explained by them (a Cholesky
shock); w are the system variables, entered with L lags plus one extra "augmentation" lag.
With the extra lag, ordinary heteroskedasticity-robust (HC1) standard errors are valid at every
horizon even though the errors overlap (Montiel Olea and Plagborg-Moller 2021), which is the
"lag-augmented robust" setting in spec/main_spec.yaml. Newey-West errors are available as a
comparison.

Responses are scaled to a one-standard-deviation shock: the standard deviation of the part of x
that the controls do not explain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares. Returns (coefficients, residuals, (X'X)^-1)."""
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    return beta, y - X @ beta, xtx_inv


def hc1_cov(X: np.ndarray, resid: np.ndarray, xtx_inv: np.ndarray) -> np.ndarray:
    n, k = X.shape
    meat = (X * resid[:, None]).T @ (X * resid[:, None])
    return (n / (n - k)) * xtx_inv @ meat @ xtx_inv


def newey_west_cov(X: np.ndarray, resid: np.ndarray, xtx_inv: np.ndarray, bandwidth: int) -> np.ndarray:
    n, k = X.shape
    u = X * resid[:, None]
    meat = u.T @ u
    for lag in range(1, bandwidth + 1):
        weight = 1 - lag / (bandwidth + 1)
        gamma = u[lag:].T @ u[:-lag]
        meat += weight * (gamma + gamma.T)
    return (n / (n - k)) * xtx_inv @ meat @ xtx_inv


def lagged(df: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Columns name_L1 .. name_L{lags}."""
    parts = [df.shift(k).add_suffix(f"_L{k}") for k in range(1, lags + 1)]
    return pd.concat(parts, axis=1)


def window_flag(flag: pd.Series, h: int) -> pd.Series:
    """1 if any quarter t..t+h is flagged (used for the pandemic indicator)."""
    return flag[::-1].rolling(h + 1, min_periods=1).max()[::-1]


def project(
    outcome_log: pd.Series,
    shock: pd.Series,
    contemporaneous: pd.DataFrame,
    system: pd.DataFrame,
    horizons: int = 20,
    lags: int = 4,
    augment: bool = True,
    flag: pd.Series | None = None,
    se: str = "hc1",
    bands: tuple[float, ...] = (0.68, 0.90),
) -> pd.DataFrame:
    """Cumulative response of `outcome_log` (in log points, 100*log) to a one-sd shock in `shock`.

    `contemporaneous` holds the variables ordered before the shock. `system` holds every variable
    whose lags enter. `flag` (optional 0/1 series) adds a control equal to 1 if any quarter in
    t..t+h is flagged. Returns one row per horizon.
    """
    n_lags = lags + (1 if augment else 0)
    lag_block = lagged(system, n_lags)
    base = pd.concat([shock.rename("shock"), contemporaneous, lag_block], axis=1)

    # shock scale: standard deviation of the part of the shock the controls do not explain
    ctrl_cols = list(contemporaneous.columns) + list(lag_block.columns)
    sc = pd.concat([shock.rename("shock"), base[ctrl_cols]], axis=1).dropna()
    _, resid_x, _ = ols(sc["shock"].values, np.column_stack([np.ones(len(sc)), sc[ctrl_cols].values]))
    sigma = float(resid_x.std(ddof=len(ctrl_cols) + 1))

    rows = []
    for h in range(horizons + 1):
        dep = (outcome_log.shift(-h) - outcome_log.shift(1)).rename("dep")
        parts = [dep, base]
        if flag is not None:
            parts.append(window_flag(flag, h).rename("flag"))
        data = pd.concat(parts, axis=1).dropna()
        y = data["dep"].values
        regs = data.drop(columns="dep")
        if "flag" in regs and regs["flag"].nunique() < 2:
            regs = regs.drop(columns="flag")
        X = np.column_stack([np.ones(len(regs)), regs.values])
        pos = list(regs.columns).index("shock") + 1
        beta, resid, xtx_inv = ols(y, X)
        cov = hc1_cov(X, resid, xtx_inv) if se == "hc1" else newey_west_cov(X, resid, xtx_inv, h + 1)
        b, s = beta[pos] * sigma, np.sqrt(cov[pos, pos]) * sigma
        if resid.std() < 1e-8:
            # The outcome is a control (spending growth at h=0), so the fit is exact and the response
            # is zero by construction under the ordering. Report 0 with no band.
            b, s = 0.0, np.nan
        row = {"h": h, "response": b, "se": s, "n": len(y), "k": X.shape[1],
               "first": str(data.index.min()), "last": str(data.index.max())}
        dof = max(len(y) - X.shape[1], 1)
        for level in bands:
            crit = stats.t.ppf(0.5 + level / 2, dof)
            pct = int(round(level * 100))
            row[f"lo{pct}"], row[f"hi{pct}"] = b - crit * s, b + crit * s
        row["p"] = float(2 * (1 - stats.t.cdf(abs(b / s), dof))) if s > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("h")
