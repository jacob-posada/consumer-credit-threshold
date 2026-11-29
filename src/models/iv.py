"""Two-stage least squares local projections (numpy only).

At each horizon h:
    first stage:   x[t] = pi' z[t] + g' w[t] + v[t]
    second stage:  y[t+h] - y[t-1] = b_h * xhat[t] + c' w[t] + e[t+h]
x is credit growth, z the excluded instrument(s) (lending standards, lagged as the spec says),
w the same controls as the recursive projections plus the spec's extra controls. Standard errors
are heteroskedasticity-robust (HC1) with the extra augmentation lag, as in lp.py.

Weak-instrument diagnostics: the robust first-stage F on the excluded instruments, and an
Anderson-Rubin test of b_h = 0 (regress the outcome on z and w and test z), which stays valid
however weak the instrument is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.models.lp import hc1_cov, lagged, ols, window_flag


def robust_wald(beta: np.ndarray, cov: np.ndarray, idx: list[int]) -> float:
    """Robust Wald statistic divided by the number of restrictions (an F-type statistic)."""
    b, V = beta[idx], cov[np.ix_(idx, idx)]
    return float(b @ np.linalg.pinv(V) @ b) / len(idx)


def first_stage(x: pd.Series, z: pd.DataFrame, w: pd.DataFrame) -> dict:
    data = pd.concat([x.rename("x"), z, w], axis=1).dropna()
    X = np.column_stack([np.ones(len(data)), data[list(z.columns) + list(w.columns)].values])
    beta, resid, xtx_inv = ols(data["x"].values, X)
    cov = hc1_cov(X, resid, xtx_inv)
    idx = list(range(1, 1 + z.shape[1]))
    return {"F": robust_wald(beta, cov, idx), "coef": beta[idx].tolist(), "n": len(data)}


def project_iv(
    outcome_log: pd.Series,
    endog: pd.Series,
    instruments: pd.DataFrame,
    contemporaneous: pd.DataFrame,
    system: pd.DataFrame,
    extra_controls: pd.DataFrame | None = None,
    horizons: int = 20,
    lags: int = 4,
    augment: bool = True,
    flag: pd.Series | None = None,
    scale: float = 1.0,
    bands: tuple[float, ...] = (0.68, 0.90, 0.95),
) -> pd.DataFrame:
    """2SLS cumulative response of `outcome_log` to `endog`, multiplied by `scale` (e.g. a one-sd shock)."""
    n_lags = lags + (1 if augment else 0)
    w_base = pd.concat([contemporaneous, lagged(system, n_lags)] + ([extra_controls] if extra_controls is not None else []), axis=1)
    zc = list(instruments.columns)
    rows = []
    for h in range(horizons + 1):
        dep = (outcome_log.shift(-h) - outcome_log.shift(1)).rename("dep")
        parts = [dep, endog.rename("x"), instruments, w_base]
        if flag is not None:
            parts.append(window_flag(flag, h).rename("flag"))
        data = pd.concat(parts, axis=1).dropna()
        wc = [c for c in data.columns if c not in ("dep", "x", *zc)]
        if "flag" in wc and data["flag"].nunique() < 2:
            wc.remove("flag")
        W = np.column_stack([np.ones(len(data)), data[wc].values])
        Z = np.column_stack([data[zc].values, W])
        y, x = data["dep"].values, data["x"].values

        # first stage and fitted values
        pi, v, ztz_inv = ols(x, Z)
        fs_cov = hc1_cov(Z, v, ztz_inv)
        F = robust_wald(pi, fs_cov, list(range(len(zc))))
        X_hat = np.column_stack([Z @ pi, W])
        X = np.column_stack([x, W])

        # second stage: coefficients from fitted x, residuals from actual x
        b, _, xhx_inv = ols(y, X_hat)
        resid = y - X @ b
        n, k = X_hat.shape
        meat = (X_hat * resid[:, None]).T @ (X_hat * resid[:, None])
        cov = (n / (n - k)) * xhx_inv @ meat @ xhx_inv
        est, se = b[0] * scale, np.sqrt(cov[0, 0]) * scale

        # Anderson-Rubin: outcome on instruments and controls, test the instruments
        a, ra, ztz_inv2 = ols(y, Z)
        ar_cov = hc1_cov(Z, ra, ztz_inv2)
        ar_F = robust_wald(a, ar_cov, list(range(len(zc))))
        ar_p = float(1 - stats.f.cdf(ar_F, len(zc), n - Z.shape[1]))

        dof = max(n - k, 1)
        row = {"h": h, "response": est, "se": se, "first_stage_F": F, "first_stage_coef": float(pi[0]),
               "ar_p": ar_p, "n": n, "k": k}
        for level in bands:
            crit, pct = stats.t.ppf(0.5 + level / 2, dof), int(round(level * 100))
            row[f"lo{pct}"], row[f"hi{pct}"] = est - crit * se, est + crit * se
        row["p"] = float(2 * (1 - stats.t.cdf(abs(est / se), dof))) if se > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("h")
