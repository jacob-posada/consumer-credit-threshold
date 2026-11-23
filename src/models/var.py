"""Least-squares VAR with Cholesky impulse responses, bootstrap bands and variance decomposition.

numpy only. The model is  Y[t] = c + A1 Y[t-1] + ... + Ap Y[t-p] + g * exog[t] + u[t],  fitted
equation by equation. Shocks are identified recursively: the columns of Y are in the order of the
spec, so a variable is affected within the quarter only by variables listed before it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def design(data: pd.DataFrame, lags: int, exog: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Stack Y[t] on [1, Y[t-1..t-p], exog[t]]. Rows with any missing value are dropped."""
    parts = [data] + [data.shift(k).add_suffix(f"_L{k}") for k in range(1, lags + 1)]
    if exog is not None:
        parts.append(exog)
    full = pd.concat(parts, axis=1).dropna()
    y = full[data.columns].values
    x = full.drop(columns=list(data.columns)).values
    return y, np.column_stack([np.ones(len(full)), x]), full.index


def fit(data: pd.DataFrame, lags: int, exog: pd.DataFrame | None = None) -> dict:
    y, X, index = design(data, lags, exog)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]          # (1 + k*p + m) x k
    resid = y - X @ coef
    n, k = y.shape
    sigma = resid.T @ resid / (n - X.shape[1])
    kp = k * lags
    A = [coef[1 + i * k: 1 + (i + 1) * k].T for i in range(lags)]
    return {"coef": coef, "A": A, "resid": resid, "sigma": sigma, "n": n, "k": k, "lags": lags,
            "index": index, "columns": list(data.columns), "n_exog": X.shape[1] - 1 - kp}


def companion(A: list[np.ndarray]) -> np.ndarray:
    k, p = A[0].shape[0], len(A)
    top = np.hstack(A)
    if p == 1:
        return top
    bottom = np.hstack([np.eye(k * (p - 1)), np.zeros((k * (p - 1), k))])
    return np.vstack([top, bottom])


def max_eigenvalue_modulus(A: list[np.ndarray]) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(companion(A)))))


def ma_coefficients(A: list[np.ndarray], horizons: int) -> np.ndarray:
    """Phi[0..H]: response of Y[t+h] to a unit innovation in each variable (Phi[0] = I)."""
    k, p = A[0].shape[0], len(A)
    phi = np.zeros((horizons + 1, k, k))
    phi[0] = np.eye(k)
    for h in range(1, horizons + 1):
        for j in range(1, min(h, p) + 1):
            phi[h] += A[j - 1] @ phi[h - j]
    return phi


def irf(A: list[np.ndarray], sigma: np.ndarray, horizons: int, orthogonal: bool = True) -> np.ndarray:
    """Response of each variable (axis 1) to a one-sd recursive shock in each variable (axis 2)."""
    phi = ma_coefficients(A, horizons)
    if not orthogonal:
        return phi
    P = np.linalg.cholesky(sigma)
    return np.einsum("hij,jk->hik", phi, P)


def fevd(A: list[np.ndarray], sigma: np.ndarray, horizons: int) -> np.ndarray:
    """Share of the h-step forecast variance of variable i due to shock j. Array [h, i, j]; rows sum to 1."""
    theta = irf(A, sigma, horizons)
    sq = np.cumsum(theta ** 2, axis=0)
    return sq / sq.sum(axis=2, keepdims=True)


def bootstrap_irf(model: dict, data: pd.DataFrame, exog: pd.DataFrame | None, horizons: int,
                  response: int, shock: int, cumulative: bool, reps: int = 1000, seed: int = 0) -> np.ndarray:
    """Recursive-design residual bootstrap of one impulse response. Returns reps x (horizons+1).

    Each draw resamples the centred residuals, rebuilds the data from the fitted model starting at
    the first p observations, refits, and recomputes the response. Draws that make the model unstable
    are kept (the point estimate is not forced inside the unit circle).
    """
    rng = np.random.default_rng(seed)
    p, k, n = model["lags"], model["k"], model["n"]
    index = model["index"]
    first = data.index.get_loc(index[0])
    hist0 = data.iloc[first - p: first].values                      # p starting observations
    X_exog = exog.loc[index].values if exog is not None else np.zeros((n, 0))
    coef = model["coef"]
    resid = model["resid"] - model["resid"].mean(axis=0)
    out = np.zeros((reps, horizons + 1))
    for r in range(reps):
        draw = resid[rng.integers(0, n, n)]
        hist = list(hist0)
        sim = np.zeros((n, k))
        for t in range(n):
            lagvec = np.concatenate([hist[-j] for j in range(1, p + 1)])
            x = np.concatenate([[1.0], lagvec, X_exog[t]])
            sim[t] = x @ coef + draw[t]
            hist.append(sim[t])
        sim_df = pd.DataFrame(np.vstack([hist0, sim]), columns=data.columns)
        sim_df.index = pd.RangeIndex(len(sim_df))
        ex = None
        if exog is not None:
            ex = pd.DataFrame(np.vstack([np.zeros((p, exog.shape[1])), X_exog]), columns=exog.columns)
        try:
            m = fit(sim_df, p, ex)
            resp = irf(m["A"], m["sigma"], horizons)[:, response, shock]
        except np.linalg.LinAlgError:
            resp = np.full(horizons + 1, np.nan)
        out[r] = np.cumsum(resp) if cumulative else resp
    return out
