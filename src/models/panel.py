"""Two-way fixed-effects panel regressions for H2b (numpy and pandas only).

All regressors and the outcome are demeaned by state and by year (alternating projections, exact
for unbalanced panels at convergence), so state levels and everything common to all states in a
year, including the national cycle and the 2008 crisis, drop out. Standard errors are clustered by
state.

- interaction(): y = b1 g + b2 g*(burden - mean) + c*burden + controls + state + year effects.
  b2 is the gradual change in credit's effect per unit of burden.
- threshold(): the coefficient on g switches at a burden level gamma (Hansen 1999, panel version),
  grid over burden quantiles, p-value from a wild cluster bootstrap (Rademacher weights by state),
  90% likelihood-ratio interval for gamma.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.models.threshold import lr_critical


def demean(df: pd.DataFrame, tol: float = 1e-10, max_iter: int = 500) -> pd.DataFrame:
    """Remove state and year means (index levels 'state' and 'year')."""
    out = df.astype(float).copy()
    for _ in range(max_iter):
        prev = out
        out = out - out.groupby(level="state").transform("mean")
        out = out - out.groupby(level="year").transform("mean")
        if np.nanmax(np.abs((out - prev).values)) < tol:
            break
    return out


def cluster_cov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray, dof_k: int) -> np.ndarray:
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    uniq = np.unique(groups)
    for g in uniq:
        m = groups == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    n, G = len(resid), len(uniq)
    adj = (G / (G - 1)) * ((n - 1) / (n - dof_k))
    return adj * xtx_inv @ meat @ xtx_inv


def prepare(panel: pd.DataFrame, y: str, g: str, q: str, controls: list[str]) -> pd.DataFrame:
    cols = [y, g, q] + controls
    return panel[cols].dropna()


def interaction(panel: pd.DataFrame, y: str, g: str, q: str, controls: list[str]) -> dict:
    d = prepare(panel, y, g, q, controls).copy()
    qc = d[q] - d[q].mean()
    d["g_x_q"] = d[g] * qc
    regs = [g, "g_x_q", q] + controls
    dm = demean(d[[y] + regs])
    X, yy = dm[regs].values, dm[y].values
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    r = yy - X @ b
    n_fe = d.index.get_level_values("state").nunique() + d.index.get_level_values("year").nunique() - 1
    cov = cluster_cov(X, r, d.index.get_level_values("state").values, X.shape[1] + n_fe)
    se = np.sqrt(np.diag(cov))
    G = d.index.get_level_values("state").nunique()
    p = 2 * (1 - stats.t.cdf(np.abs(b / se), G - 1))
    out = {"n": len(d), "states": G, "years": f"{d.index.get_level_values('year').min()}-{d.index.get_level_values('year').max()}",
           "burden_mean": float(d[q].mean())}
    for name, bi, si, pi in zip(regs, b, se, p):
        out[f"coef_{name}"], out[f"se_{name}"], out[f"p_{name}"] = float(bi), float(si), float(pi)
    return out


def _fit_split(Y: np.ndarray, W: np.ndarray, glow_dm: np.ndarray, g_dm: np.ndarray) -> tuple[float, np.ndarray]:
    X = np.column_stack([glow_dm, g_dm - glow_dm, W])
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    r = Y - X @ b
    return float(r @ r), b


def threshold(panel: pd.DataFrame, y: str, g: str, q: str, controls: list[str], trim: float = 0.15,
              grid_points: int = 100, reps: int = 1000, seed: int = 0, level: float = 0.90) -> dict:
    d = prepare(panel, y, g, q, controls)
    qv = d[q].values
    lo, hi = np.quantile(qv, [trim, 1 - trim])
    gammas = np.unique(np.quantile(qv[(qv >= lo) & (qv <= hi)], np.linspace(0, 1, grid_points)))
    base = demean(d[[y, g, q] + controls])
    Y, g_dm = base[y].values, base[g].values
    W = base[[q] + controls].values
    lows = pd.DataFrame({i: d[g].where(d[q] <= gm, 0.0) for i, gm in enumerate(gammas)}, index=d.index)
    lows_dm = demean(lows).values

    def sup_stat(Yv):
        X0 = np.column_stack([g_dm, W])
        b0 = np.linalg.lstsq(X0, Yv, rcond=None)[0]
        r0 = Yv - X0 @ b0
        ssr0 = float(r0 @ r0)
        path = np.array([_fit_split(Yv, W, lows_dm[:, i], g_dm)[0] for i in range(len(gammas))])
        return ssr0, path

    ssr0, path = sup_stat(Y)
    i = int(np.argmin(path))
    ssr1, n = path[i], len(Y)
    F = n * (ssr0 - ssr1) / ssr1
    _, b = _fit_split(Y, W, lows_dm[:, i], g_dm)
    X1 = np.column_stack([lows_dm[:, i], g_dm - lows_dm[:, i], W])
    e = Y - X1 @ b
    states = d.index.get_level_values("state").values
    uniq = np.unique(states)
    pos = np.searchsorted(uniq, states)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(reps):
        v = rng.choice([-1.0, 1.0], size=len(uniq))[pos]
        ys = demean(pd.DataFrame({"y": e * v}, index=d.index))["y"].values
        s0, pth = sup_stat(ys)
        exceed += n * (s0 - pth.min()) / pth.min() >= F
    lr = n * (path - ssr1) / ssr1
    inside = gammas[lr <= lr_critical(level)]
    n_fe = len(uniq) + d.index.get_level_values("year").nunique() - 1
    cov = cluster_cov(X1, e, states, X1.shape[1] + n_fe)
    c = np.zeros(X1.shape[1]); c[1], c[0] = 1.0, -1.0
    diff, se = float(c @ b), float(np.sqrt(c @ cov @ c))
    low = d[q].values <= gammas[i]
    return {"n": n, "threshold": float(gammas[i]), "sup_F": float(F), "p_value": exceed / reps,
            "interval": (float(inside.min()), float(inside.max())), "n_low": int(low.sum()), "n_high": int((~low).sum()),
            "coef_low": float(b[0]), "coef_high": float(b[1]), "difference": diff, "se_difference": se,
            "p_difference": float(2 * (1 - stats.t.cdf(abs(diff / se), len(uniq) - 1)))}
