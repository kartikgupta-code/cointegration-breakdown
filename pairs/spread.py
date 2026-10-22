"""Hedge ratio, spread, z-score and half-life.

For log prices y and x the spread is s_t = y_t - (alpha + beta * x_t), with (alpha, beta)
estimated by OLS. The z-score standardizes the spread by its in-window residual
volatility. The half-life of mean reversion comes from an AR(1) fit
ds_t = a + b * s_{t-1}, giving t_half = -ln 2 / ln(1 + b).

Rolling estimators use only data up to and including day t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """OLS fit y = alpha + beta * x. Returns (alpha, beta)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    return float(alpha), float(beta)


def compute_spread(y: pd.Series, x: pd.Series, alpha: float, beta: float) -> pd.Series:
    """The spread y - (alpha + beta * x): what's left after hedging y with x."""
    return y - (alpha + beta * x)


def zscore(spread: pd.Series, mean: float | None = None, std: float | None = None) -> pd.Series:
    """(spread - mean) / std. If mean/std aren't given, use the series' own."""
    mean = spread.mean() if mean is None else mean
    std = spread.std() if std is None else std
    return (spread - mean) / std


def half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion in days from the AR(1) fit ds_t = a + b * s_{t-1}.

    Returns -ln 2 / ln(1 + b) for b in (-1, 0), infinity for b >= 0 (no mean reversion)
    and 0 for b <= -1.
    """
    s = np.asarray(spread, float)
    lag, change = s[:-1], np.diff(s)
    b = np.cov(lag, change, ddof=1)[0, 1] / np.var(lag, ddof=1)
    if b >= 0:
        return np.inf
    if b <= -1:  # reverts completely in under a day
        return 0.0
    return float(np.log(2) / -np.log1p(b))


def rolling_hedge(y: pd.Series, x: pd.Series, window: int) -> pd.DataFrame:
    """Hedge ratio re-estimated every day on the last `window` days.

    Returns columns alpha, beta and resid_std (standard deviation of the spread inside
    the window). The values on day t use data up to and including day t, nothing later.
    Uses the formulas beta = cov(x, y) / var(x) and
    var(resid) = var(y) - cov(x, y)^2 / var(x), which pandas can compute fast.
    """
    var_x = x.rolling(window).var()
    var_y = y.rolling(window).var()
    cov_xy = x.rolling(window).cov(y)
    beta = cov_xy / var_x
    alpha = y.rolling(window).mean() - beta * x.rolling(window).mean()
    resid_var = (var_y - cov_xy**2 / var_x).clip(lower=0) * (window - 1) / (window - 2)
    return pd.DataFrame({"alpha": alpha, "beta": beta, "resid_std": np.sqrt(resid_var)})


def rolling_zscore(y: pd.Series, x: pd.Series, window: int) -> pd.DataFrame:
    """Daily z-score of the spread, measured against the trailing `window` days.

    Adds spread and z columns to the output of `rolling_hedge`. Because the OLS
    residuals inside the window average to zero, z = spread / resid_std.
    """
    params = rolling_hedge(y, x, window)
    params["spread"] = y - (params["alpha"] + params["beta"] * x)
    params["z"] = params["spread"] / params["resid_std"]
    return params


def kalman_hedge(y: pd.Series, x: pd.Series, delta: float = 1e-5,
                 obs_var: float | None = None) -> pd.DataFrame:
    """Time-varying hedge ratio from a Kalman filter with random-walk (alpha, beta).

    ``delta`` sets the state-noise covariance delta / (1 - delta) * I (larger values
    adapt faster); ``obs_var`` is the observation noise, estimated from y if omitted.
    Returns alpha, beta, the one-step-ahead forecast error and its variance.
    """
    yv, xv = np.asarray(y, float), np.asarray(x, float)
    n = len(yv)
    if obs_var is None:
        obs_var = float(np.var(np.diff(yv)))
    drift_cov = delta / (1 - delta) * np.eye(2)  # how much alpha, beta may move per day

    state = np.zeros(2)          # [alpha, beta]
    state_cov = np.eye(2)        # uncertainty about [alpha, beta]; starts large
    out = np.full((n, 4), np.nan)
    for t in range(n):
        h = np.array([1.0, xv[t]])               # today's "design": y = alpha + beta*x
        state_cov = state_cov + drift_cov         # predict: parameters may have drifted
        forecast = h @ state
        error = yv[t] - forecast
        error_var = h @ state_cov @ h + obs_var
        gain = state_cov @ h / error_var          # how much to trust today's surprise
        state = state + gain * error              # update toward today's price
        state_cov = state_cov - np.outer(gain, h) @ state_cov
        out[t] = [state[0], state[1], error, error_var]
    return pd.DataFrame(out, index=y.index, columns=["alpha", "beta", "error", "error_var"])
