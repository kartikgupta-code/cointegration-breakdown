"""ADF and Engle-Granger cointegration tests, with a batched rolling implementation.

``rolling_cointegration`` evaluates the two-step Engle-Granger test (OLS residuals, then
an ADF regression without constant and with a fixed lag order) on many windows at once
using vectorized normal equations. P-values use MacKinnon (1994) response surfaces.
Results match ``statsmodels.tsa.stattools.coint(..., autolag=None)`` to numerical
precision (see ``tests/test_cointegration.py``), about 20x faster than looping over
``coint`` (``scripts/benchmark_cointegration.py``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm
from statsmodels.tsa.adfvalues import _tau_largeps, _tau_maxs, _tau_mins, _tau_smallps, _tau_stars
from statsmodels.tsa.stattools import adfuller, coint


def adf_test(series: pd.Series, maxlag: int | None = None) -> dict:
    """ADF test on one series (with a constant). Returns the statistic and p-value."""
    stat, pvalue, usedlag, nobs, crit, _ = adfuller(np.asarray(series, float),
                                                     maxlag=maxlag, autolag="AIC",
                                                     result_object=False)
    return {"adf_stat": stat, "pvalue": pvalue, "lags": usedlag, "nobs": nobs,
            "crit_5pct": crit["5%"]}


def engle_granger(y: pd.Series, x: pd.Series, maxlag: int | None = None) -> dict:
    """Engle-Granger cointegration test of y on x (statsmodels, lags chosen by AIC)."""
    stat, pvalue, crit = coint(np.asarray(y, float), np.asarray(x, float),
                               trend="c", maxlag=maxlag, autolag="aic")
    return {"eg_stat": stat, "pvalue": pvalue, "crit_5pct": crit[1]}


def eg_pvalue_from_stat(tstat: np.ndarray) -> np.ndarray:
    """MacKinnon (1994) p-values for Engle-Granger t-statistics (two variables, constant).

    Vectorized form of ``statsmodels.tsa.adfvalues.mackinnonp(t, regression="c", N=2)``,
    using the same response-surface coefficients.
    """
    t = np.asarray(tstat, float)
    k = 1  # N = 2 series
    with np.errstate(invalid="ignore"):  # NaN / inf statistics are masked below
        small = np.polyval(np.asarray(_tau_smallps["c"][k])[::-1], t)
        large = np.polyval(np.asarray(_tau_largeps["c"][k])[::-1], t)
    p = norm.cdf(np.where(t <= _tau_stars["c"][k], small, large))
    p = np.where(t > _tau_maxs["c"][k], 1.0, np.where(t < _tau_mins["c"][k], 0.0, p))
    return np.where(np.isfinite(t), p, np.nan)


def _batched_eg(Y: np.ndarray, X: np.ndarray, lags: int) -> dict[str, np.ndarray]:
    """Engle-Granger test on many windows at once.

    Y and X have one row per window. This repeats exactly what statsmodels' `coint`
    does with a fixed number of lags (autolag=None), but with matrix algebra on all
    windows together instead of a Python loop. tests/test_cointegration.py checks the
    results match statsmodels.
    """
    L = Y.shape[1]
    # Step 1: OLS hedge ratio in every window.
    xm, ym = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    xc, yc = X - xm, Y - ym
    beta = (xc * yc).sum(1) / (xc * xc).sum(1)
    alpha = ym[:, 0] - beta * xm[:, 0]
    resid = yc - beta[:, None] * xc

    # Step 2: ADF regression on the residuals, no constant:
    #   d_resid_t = gamma * resid_{t-1} + sum_i phi_i * d_resid_{t-i} + noise
    d = np.diff(resid, axis=1)
    nobs = L - 1 - lags
    target = d[:, lags:]
    regs = [resid[:, lags:L - 1]] + [d[:, lags - i:L - 1 - i] for i in range(1, lags + 1)]
    Z = np.stack(regs, axis=2)                       # windows x nobs x (lags+1)
    G = np.einsum("wnp,wnq->wpq", Z, Z)
    coef = np.linalg.solve(G, np.einsum("wnp,wn->wp", Z, target)[..., None])[..., 0]
    err = target - np.einsum("wnp,wp->wn", Z, coef)
    sigma2 = (err**2).sum(1) / (nobs - Z.shape[2])
    gamma_var = sigma2 * np.linalg.inv(G)[:, 0, 0]
    tstat = coef[:, 0] / np.sqrt(gamma_var)

    # Half-life from an AR(1) fit with a constant: d_resid_t = a + b * resid_{t-1}.
    lag_level = resid[:, :-1]
    lc = lag_level - lag_level.mean(1, keepdims=True)
    dc = d - d.mean(1, keepdims=True)
    b = (lc * dc).sum(1) / (lc * lc).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.where(b < 0, np.log(2) / -np.log1p(np.maximum(b, -0.999999)), np.inf)

    return {"alpha": alpha, "beta": beta, "tstat": tstat,
            "pvalue": eg_pvalue_from_stat(tstat), "half_life": hl,
            "resid_std": resid.std(1, ddof=2)}


def rolling_cointegration(y: pd.Series, x: pd.Series, window: int = 252, step: int = 5,
                          lags: int = 1) -> pd.DataFrame:
    """Engle-Granger test and half-life on a moving window.

    Every `step` trading days we take the last `window` days (252 is about a year)
    and record: hedge ratio (alpha, beta), test statistic, p-value, half-life and the
    spread's standard deviation. Each row is dated at the *end* of its window, so it only
    uses information available on that date.
    """
    yv, xv = np.asarray(y, float), np.asarray(x, float)
    n = len(yv)
    if n < window:
        return pd.DataFrame(columns=["alpha", "beta", "tstat", "pvalue", "half_life", "resid_std"])
    ends = np.arange(window - 1, n, step)
    if ends[-1] != n - 1:
        ends = np.append(ends, n - 1)  # always include the most recent day
    Y = sliding_window_view(yv, window)[ends - window + 1]
    X = sliding_window_view(xv, window)[ends - window + 1]
    out = _batched_eg(Y, X, lags)
    return pd.DataFrame(out, index=y.index[ends])
