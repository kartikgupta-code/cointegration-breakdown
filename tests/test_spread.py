import numpy as np
import pandas as pd

from pairs import spread as sp


def test_hedge_ratio_recovers_true_beta(coint_pair):
    y, x = coint_pair
    alpha, beta = sp.hedge_ratio(y, x)
    assert abs(beta - 0.8) < 0.05


def test_half_life_recovers_true_value(coint_pair):
    y, x = coint_pair
    s = sp.compute_spread(y, x, *sp.hedge_ratio(y, x))
    assert 7 < sp.half_life(s) < 14  # true value is 10


def test_half_life_is_infinite_for_trending_series():
    s = pd.Series(np.arange(100.0) ** 1.5)
    assert sp.half_life(s) == np.inf


def test_rolling_hedge_matches_plain_ols(coint_pair):
    y, x = coint_pair
    window = 252
    rolled = sp.rolling_hedge(y, x, window)
    alpha, beta = sp.hedge_ratio(y.iloc[-window:], x.iloc[-window:])
    assert np.isclose(rolled["beta"].iloc[-1], beta)
    assert np.isclose(rolled["alpha"].iloc[-1], alpha)
    resid = sp.compute_spread(y.iloc[-window:], x.iloc[-window:], alpha, beta)
    assert np.isclose(rolled["resid_std"].iloc[-1], resid.std(ddof=2), rtol=1e-6)


def test_rolling_zscore_uses_only_past_data(coint_pair):
    """Changing a future price must not change today's z-score (no look-ahead)."""
    y, x = coint_pair
    z1 = sp.rolling_zscore(y, x, 252)["z"]
    y2 = y.copy()
    y2.iloc[1000:] += 1.0
    z2 = sp.rolling_zscore(y2, x, 252)["z"]
    pd.testing.assert_series_equal(z1.iloc[:1000], z2.iloc[:1000])


def test_kalman_beta_converges(coint_pair):
    y, x = coint_pair
    k = sp.kalman_hedge(y, x, delta=1e-5)
    assert abs(k["beta"].iloc[-200:].mean() - 0.8) < 0.15
