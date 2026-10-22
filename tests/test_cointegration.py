import numpy as np
from statsmodels.tsa.stattools import coint

from pairs import cointegration as co
from tests.conftest import make_pair


def test_engle_granger_detects_cointegrated_pair(coint_pair):
    y, x = coint_pair
    assert co.engle_granger(y, x)["pvalue"] < 0.01


def test_engle_granger_rejects_random_walks(random_walk_pair):
    y, x = random_walk_pair
    assert co.engle_granger(y, x)["pvalue"] > 0.10


def test_adf_on_spread_vs_random_walk(coint_pair, random_walk_pair):
    y, x = coint_pair
    assert co.adf_test(y - 0.8 * x)["pvalue"] < 0.01
    assert co.adf_test(random_walk_pair[0])["pvalue"] > 0.10


def test_fast_rolling_test_matches_statsmodels(coint_pair, random_walk_pair):
    """Our batched version must give exactly what statsmodels gives, window by window."""
    for y, x in [coint_pair, random_walk_pair]:
        for lags in (1, 2):
            r = co.rolling_cointegration(y, x, window=252, step=300, lags=lags)
            for end in r.index:
                i = y.index.get_loc(end)
                stat, pval, _ = coint(y.iloc[i - 251:i + 1], x.iloc[i - 251:i + 1],
                                      trend="c", maxlag=lags, autolag=None)
                assert np.isclose(r.loc[end, "tstat"], stat, rtol=1e-8)
                assert np.isclose(r.loc[end, "pvalue"], pval, rtol=1e-6)


def test_rolling_pvalue_rises_after_breakdown():
    """Before the break almost every window passes; after it, far fewer do.

    A single simulated path is noisy (a broken pair can still pass a one-year test
    by luck), so we average over several random seeds.
    """
    pass_before, pass_after = [], []
    for seed in range(8):
        y, x = make_pair(n=1500, break_at=800, seed=seed, half_life=3.0)
        r = co.rolling_cointegration(y, x, window=252, step=5)
        pass_before.append((r.loc[: y.index[790], "pvalue"] < 0.05).mean())
        pass_after.append((r.loc[y.index[1100]:, "pvalue"] < 0.05).mean())
    assert np.mean(pass_before) > 0.9
    assert np.mean(pass_after) < 0.5
