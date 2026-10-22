import numpy as np
import pandas as pd
import pytest

from pairs import backtest as bt
from pairs import breakdown as bd
from tests.conftest import make_pair


def test_signals_are_point_in_time():
    """Features on day t must not change when data after t is removed."""
    ly, lx = make_pair(n=1200, seed=3)
    mkt = lx.diff()
    full = bd.pair_signals(ly, lx, mkt)
    cut = 900
    trunc = bd.pair_signals(ly.iloc[:cut], lx.iloc[:cut], mkt.iloc[:cut])
    # The last row is excluded: rolling_cointegration always tests the final day of its input,
    # so the truncated run has one extra (more recent, not future) test on that day.
    pd.testing.assert_frame_equal(full.iloc[:cut - 1], trunc.iloc[:-1], check_exact=False, rtol=1e-9, atol=1e-12)


def test_backtest_does_not_use_future_prices():
    """Trades that close before day t are identical whatever happens to prices after t."""
    ly, lx = make_pair(n=1500, seed=4)
    cut = 1100
    shocked_y = ly.copy()
    shocked_y.iloc[cut:] += np.linspace(0, 0.5, len(ly) - cut)  # the pair breaks down after `cut`
    cfg = bt.StrategyConfig(max_pval=None)

    def closed_before_cut(log_y):
        sig = bd.pair_signals(log_y, lx)
        trades = bt.simulate_pair(np.exp(log_y), np.exp(lx), sig, cfg)
        return [t for t in trades if t["exit_date"] < ly.index[cut]]

    base, shocked = closed_before_cut(ly), closed_before_cut(shocked_y)
    assert len(base) > 5
    assert len(base) == len(shocked)
    for a, b in zip(base, shocked, strict=True):
        assert a["entry_date"] == b["entry_date"] and a["outcome"] == b["outcome"]
        assert np.isclose(a["net_return"], b["net_return"])


def test_signal_auc_extremes_and_ties():
    y = pd.Series([0, 0, 1, 1], dtype=bool)
    assert bd.signal_auc(pd.Series([1, 2, 3, 4]), y) == 1.0
    assert bd.signal_auc(pd.Series([4, 3, 2, 1]), y) == 0.0
    assert bd.signal_auc(pd.Series([1, 1, 1, 1]), y) == 0.5  # ties count one half
    assert np.isnan(bd.signal_auc(pd.Series([1, 2]), pd.Series([True, True])))


def test_relationship_spells_tolerates_short_gaps():
    dates = pd.date_range("2020-01-01", periods=20, freq="W")
    p = pd.Series([0.01] * 5 + [0.5] * 2 + [0.01] * 3 + [0.5] * 6 + [0.01] * 4, dates)
    spells = bd.relationship_spells(p, max_gap=4)
    assert len(spells) == 2                      # the 2-week gap does not split the first spell
    assert spells.loc[0, "length"] == 10
    assert not spells.loc[0, "ongoing"] and spells.loc[1, "ongoing"]


def _synthetic_events(n=4000, seed=0):
    """Events whose breakdown probability rises with half-life, plus noise features."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(bd.BreakdownModel.FEATURES))), columns=bd.BreakdownModel.FEATURES)
    X["half_life"] = np.exp(rng.normal(3, 1, n))
    X["half_life_short"] = np.exp(rng.normal(3, 1, n))
    logit = -0.2 + 1.0 * (np.log(X["half_life"]) - 3)
    y = pd.Series(rng.random(n) < 1 / (1 + np.exp(-logit)))
    dates = pd.Series(pd.bdate_range("2008-01-01", periods=n))
    return X, y, dates


def test_breakdown_model_recovers_signal():
    X, y, _ = _synthetic_events()
    model = bd.BreakdownModel().fit(X, y)
    coefs = model.coefficients()
    assert coefs["weight"].abs().idxmax() == "half_life"
    assert coefs.loc["half_life", "weight"] > 0.5
    assert bd.signal_auc(model.predict(X), y) > 0.65
    X_missing = X.head(3).copy()
    X_missing.loc[0, "pval"] = np.nan
    pred = model.predict(X_missing)
    assert np.isnan(pred.iloc[0]) and pred.iloc[1:].between(0, 1).all()


def test_walk_forward_trains_only_on_resolved_events():
    X, y, signal_dates = _synthetic_events()
    exit_dates = signal_dates + pd.Timedelta(days=90)
    years = [2015, 2018]
    models = bd.walk_forward_models(X, y, signal_dates, exit_dates, years)
    for year in years:
        model, cutoff = models[year]
        resolved = (exit_dates < pd.Timestamp(year, 1, 1)).sum()
        assert model.result_.nobs == resolved
        assert 0 < cutoff < 1


def test_walk_forward_filter_uses_each_years_model():
    X, y, signal_dates = _synthetic_events()
    models = bd.walk_forward_models(X, y, signal_dates, signal_dates, [2015])
    ly, lx = make_pair(n=2000, seed=2)
    sig = bd.pair_signals(ly, lx, lx.diff())
    allow = bd.walk_forward_filter(models)(sig)
    assert not allow[sig.index.year != 2015].any()   # no model, no trading
    assert allow[sig.index.year == 2015].any()


@pytest.mark.parametrize("seed", [0, 1])
def test_walk_forward_model_matches_direct_fit(seed):
    X, y, dates = _synthetic_events(seed=seed)
    models = bd.walk_forward_models(X, y, dates, dates, [2016])
    train = (dates < "2016-01-01").to_numpy()
    direct = bd.BreakdownModel().fit(X[train], y[train])
    np.testing.assert_allclose(models[2016][0].result_.params, direct.result_.params)
