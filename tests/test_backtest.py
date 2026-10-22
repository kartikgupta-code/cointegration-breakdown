import numpy as np
import pandas as pd

from pairs import backtest as bt
from pairs import breakdown as bd
from pairs import metrics as m
from tests.conftest import make_pair


def _signals_and_prices(**kw):
    ly, lx = make_pair(**kw)
    sig = bd.pair_signals(ly, lx)
    return np.exp(ly), np.exp(lx), sig


def test_trades_on_cointegrated_pair_mostly_converge():
    py, px, sig = _signals_and_prices(seed=5)
    trades = bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None, cost_bps=0, borrow_rate=0))
    outcomes = pd.Series([t["outcome"] for t in trades])
    assert len(trades) > 10
    assert (outcomes == "converged").mean() > 0.6
    assert np.mean([t["net_return"] for t in trades]) > 0


def test_trade_pnl_adds_up():
    """Daily P&L must sum to the gross return minus costs."""
    py, px, sig = _signals_and_prices(seed=6)
    for t in bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None)):
        assert np.isclose(t["pnl"].sum(), t["net_return"])
        assert np.isclose(t["gross_return"] - t["costs"], t["net_return"])
        assert t["entry_date"] > t["signal_date"]  # trades the day after the signal
        assert len(t["pnl"]) == t["days_held"] + 1


def test_costs_reduce_returns():
    py, px, sig = _signals_and_prices(seed=7)
    free = bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None, cost_bps=0, borrow_rate=0))
    costly = bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None, cost_bps=10, borrow_rate=0.02))
    assert len(free) == len(costly)
    assert sum(t["net_return"] for t in costly) < sum(t["net_return"] for t in free)


def test_allow_filter_blocks_entries():
    py, px, sig = _signals_and_prices(seed=8)
    never = pd.Series(False, index=sig.index)
    assert bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None), allow=never) == []


def test_broken_pair_produces_breakdowns():
    py, px, sig = _signals_and_prices(seed=9, break_at=700, n=1500)
    trades = bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None))
    late = [t for t in trades if t["signal_date"] > sig.index[750]]
    early = [t for t in trades if t["signal_date"] < sig.index[700]]
    late_breakdowns = np.mean([t["outcome"] in ("stop", "time") for t in late])
    early_breakdowns = np.mean([t["outcome"] in ("stop", "time") for t in early])
    assert late_breakdowns > early_breakdowns


def test_portfolio_respects_slots():
    dates = pd.bdate_range("2020-01-01", periods=30)
    trades = pd.DataFrame({
        "signal_date": [dates[0]] * 3, "entry_date": [dates[1]] * 3,
        "exit_date": [dates[10]] * 3, "z_entry": [2.5, 3.0, 2.1],
        "pnl": [np.full(10, 0.01)] * 3,
    })
    port = bt.build_portfolio(trades, dates, slots=2)
    assert trades["accepted"].sum() == 2
    assert not trades.loc[2, "accepted"]  # smallest |z| loses the tie
    assert port["n_open"].max() == 2
    assert np.isclose(port["ret"].sum(), 2 * 10 * 0.01 / 2)


def test_metrics_on_known_series():
    r = pd.Series([0.1, -0.5, 0.2])
    assert np.isclose(m.max_drawdown(r), -0.5)
    flat = pd.Series([0.001] * 252)
    assert np.isclose(m.annual_return(flat), 1.001 ** 252 - 1)


def test_signal_auc():
    labels = pd.Series([False, False, True, True])
    assert bd.signal_auc(pd.Series([1, 2, 3, 4]), labels) == 1.0
    assert bd.signal_auc(pd.Series([4, 3, 2, 1]), labels) == 0.0
    assert bd.signal_auc(pd.Series([1, 1, 1, 1]), labels) == 0.5


def test_relationship_spells():
    idx = pd.bdate_range("2020-01-01", periods=12)
    p = pd.Series([0.5, 0.01, 0.02, 0.3, 0.01, 0.5, 0.5, 0.5, 0.5, 0.5, 0.01, 0.01], idx)
    spells = bd.relationship_spells(p, threshold=0.05, max_gap=2)
    assert len(spells) == 2
    assert spells.loc[0, "length"] == 4 and not spells.loc[0, "ongoing"]
    assert spells.loc[1, "ongoing"]


def test_breakdown_model_learns_a_real_signal():
    """On fake trades where a long half-life really does cause breakdowns, the model
    should give it a positive weight and rank risky trades above safe ones."""
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame({c: rng.normal(size=n) for c in bd.BreakdownModel.FEATURES})
    X["half_life"] = np.exp(rng.normal(2.5, 0.8, n))
    X["half_life_short"] = np.exp(rng.normal(2.5, 0.8, n))
    risk = 1 / (1 + np.exp(-(np.log(X["half_life"]) - 2.5) * 2))
    y = pd.Series(rng.random(n) < risk)
    model = bd.BreakdownModel().fit(X, y)
    coefs = model.coefficients()
    assert coefs.loc["half_life", "weight"] > 1
    assert coefs.loc["half_life", "p_value"] < 0.001
    assert bd.signal_auc(model.predict(X), y) > 0.7


def test_coin_flip_and_bootstrap_shapes():
    from pairs import robustness as rb
    py, px, sig = _signals_and_prices(seed=11)
    tr = pd.DataFrame(bt.simulate_pair(py, px, sig, bt.StrategyConfig(max_pval=None)))
    for t in tr.itertuples():
        assert np.allclose(t.cost_pnl, np.minimum(t.cost_pnl, 0))  # costs never add money
    bt.build_portfolio(tr, sig.index, slots=5)
    res = rb.coin_flip_test(tr, sig.index, slots=5, start=str(sig.index[300].date()), n_sims=200)
    assert len(res["sims"]) == 200 and 0 <= res["p_value"] <= 1
    # on a truly mean-reverting pair, betting on reversion should beat random direction
    assert res["actual"] > np.median(res["sims"])
    paths = rb.block_bootstrap(pd.Series(np.full(100, 0.001)), n_paths=10, block=10)
    assert paths.shape == (10, 100) and np.allclose(paths[:, -1], 1.001 ** 100)
