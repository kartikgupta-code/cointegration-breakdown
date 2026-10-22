import numpy as np
import pandas as pd
import pytest

from pairs import metrics as m


def test_sharpe_scales_with_sqrt_252():
    r = pd.Series([0.01, -0.005, 0.002, 0.004, -0.001])
    assert m.sharpe_ratio(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert np.isnan(m.sharpe_ratio(pd.Series([0.0, 0.0, 0.0])))


def test_drawdown_and_equity_curve():
    r = pd.Series([0.10, -0.50, 0.20])
    eq = m.equity_curve(r)
    np.testing.assert_allclose(eq, [1.10, 0.55, 0.66])
    assert m.max_drawdown(r) == pytest.approx(-0.5)
    assert (m.drawdown(r) <= 0).all()


def test_annual_return_compounds():
    r = pd.Series([0.0001] * 252)
    assert m.annual_return(r) == pytest.approx(1.0001 ** 252 - 1)


def test_trade_stats():
    trades = pd.DataFrame({"net_return": [0.02, -0.01, 0.03, -0.02], "breakdown": [False, True, False, True],
                           "days_held": [5, 10, 15, 20], "costs": [0.001] * 4})
    s = m.trade_stats(trades)
    assert s["win_rate"] == 0.5 and s["breakdown_rate"] == 0.5
    assert s["profit_factor"] == pytest.approx(0.05 / 0.03)
    assert s["avg_days_held"] == 12.5
