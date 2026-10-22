"""Performance metrics for daily return series and trade tables.

Sharpe ratios are annualized from daily returns with a zero risk-free rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series) -> pd.Series:
    """Growth of $1 invested, compounding daily returns."""
    return (1 + returns.fillna(0)).cumprod()


def annual_return(returns: pd.Series) -> float:
    """Compounded annual growth rate."""
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    growth = (1 + r).prod()
    return float(growth ** (TRADING_DAYS / len(r)) - 1)


def annual_volatility(returns: pd.Series) -> float:
    return float(returns.dropna().std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series) -> float:
    """Mean daily return / daily volatility, scaled to a year (risk-free rate = 0)."""
    r = returns.dropna()
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def drawdown(returns: pd.Series) -> pd.Series:
    """How far below its previous peak the equity curve is on each day (0 or negative)."""
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown(returns).min())


def summarize(returns: pd.Series, name: str | None = None) -> pd.Series:
    """One row of headline numbers for a daily return series."""
    stats = {
        "annual_return": annual_return(returns),
        "annual_vol": annual_volatility(returns),
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(returns),
        "total_return": float(equity_curve(returns).iloc[-1] - 1),
    }
    return pd.Series(stats, name=name)


def trade_stats(trades: pd.DataFrame, name: str | None = None) -> pd.Series:
    """Headline numbers for a table of trades (from backtest.run_universe)."""
    if trades.empty:
        return pd.Series(dtype=float, name=name)
    r = trades["net_return"]
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    stats = {
        "trades": len(trades),
        "win_rate": float((r > 0).mean()),
        "breakdown_rate": float(trades["breakdown"].mean()),
        "avg_return": float(r.mean()),
        "median_return": float(r.median()),
        "avg_win": float(r[r > 0].mean()) if (r > 0).any() else np.nan,
        "avg_loss": float(r[r < 0].mean()) if (r < 0).any() else np.nan,
        "profit_factor": float(wins / losses) if losses > 0 else np.nan,
        "avg_days_held": float(trades["days_held"].mean()),
        "avg_costs": float(trades["costs"].mean()),
    }
    return pd.Series(stats, name=name)
