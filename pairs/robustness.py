"""Robustness tests for backtest results.

* ``parameter_grid``: in- and out-of-sample Sharpe over a grid of entry/stop thresholds.
* ``coin_flip_test``: sign-randomization test that holds trade timing, sizing and costs fixed.
* ``block_bootstrap``: moving-block bootstrap of daily returns.
* ``cointegration_terrain``: pair x time grid of -log10 Engle-Granger p-values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import backtest as bt
from .metrics import TRADING_DAYS, sharpe_ratio


def parameter_grid(prices: pd.DataFrame, pairs: list, signals: dict, entry_levels, stop_levels,
                   base_config: bt.StrategyConfig, allow_fn=None, slots: int = 20,
                   split: str = "2017-01-01", start: str = "2008-01-01") -> pd.DataFrame:
    """In-sample and out-of-sample Sharpe for every (entry z, stop z) combination.

    Combinations where the stop isn't at least 1 above the entry are skipped (NaN):
    the trade would be stopped out almost immediately.
    """
    rows = []
    for entry in entry_levels:
        for stop in stop_levels:
            row = {"entry": entry, "stop": stop}
            if stop - entry < 1.0:
                rows.append(row | {"sharpe_in": np.nan, "sharpe_out": np.nan, "trades": 0})
                continue
            cfg = bt.StrategyConfig(**{**base_config.as_dict(), "entry_z": entry, "stop_z": stop})
            trades = bt.run_universe(prices, pairs, signals, cfg, allow_fn=allow_fn)
            ret = bt.build_portfolio(trades, prices.index, slots=slots)["ret"]
            rows.append(row | {"sharpe_in": sharpe_ratio(ret.loc[start:split].iloc[:-1]),
                               "sharpe_out": sharpe_ratio(ret.loc[split:]),
                               "trades": len(trades)})
    return pd.DataFrame(rows)


def coin_flip_test(trades: pd.DataFrame, dates: pd.DatetimeIndex, slots: int = 20,
                   start: str = "2017-01-01", end: str | None = None,
                   n_sims: int = 1000, seed: int = 0) -> dict:
    """Compare the strategy's Sharpe with 1,000 versions that pick each trade's direction at random.

    `trades` must come from `build_portfolio` (it uses the `accepted` column), so the
    random versions hold exactly the same trades for exactly the same days. Only the
    direction changes. Costs are always paid, whichever way the coin lands.
    Returns the real Sharpe, the simulated Sharpes, and the share of coin-flip runs
    that did at least as well (a p-value).
    """
    window = dates[(dates >= pd.Timestamp(start)) & ((dates <= pd.Timestamp(end)) if end else True)]
    pos = {d: i for i, d in enumerate(window)}
    first, last = window[0], window[-1]
    acc = trades[trades["accepted"] & (trades["exit_date"] >= first) & (trades["entry_date"] <= last)]

    gross = np.zeros((len(acc), len(window)))  # direction-dependent part of each trade's P&L
    costs = np.zeros(len(window))              # costs, paid regardless of direction
    for k, t in enumerate(acc.itertuples()):
        days = pd.DatetimeIndex(dates[(dates >= t.entry_date) & (dates <= t.exit_date)])
        keep = (days >= first) & (days <= last)
        idx = [pos[d] for d in days[keep]]
        gross[k, idx] = ((t.pnl - t.cost_pnl) / slots)[keep]
        costs[idx] += (t.cost_pnl / slots)[keep]

    def sharpe(r):
        sd = r.std(axis=-1, ddof=1)
        return r.mean(axis=-1) / sd * np.sqrt(TRADING_DAYS)

    actual = float(sharpe(gross.sum(0) + costs))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_sims, len(acc)))
    sims = sharpe(signs @ gross + costs)
    return {"actual": actual, "sims": sims, "p_value": float((sims >= actual).mean()),
            "n_trades": len(acc)}


def block_bootstrap(returns: pd.Series, n_paths: int = 1000, block: int = 21, seed: int = 0) -> np.ndarray:
    """Alternative equity curves built from random blocks of the real daily returns.

    Blocks of `block` days (about a month) keep short-term patterns like volatility
    clustering intact. Returns an array of shape (n_paths, len(returns)) of growth of $1.
    """
    r = returns.to_numpy()
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :n]
    return np.cumprod(1 + r[idx], axis=1)


def cointegration_terrain(signals: dict, pairs: list, every: int = 20, cap: float = 4.0):
    """Evidence of cointegration for every pair over time, as a grid for a 3D surface.

    Height = -log10(p-value), capped at `cap`: 0 means no evidence, 1.3 is the usual
    p = 0.05 bar, 4 means p = 0.0001. Pairs are grouped by sector and, within a sector,
    sorted by their average evidence. Returns (dates, pair labels, sector labels, grid)
    where grid has one row per pair and one column per sampled date.
    """
    order = []
    for sector in dict.fromkeys(sec for _, _, sec in pairs):
        members = [(a, b) for a, b, sec in pairs if sec == sector]
        strength = {k: (-np.log10(signals[k]["pval"].clip(lower=1e-12))).mean() for k in members}
        order += [(k, sector) for k in sorted(members, key=strength.get, reverse=True)]
    first = signals[order[0][0]]
    dates = first.index[first["pval"].notna().to_numpy()][::every]
    grid = np.vstack([np.clip(-np.log10(signals[k]["pval"].reindex(dates).astype(float).clip(lower=1e-12)), 0, cap)
                      for k, _ in order])
    labels = [f"{a}/{b}" for (a, b), _ in order]
    sectors = [sec for _, sec in order]
    return dates, labels, sectors, grid
