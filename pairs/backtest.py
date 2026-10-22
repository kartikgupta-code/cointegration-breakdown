"""Event-driven backtest of the z-score pairs strategy.

Rules (defaults in ``StrategyConfig``):

* Entry when |z| crosses ``entry_z`` (2.0): short the spread if z > 0, long if z < 0.
* At entry the hedge (alpha, beta, sigma) is frozen; later z-scores use the frozen hedge.
* Exit on convergence (z returns to ``exit_z``), stop-loss (|z| >= ``stop_z``, 4.0) or
  time stop (``max_hold``, 126 trading days). Stop-loss and time-stop exits are breakdowns.

Execution and accounting:

* Signals use the close of day t; orders fill at the close of day t+1 (no look-ahead).
* Each trade deploys $1 of gross exposure, split 1/(1+|beta|) and |beta|/(1+|beta|)
  across the two legs, held at fixed share counts.
* Costs: ``cost_bps`` per side on traded notional, plus ``borrow_rate`` per year on the
  short leg.

``build_portfolio`` allocates trades to a fixed number of equal capital slots.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    entry_z: float = 2.0
    exit_z: float = 0.0
    stop_z: float = 4.0
    max_hold: int = 126           # trading days (~6 months)
    max_pval: float | None = 0.05 # only trade pairs that pass the cointegration test (None = any pair)
    cost_bps: float = 5.0         # commission + slippage per side, in basis points (0.01%)
    borrow_rate: float = 0.01     # yearly fee for borrowing the shorted stock

    def as_dict(self) -> dict:
        return asdict(self)


def simulate_pair(prices_y: pd.Series, prices_x: pd.Series, signals: pd.DataFrame,
                  config: StrategyConfig, allow: pd.Series | None = None,
                  warn: pd.Series | None = None) -> list[dict]:
    """Run the strategy on one pair. Returns a list of trades (dicts).

    signals: output of breakdown.pair_signals (needs alpha, beta, resid_std, z, pval).
    allow: optional True/False per day. A new trade may only start on days marked True
           (this is where a breakdown filter plugs in).
    warn:  optional True/False per day. An open trade is closed early on a True day
           (an "exit on warning" rule).
    Each trade includes `pnl`: an array of daily profit and loss per $1 of exposure,
    from the entry day to the exit day, costs included. `cost_pnl` holds just the
    costs part, so robustness tests can flip a trade's direction and keep its costs.
    """
    n = len(signals)
    z = signals["z"].to_numpy()
    alpha = signals["alpha"].to_numpy()
    beta = signals["beta"].to_numpy()
    sd = signals["resid_std"].to_numpy()
    ly, lx = np.log(prices_y.to_numpy()), np.log(prices_x.to_numpy())
    py, px = prices_y.to_numpy(), prices_x.to_numpy()
    dates = signals.index

    can_enter = np.isfinite(z) & np.isfinite(sd) & (sd > 0)
    if config.max_pval is not None:
        can_enter &= signals["pval"].to_numpy() <= config.max_pval
    if allow is not None:
        can_enter &= allow.reindex(dates).fillna(False).to_numpy(bool)
    warn_arr = None if warn is None else warn.reindex(dates).fillna(False).to_numpy(bool)

    cost = config.cost_bps / 1e4
    daily_borrow = config.borrow_rate / 252
    trades = []
    t = 1
    while t < n - 1:
        crossed = (abs(z[t]) >= config.entry_z and np.isfinite(z[t - 1])
                   and abs(z[t - 1]) < config.entry_z and abs(z[t]) < config.stop_z)
        if not (crossed and can_enter[t]):
            t += 1
            continue

        a, b, s = alpha[t], beta[t], sd[t]
        direction = -np.sign(z[t])  # +1 = long the spread (buy y, sell x)
        e = t + 1                    # executed at the next close
        gross = 1 + abs(b)
        shares_y = direction / gross / py[e]
        shares_x = -direction * b / gross / px[e]

        k, outcome, worst_z = e, "end_of_data", 0.0
        while k < n - 1:
            zf = (ly[k] - a - b * lx[k]) / s       # z-score with the frozen hedge
            worst_z = max(worst_z, -direction * zf)
            if direction * zf >= -config.exit_z:
                outcome = "converged"
            elif -direction * zf >= config.stop_z:
                outcome = "stop"
            elif k - e >= config.max_hold:
                outcome = "time"
            elif warn_arr is not None and warn_arr[k]:
                outcome = "warning_exit"
            if outcome != "end_of_data":
                break
            k += 1
        x = min(k + 1, n - 1)  # exit executes at the next close

        value = shares_y * py[e:x + 1] + shares_x * px[e:x + 1]
        short_notional = np.where(shares_y < 0, -shares_y * py[e:x + 1], 0) + \
                         np.where(shares_x < 0, -shares_x * px[e:x + 1], 0)
        gross_notional_exit = abs(shares_y) * py[x] + abs(shares_x) * px[x]
        cost_pnl = np.zeros(x - e + 1)                        # costs only (always negative)
        cost_pnl[0] = -cost * 1.0                             # entry trading cost
        cost_pnl[1:] = -daily_borrow * short_notional[1:]     # borrow fee on the short leg
        cost_pnl[-1] -= cost * gross_notional_exit            # exit trading cost
        pnl = cost_pnl.copy()
        pnl[1:] += np.diff(value)                             # price P&L of the position

        trades.append({
            "signal_date": dates[t], "entry_date": dates[e], "exit_date": dates[x],
            "direction": int(direction), "z_entry": z[t], "beta": b, "half_life_entry":
            signals["half_life"].iloc[t] if "half_life" in signals else np.nan,
            "outcome": outcome, "days_held": x - e,
            "gross_return": value[-1] - value[0],
            "costs": cost * (1 + gross_notional_exit) + daily_borrow * short_notional[1:].sum(),
            "net_return": pnl.sum(), "worst_z": worst_z,
            "worst_drawdown": float(np.min(np.cumsum(pnl))),
            "pnl": pnl, "cost_pnl": cost_pnl,
        })
        t = x  # look for the next entry after this trade closes
    return trades


def run_universe(prices: pd.DataFrame, pairs: list[tuple[str, str, str]],
                 signals: dict[tuple[str, str], pd.DataFrame], config: StrategyConfig,
                 allow_fn: Callable[[pd.DataFrame], pd.Series] | None = None,
                 warn_fn: Callable[[pd.DataFrame], pd.Series] | None = None) -> pd.DataFrame:
    """Run `simulate_pair` on every pair and stack the trades into one table.

    allow_fn / warn_fn take a pair's signal table and return the allow / warn series,
    so the same filter rule can be applied to all pairs.
    """
    rows = []
    for a, b, sector in pairs:
        sig = signals[(a, b)]
        allow = allow_fn(sig) if allow_fn else None
        warn = warn_fn(sig) if warn_fn else None
        for tr in simulate_pair(prices[a], prices[b], sig, config, allow, warn):
            tr.update({"stock_y": a, "stock_x": b, "sector": sector})
            rows.append(tr)
    trades = pd.DataFrame(rows)
    if trades.empty:
        return trades
    trades["pair"] = trades["stock_y"] + "/" + trades["stock_x"]
    trades["breakdown"] = trades["outcome"].isin(["stop", "time"])
    return trades.sort_values(["entry_date", "pair"]).reset_index(drop=True)


def build_portfolio(trades: pd.DataFrame, dates: pd.DatetimeIndex, slots: int = 20) -> pd.DataFrame:
    """Combine trades into one portfolio with `slots` equal pots of capital.

    Trades are taken in order of their signal date (biggest |z| first on ties). A trade
    is skipped if all slots are busy. Each slot holds 1/slots of the capital, so the
    portfolio's daily return is the sum of open trades' daily P&L divided by `slots`.
    Unused slots sit in cash earning nothing.

    Returns daily `ret` (portfolio return), `n_open` (busy slots), and an `accepted`
    column is added to `trades` in place.
    """
    pos = {d: i for i, d in enumerate(dates)}
    daily = np.zeros(len(dates))
    n_open = np.zeros(len(dates), dtype=int)
    order = trades.assign(absz=trades["z_entry"].abs()) \
                  .sort_values(["signal_date", "absz"], ascending=[True, False]).index
    accepted = pd.Series(False, index=trades.index)
    for i in order:
        e, x = pos[trades.at[i, "entry_date"]], pos[trades.at[i, "exit_date"]]
        if n_open[e:x + 1].max() >= slots:
            continue
        accepted[i] = True
        n_open[e:x + 1] += 1
        daily[e:x + 1] += trades.at[i, "pnl"] / slots
    trades["accepted"] = accepted
    return pd.DataFrame({"ret": daily, "n_open": n_open}, index=dates)
