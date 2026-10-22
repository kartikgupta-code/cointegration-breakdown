"""Benchmark the batched rolling Engle-Granger test against a statsmodels loop.

Runs both implementations on the same simulated pair and windows, checks that the
p-values agree, and reports the speed-up.

    python scripts/benchmark_cointegration.py [--days 2520] [--window 252] [--step 5]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from pairs.cointegration import rolling_cointegration


def simulated_pair(n: int, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.01, n)) + 4
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0, 0.01)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(0.5 + 0.9 * x + spread, idx), pd.Series(x, idx)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=2520)
    parser.add_argument("--window", type=int, default=252)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()

    y, x = simulated_pair(args.days)
    t0 = time.perf_counter()
    fast = rolling_cointegration(y, x, args.window, args.step)
    t_fast = time.perf_counter() - t0

    yv, xv = y.to_numpy(), x.to_numpy()
    ends = [y.index.get_loc(d) for d in fast.index]
    t0 = time.perf_counter()
    slow = [coint(yv[e - args.window + 1:e + 1], xv[e - args.window + 1:e + 1],
                  trend="c", maxlag=1, autolag=None)[1] for e in ends]
    t_slow = time.perf_counter() - t0

    diff = np.max(np.abs(fast["pvalue"].to_numpy() - np.asarray(slow)))
    print(f"{len(ends)} windows of {args.window} days")
    print(f"statsmodels loop : {t_slow * 1e3:8.1f} ms")
    print(f"batched          : {t_fast * 1e3:8.1f} ms")
    print(f"speed-up         : {t_slow / t_fast:8.0f}x")
    print(f"max |p-value difference| = {diff:.1e}")


if __name__ == "__main__":
    main()
