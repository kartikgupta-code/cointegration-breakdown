"""Fake price data with known properties, shared by the tests.

Real prices can't tell us whether the code is right, because we don't know the true
answer. With simulated prices we do: we build a pair that is cointegrated by design,
with a known hedge ratio and half-life, and check that the code recovers them.
"""
import numpy as np
import pandas as pd
import pytest


def make_pair(n=1500, beta=0.8, half_life=10.0, noise=0.02, seed=0, break_at=None):
    """Two log-price series where y = 1 + beta * x + spread, and the spread mean-reverts.

    The spread follows an AR(1) process whose half-life is `half_life` days.
    If `break_at` is given, the spread becomes a random walk from that day on
    (the pair breaks down).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n)
    x = np.cumsum(rng.normal(0, 0.01, n)) + 4.0
    phi = 0.5 ** (1 / half_life)  # daily persistence that gives this half-life
    s = np.zeros(n)
    for t in range(1, n):
        keep = 1.0 if (break_at is not None and t >= break_at) else phi
        s[t] = keep * s[t - 1] + rng.normal(0, noise)
    y = 1.0 + beta * x + s
    return pd.Series(y, dates, name="Y"), pd.Series(x, dates, name="X")


@pytest.fixture
def coint_pair():
    return make_pair()


@pytest.fixture
def random_walk_pair():
    """Two unrelated random walks: not cointegrated."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2010-01-01", periods=1500)
    y = pd.Series(np.cumsum(rng.normal(0, 0.01, 1500)) + 4, dates)
    x = pd.Series(np.cumsum(rng.normal(0, 0.01, 1500)) + 4, dates)
    return y, x
