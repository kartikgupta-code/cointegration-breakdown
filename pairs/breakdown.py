"""Breakdown features, cointegration regimes and the breakdown classifier.

A divergence event starts when a pair's rolling z-score crosses +/-2. It is labelled a
breakdown if, with the hedge frozen at entry, the spread reaches the stop-loss or fails
to converge within the holding limit (see ``backtest.simulate_pair``).

``pair_signals`` computes 12 point-in-time features per pair and day. ``BreakdownModel``
maps entry-day features to P(breakdown) with a logistic regression. ``walk_forward_models``
refits it annually on events resolved before each year, and ``walk_forward_filter`` turns
the refits into an entry filter for the backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cointegration import rolling_cointegration
from .spread import rolling_zscore

# Point-in-time features: each is computed from data up to and including day t.
SIGNALS: dict[str, str] = {
    "pval": "Engle-Granger p-value on the last 252 days (the standard formation test)",
    "pval_short": "Engle-Granger p-value on the last 126 days (has the link weakened recently?)",
    "half_life": "Days for a gap to halve, AR(1) on the last 252 days",
    "half_life_short": "Same half-life, on the last 126 days",
    "beta_drift": "Change in hedge ratio: 126-day vs 252-day estimate (absolute difference)",
    "corr_long": "Correlation of daily returns over the last 252 days",
    "corr_drop": "252-day return correlation minus 63-day return correlation",
    "vol_ratio": "Spread volatility, last 21 days vs last 252 days",
    "jump": "Largest one-day spread move in the last 5 days, in normal-day units",
    "z_speed": "Change in z-score over the last 10 days (how fast it diverged)",
    "frac_coint": "Share of the last 2 years the pair tested as cointegrated (track record)",
    "mkt_vol": "Market (SPY) volatility over the last 21 days, annualized",
}

HALF_LIFE_CAP = 500.0  # infinite half-lives are capped so averages stay finite


def pair_signals(log_y: pd.Series, log_x: pd.Series, mkt_returns: pd.Series | None = None,
                 window: int = 252, short_window: int = 126, step: int = 5) -> pd.DataFrame:
    """Daily z-score, hedge parameters and warning signals for one pair.

    log_y, log_x: log prices of the two stocks (y is hedged with x).
    mkt_returns: optional daily market returns, for the mkt_vol signal.
    The slow statistics (cointegration tests) are recomputed every `step` days and
    carried forward in between.
    """
    out = rolling_zscore(log_y, log_x, window)  # alpha, beta, resid_std, spread, z

    long = rolling_cointegration(log_y, log_x, window, step)
    short = rolling_cointegration(log_y, log_x, short_window, step)
    daily = lambda s: s.reindex(log_y.index).ffill()

    out["pval"] = daily(long["pvalue"])
    out["pval_short"] = daily(short["pvalue"])
    out["half_life"] = daily(long["half_life"]).clip(upper=HALF_LIFE_CAP)
    out["half_life_short"] = daily(short["half_life"]).clip(upper=HALF_LIFE_CAP)
    beta_long, beta_short = daily(long["beta"]), daily(short["beta"])
    out["beta_drift"] = (beta_short - beta_long).abs()

    ret_y, ret_x = log_y.diff(), log_x.diff()
    out["corr_long"] = ret_y.rolling(window).corr(ret_x)
    out["corr_drop"] = out["corr_long"] - ret_y.rolling(63).corr(ret_x)

    # Daily change in the hedged spread, using yesterday's hedge ratio.
    d_spread = ret_y - out["beta"].shift(1) * ret_x
    normal_vol = d_spread.rolling(window).std()
    out["vol_ratio"] = d_spread.rolling(21).std() / normal_vol
    out["jump"] = d_spread.abs().rolling(5).max() / normal_vol
    out["z_speed"] = out["z"] - out["z"].shift(10)

    is_coint = (out["pval"] <= 0.05).astype(float).where(out["pval"].notna())
    out["frac_coint"] = is_coint.rolling(2 * window, min_periods=window).mean()

    if mkt_returns is not None:
        out["mkt_vol"] = mkt_returns.reindex(log_y.index).rolling(21).std() * np.sqrt(252)
    return out


def relationship_spells(pvalues: pd.Series, threshold: float = 0.05,
                        max_gap: int = 4) -> pd.DataFrame:
    """Stretches of time when a pair tested as cointegrated.

    `pvalues` is a rolling p-value series (e.g. weekly). A spell starts when the
    p-value drops to `threshold` or below and ends once it has stayed above for more
    than `max_gap` consecutive observations (so a single noisy week doesn't end it).

    Returns one row per spell: start, end (last cointegrated observation), length in
    observations, and ``ongoing`` (spell still open at the end of the sample).
    """
    p = pvalues.dropna()
    together = (p <= threshold).to_numpy()
    spells, start, last_in, gap = [], None, None, 0
    for i, ok in enumerate(together):
        if ok:
            if start is None:
                start = i
            last_in, gap = i, 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                spells.append((start, last_in, False))
                start, gap = None, 0
    if start is not None:
        spells.append((start, last_in, True))
    rows = [{"start": p.index[s], "end": p.index[e], "length": e - s + 1, "ongoing": ongoing}
            for s, e, ongoing in spells]
    return pd.DataFrame(rows, columns=["start", "end", "length", "ongoing"])


def signal_auc(values: pd.Series, is_breakdown: pd.Series) -> float:
    """ROC AUC for ranking breakdowns above convergences.

    Computed from ranks as the Mann-Whitney U statistic over n_pos * n_neg; ties count
    one half. 0.5 indicates no skill.
    """
    v = pd.Series(values, dtype=float)
    y = pd.Series(is_breakdown, dtype=bool)
    ok = v.notna()
    v, y = v[ok], y[ok]
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = v.rank()  # ties get the average rank, which counts them as half
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def universe_signals(log_prices: pd.DataFrame, pairs: list[tuple[str, str, str]],
                     mkt_returns: pd.Series | None = None) -> dict[tuple[str, str], pd.DataFrame]:
    """`pair_signals` for every pair, stored as float32 to save memory (~200 MB for 600 pairs)."""
    return {(a, b): pair_signals(log_prices[a], log_prices[b], mkt_returns).astype("float32")
            for a, b, _ in pairs}


def signals_at_entry(trades: pd.DataFrame, signals: dict[tuple[str, str], pd.DataFrame],
                     columns: list[str] | None = None) -> pd.DataFrame:
    """Features observed on each trade's signal date."""
    columns = columns or list(SIGNALS)
    rows = [signals[(r.stock_y, r.stock_x)].loc[r.signal_date, columns]
            for r in trades.itertuples()]
    out = pd.DataFrame(rows, index=trades.index).astype(float)
    out["abs_z"] = trades["z_entry"].abs()
    return out


class BreakdownModel:
    """Logistic regression mapping entry-day features to P(breakdown).

    Preprocessing is fitted on the training sample only: half-lives are log-transformed,
    features are winsorized at the 1st/99th percentiles and standardized. Each weight is
    therefore the change in log-odds per one-standard-deviation move in the feature.
    """

    FEATURES = list(SIGNALS) + ["abs_z"]
    LOG_FEATURES = ["half_life", "half_life_short"]

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.FEATURES].astype(float).copy()
        for c in self.LOG_FEATURES:
            X[c] = np.log(X[c].clip(lower=0.5))
        X = X.clip(self.lo_, self.hi_, axis=1)
        return (X - self.mean_) / self.std_

    def fit(self, X: pd.DataFrame, is_breakdown: pd.Series) -> BreakdownModel:
        import statsmodels.api as sm

        X = X[self.FEATURES].astype(float)
        ok = X.notna().all(axis=1)
        X, y = X[ok], is_breakdown[ok].astype(float)
        logged = X.copy()
        for c in self.LOG_FEATURES:
            logged[c] = np.log(logged[c].clip(lower=0.5))
        self.lo_, self.hi_ = logged.quantile(0.01), logged.quantile(0.99)
        clipped = logged.clip(self.lo_, self.hi_, axis=1)
        self.mean_, self.std_ = clipped.mean(), clipped.std()
        self.result_ = sm.Logit(y, sm.add_constant(self._prepare(X))).fit(disp=0)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """P(breakdown) for each row; NaN where any feature is missing."""
        import statsmodels.api as sm

        Z = self._prepare(X)
        ok = Z.notna().all(axis=1)
        out = pd.Series(np.nan, index=X.index)
        if ok.any():
            out[ok] = self.result_.predict(sm.add_constant(Z[ok], has_constant="add"))
        return out

    def predict_daily(self, signals: pd.DataFrame) -> pd.Series:
        """P(breakdown) for every day of one pair's signal table (used as an entry filter)."""
        X = signals.assign(abs_z=signals["z"].abs())
        return self.predict(X)

    def coefficients(self) -> pd.DataFrame:
        """Fitted weights, p-values and odds ratio per standard deviation."""
        r = self.result_
        return pd.DataFrame({"weight": r.params, "p_value": r.pvalues,
                             "odds_per_sd": np.exp(r.params)}).drop(index="const")


def walk_forward_models(features: pd.DataFrame, is_breakdown: pd.Series, signal_dates: pd.Series,
                        exit_dates: pd.Series, years: list[int]) -> dict[int, tuple[BreakdownModel, float]]:
    """Refit the breakdown model once a year on an expanding window.

    The model for year Y is trained on every event whose exit date falls before 1 January Y.
    Purging on the exit date (not the signal date) means no training label depends on prices
    observed in year Y or later. The cutoff is the median predicted probability on that
    year's training sample.

    Returns {year: (model, cutoff)}.
    """
    models = {}
    for year in years:
        train = (exit_dates < pd.Timestamp(year, 1, 1)).to_numpy()
        model = BreakdownModel().fit(features[train], is_breakdown[train])
        cutoff = float(np.nanmedian(model.predict(features[train])))
        models[year] = (model, cutoff)
    return models


def walk_forward_filter(models: dict[int, tuple[BreakdownModel, float]]):
    """Entry filter for ``backtest.run_universe`` that applies each year's own model.

    Days in years without a model are not tradable.
    """
    def allow(signals: pd.DataFrame) -> pd.Series:
        out = pd.Series(False, index=signals.index)
        year = signals.index.year
        for y, (model, cutoff) in models.items():
            rows = year == y
            if rows.any():
                out[rows] = model.predict_daily(signals[rows]) <= cutoff
        return out
    return allow
