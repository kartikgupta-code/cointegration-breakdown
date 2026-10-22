"""Price data: download, cache and clean.

Adjusted daily closes are fetched from Yahoo Finance via ``yfinance`` and cached as CSV
under ``data/raw/`` so every run uses the same snapshot. ``DEFAULT_END`` pins the sample
end date for reproducibility; pass ``refresh=True`` to re-download.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Starting in 2007 gives a year of warm-up data before the 2008 crisis.
DEFAULT_START = "2007-01-01"
# Pinned so every notebook sees the same history. yfinance treats `end` as exclusive,
# so this includes prices up to 2026-10-19.
DEFAULT_END = "2026-10-20"


def _cache_name(tickers: list[str], start: str, end: str | None) -> str:
    """Build a file name for a download. Long ticker lists get a short hash instead."""
    end_label = end or "latest"
    if len(tickers) <= 5:
        label = "_".join(tickers)
    else:
        digest = hashlib.md5(",".join(sorted(tickers)).encode()).hexdigest()[:8]
        label = f"{len(tickers)}tickers_{digest}"
    return f"{label}_{start}_{end_label}.csv"


def download_prices(tickers: list[str], start: str = DEFAULT_START,
                    end: str | None = DEFAULT_END) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance (no caching)."""
    import yfinance as yf  # imported here so the rest of the package works offline

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    prices = raw["Close"]
    if isinstance(prices, pd.Series):  # a single ticker comes back as a Series
        prices = prices.to_frame(tickers[0])
    prices = prices.reindex(columns=list(tickers))
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    return prices.sort_index()


def load_prices(tickers: list[str], start: str = DEFAULT_START,
                end: str | None = DEFAULT_END, refresh: bool = False) -> pd.DataFrame:
    """Return adjusted close prices (one column per ticker), using the CSV cache.

    The first call downloads and saves to data/raw/. Later calls with the same
    tickers and dates read the saved file.
    """
    tickers = list(dict.fromkeys(tickers))  # remove duplicates, keep order
    path = RAW_DIR / _cache_name(tickers, start, end)
    if path.exists() and not refresh:
        prices = pd.read_csv(path, index_col="date", parse_dates=True)
        return prices[tickers]
    prices = download_prices(tickers, start=start, end=end)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    return prices


def clean_prices(prices: pd.DataFrame, min_coverage: float = 0.98,
                 max_fill_days: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Drop tickers with too much missing data and fill short gaps.

    A ticker is dropped if it has prices on fewer than `min_coverage` of the trading
    days (for example, a company that listed halfway through the sample). Short gaps
    of up to `max_fill_days` days are filled with the last known price.

    Returns the cleaned prices and the list of tickers that were dropped.
    """
    prices = prices.dropna(how="all")  # days where nothing traded (holidays)
    coverage = prices.notna().mean()
    dropped = coverage[coverage < min_coverage].index.tolist()
    kept = prices.drop(columns=dropped).ffill(limit=max_fill_days)
    kept = kept.dropna()  # anything still missing is at the very start; trim it
    return kept, dropped


def log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Natural log of prices. Differences of log prices are (approximately) % returns."""
    return np.log(prices)


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Save a results table to results/tables/<name>.csv and return the path."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"{name}.csv"
    df.to_csv(path)
    return path


def save_processed(obj, name: str) -> Path:
    """Save an intermediate result (any Python object) to data/processed/ with pickle."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.pkl"
    pd.to_pickle(obj, path)
    return path


def load_processed(name: str):
    """Load an object saved by `save_processed`, or return None if it doesn't exist."""
    path = PROCESSED_DIR / f"{name}.pkl"
    return pd.read_pickle(path) if path.exists() else None
