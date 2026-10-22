"""Stock universe and candidate pairs.

80 US large caps, 16 in each of five sectors, all listed throughout 2007-2026. Pairs are
formed only within a sector, where a shared economic driver gives a prior reason to
expect cointegration.

Survivorship bias: constituents are drawn from companies listed today, so firms that
failed or were acquired during the sample (e.g. Lehman Brothers, Wachovia) are absent.
Two initial picks with no Yahoo history (BK, CTRA) were replaced by NTRS and RRC.
Measured breakdown rates are therefore likely understated.
"""
from __future__ import annotations

from itertools import combinations

SECTORS: dict[str, list[str]] = {
    "Consumer Staples": ["KO", "PEP", "PG", "CL", "KMB", "GIS", "HSY", "MDLZ",
                         "CPB", "SJM", "CAG", "MKC", "CLX", "CHD", "WMT", "COST"],
    "Energy": ["XOM", "CVX", "COP", "OXY", "EOG", "DVN", "APA", "HAL",
               "SLB", "BKR", "VLO", "EQT", "RRC", "MUR", "HP", "NOV"],
    "Financials": ["JPM", "BAC", "C", "WFC", "GS", "MS", "USB", "PNC",
                   "TFC", "NTRS", "STT", "SCHW", "AXP", "COF", "MET", "PRU"],
    "Utilities": ["DUK", "SO", "D", "AEP", "EXC", "XEL", "ED", "PEG",
                  "SRE", "WEC", "ES", "DTE", "ETR", "PPL", "CNP", "AEE"],
    "Technology": ["AAPL", "MSFT", "ORCL", "IBM", "INTC", "CSCO", "QCOM", "TXN",
                   "ADI", "AMD", "NVDA", "HPQ", "ADBE", "AMAT", "MU", "KLAC"],
}

BENCHMARK = "SPY"  # S&P 500 ETF, the "just buy the market" comparison


def all_tickers(include_benchmark: bool = False) -> list[str]:
    """Every ticker in the universe, sector by sector."""
    tickers = [t for names in SECTORS.values() for t in names]
    return tickers + [BENCHMARK] if include_benchmark else tickers


def sector_of(ticker: str) -> str:
    """The sector a ticker belongs to."""
    for sector, names in SECTORS.items():
        if ticker in names:
            return sector
    raise KeyError(f"{ticker} is not in the universe")


def within_sector_pairs(available: list[str] | None = None) -> list[tuple[str, str, str]]:
    """All (stock_a, stock_b, sector) pairs where both stocks share a sector.

    If `available` is given, pairs using a ticker not in that list are skipped
    (for example, tickers dropped for missing data).
    """
    pairs = []
    for sector, names in SECTORS.items():
        names = [t for t in names if available is None or t in available]
        pairs.extend((a, b, sector) for a, b in combinations(names, 2))
    return pairs
