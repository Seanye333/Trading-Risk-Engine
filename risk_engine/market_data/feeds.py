"""
Market data fetcher using yfinance.

Provides OHLCV data, historical returns, and vol/drift estimates.
Falls back to hardcoded synthetic parameters if yfinance is unavailable.
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

try:
    import yfinance as yf
    _YFINANCE_AVAILABLE = True
except ImportError:
    _YFINANCE_AVAILABLE = False

# Annualisation constant (trading days per year)
_TRADING_DAYS = 252

# Fallback synthetic parameters (mu, sigma) annualised per ticker
_SYNTHETIC_PARAMS: dict[str, tuple[float, float]] = {
    "BTC-USD":  (0.60,  0.80),
    "ETH-USD":  (0.70,  0.90),
    "AAPL":     (0.15,  0.25),
    "SPY":      (0.10,  0.18),
    "EURUSD=X": (0.01,  0.07),
    "GC=F":     (0.05,  0.15),
    "CL=F":     (0.08,  0.35),
}

_SYNTHETIC_PRICES: dict[str, float] = {
    "BTC-USD":  65_000.0,
    "ETH-USD":  3_200.0,
    "AAPL":     185.0,
    "SPY":      520.0,
    "EURUSD=X": 1.085,
    "GC=F":     2_350.0,
    "CL=F":     78.0,
}


def fetch_ohlcv(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Download OHLCV data for a ticker.

    Returns a DataFrame with columns: Open, High, Low, Close, Volume.
    Falls back to an empty DataFrame with a warning if yfinance fails.
    """
    if not _YFINANCE_AVAILABLE:
        warnings.warn(f"yfinance not installed; no OHLCV data for {ticker}")
        return pd.DataFrame()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df.empty:
            warnings.warn(f"yfinance returned empty data for {ticker}")
        return df
    except Exception as exc:
        warnings.warn(f"yfinance error for {ticker}: {exc}")
        return pd.DataFrame()


def fetch_current_price(ticker: str) -> float:
    """
    Return the most recent closing price for a ticker.
    Falls back to a synthetic price if network is unavailable.
    """
    df = fetch_ohlcv(ticker, period="5d")
    close = _extract_close_series(df)
    if close is not None and not close.empty:
        return float(close.iloc[-1])
    price = _SYNTHETIC_PRICES.get(ticker)
    if price is None:
        warnings.warn(f"No price found for {ticker}; using 100.0 as placeholder")
        return 100.0
    return price


def _extract_close_series(df: pd.DataFrame) -> pd.Series | None:
    """
    Extract a 1-D Close price Series from a yfinance DataFrame,
    handling both simple and MultiIndex columns.
    """
    if df.empty:
        return None

    # Try simple column first
    if "Close" in df.columns:
        col = df["Close"]
        if isinstance(col, pd.DataFrame):
            col = col.iloc[:, 0]
        col = col.dropna()
        return col.squeeze() if not col.empty else None

    # Try MultiIndex: first level == "Close"
    if isinstance(df.columns, pd.MultiIndex):
        try:
            col = df["Close"]
            if isinstance(col, pd.DataFrame):
                col = col.iloc[:, 0]
            col = col.dropna()
            return col.squeeze() if not col.empty else None
        except KeyError:
            pass

    return None


def get_log_returns(ticker: str, period: str = "1y") -> pd.Series:
    """
    Return daily log returns for a ticker.
    Synthesises returns from hardcoded params if yfinance fails.
    """
    df = fetch_ohlcv(ticker, period)
    close = _extract_close_series(df)
    if close is not None and len(close) > 10:
        returns = np.log(close / close.shift(1)).dropna()
        if isinstance(returns, pd.DataFrame):
            returns = returns.iloc[:, 0]
        returns = returns.squeeze()
        returns.name = ticker
        if len(returns) > 10:
            return returns
    # Synthetic fallback
    mu, sigma = _SYNTHETIC_PARAMS.get(ticker, (0.10, 0.25))
    mu_daily = mu / _TRADING_DAYS
    sigma_daily = sigma / np.sqrt(_TRADING_DAYS)
    n = 252
    synthetic = pd.Series(
        np.random.normal(mu_daily, sigma_daily, n),
        name=ticker,
    )
    return synthetic


def estimate_vol_mu(ticker: str, period: str = "1y") -> tuple[float, float]:
    """
    Estimate annualised drift (mu) and volatility (sigma) from historical data.

    Returns (mu, sigma) as annualised floats.
    """
    returns = get_log_returns(ticker, period)
    mu_daily = float(returns.mean())
    sigma_daily = float(returns.std())
    mu = mu_daily * _TRADING_DAYS
    sigma = sigma_daily * np.sqrt(_TRADING_DAYS)
    return mu, sigma


def fetch_returns_for_tickers(
    tickers: list[str], period: str = "1y"
) -> pd.DataFrame:
    """
    Return a DataFrame of daily log returns for multiple tickers.
    Columns are ticker symbols; rows are dates (NaN-filled where data is missing).

    Handles the case where some tickers use a DatetimeIndex (from yfinance)
    and others use a RangeIndex (synthetic fallback) by resetting all to RangeIndex
    and aligning to the shortest series length.
    """
    series_list: list[pd.Series] = []
    for t in tickers:
        s = get_log_returns(t, period)
        s.name = t
        series_list.append(s)

    # Align all series to the same length (shortest), reset index
    min_len = min(len(s) for s in series_list)
    aligned = {s.name: s.iloc[-min_len:].values for s in series_list}
    df = pd.DataFrame(aligned)
    return df.dropna()


def build_covariance_matrix(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    """
    Compute the annualised covariance matrix of log returns for a list of tickers.
    """
    returns_df = fetch_returns_for_tickers(tickers, period)
    cov = returns_df.cov() * _TRADING_DAYS
    return cov
