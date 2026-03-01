"""
Portfolio-level risk analytics.

Implements:
  - Correlation matrix
  - Parametric VaR (Value at Risk)
  - CVaR / Expected Shortfall
  - Portfolio beta vs benchmark
  - Concentration risk per asset class
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.market_data.feeds import (
    fetch_returns_for_tickers,
    build_covariance_matrix,
    get_log_returns,
    estimate_vol_mu,
)
from risk_engine.risk_models.margin import MarginAccount

_TRADING_DAYS = 252


# ── Correlation matrix ────────────────────────────────────────────────────────

def correlation_matrix(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    """
    Return the correlation matrix of daily log returns for the given tickers.
    """
    returns_df = fetch_returns_for_tickers(tickers, period)
    return returns_df.corr()


# ── VaR (Parametric / Variance-Covariance) ───────────────────────────────────

def portfolio_var(
    account: MarginAccount,
    prices: dict[str, float],
    confidence: float = 0.95,
    horizon: int = 1,
    period: str = "1y",
) -> float:
    """
    Parametric (Variance-Covariance) Value at Risk for the portfolio.

    VaR is the loss not exceeded with probability `confidence` over `horizon` days.
    Returns the dollar VaR (positive = potential loss).
    """
    if not account.positions:
        return 0.0

    tickers = [p.asset.ticker for p in account.positions]
    weights = _dollar_weights(account, prices)

    cov = build_covariance_matrix(tickers, period)
    # Align order
    cov = cov.reindex(index=tickers, columns=tickers).fillna(0)
    w = np.array([weights.get(t, 0.0) for t in tickers])

    portfolio_variance = float(w @ cov.values @ w)
    portfolio_sigma = np.sqrt(portfolio_variance * horizon)

    z = stats.norm.ppf(confidence)
    return float(z * portfolio_sigma)


def portfolio_cvar(
    account: MarginAccount,
    prices: dict[str, float],
    confidence: float = 0.95,
    period: str = "1y",
) -> float:
    """
    Conditional VaR (Expected Shortfall) — the expected loss given that
    we are in the tail beyond the VaR threshold.

    CVaR = σ × φ(z) / (1 - confidence)
    where φ is the standard normal PDF and z is the confidence z-score.
    """
    if not account.positions:
        return 0.0

    tickers = [p.asset.ticker for p in account.positions]
    weights = _dollar_weights(account, prices)

    cov = build_covariance_matrix(tickers, period)
    cov = cov.reindex(index=tickers, columns=tickers).fillna(0)
    w = np.array([weights.get(t, 0.0) for t in tickers])

    portfolio_sigma = float(np.sqrt(w @ cov.values @ w))
    z = stats.norm.ppf(confidence)
    cvar = portfolio_sigma * stats.norm.pdf(z) / (1.0 - confidence)
    return float(cvar)


# ── Portfolio Beta ────────────────────────────────────────────────────────────

def portfolio_beta(
    account: MarginAccount,
    prices: dict[str, float],
    benchmark: str = "SPY",
    period: str = "1y",
) -> float:
    """
    Dollar-weighted portfolio beta relative to a benchmark (default SPY).

    β_portfolio = Σ (w_i × β_i)  where β_i = Cov(r_i, r_bm) / Var(r_bm)
    """
    if not account.positions:
        return 0.0

    tickers = [p.asset.ticker for p in account.positions]
    all_tickers = list(set(tickers + [benchmark]))
    returns_df = fetch_returns_for_tickers(all_tickers, period)

    if benchmark not in returns_df.columns:
        return 1.0  # fallback

    bm_var = float(returns_df[benchmark].var())
    if bm_var == 0:
        return 1.0

    weights = _dollar_weights(account, prices)
    total_w = sum(weights.values())
    if total_w == 0:
        return 0.0

    beta = 0.0
    for ticker, w in weights.items():
        if ticker in returns_df.columns:
            cov_i_bm = float(returns_df[ticker].cov(returns_df[benchmark]))
            beta_i = cov_i_bm / bm_var
        else:
            beta_i = 1.0
        beta += (w / total_w) * beta_i

    return float(beta)


# ── Concentration risk ────────────────────────────────────────────────────────

def concentration_risk(
    account: MarginAccount, prices: dict[str, float]
) -> dict[str, float]:
    """
    Returns the fraction of total notional exposure by asset class.

    Example: {"STOCK": 0.40, "CRYPTO": 0.50, "COMMODITY": 0.10}
    """
    if not account.positions:
        return {}

    class_notional: dict[str, float] = {}
    total = 0.0
    for p in account.positions:
        ac = p.asset.asset_class.value
        current = prices.get(p.asset.ticker, p.entry_price)
        notional = p.current_notional(current)
        class_notional[ac] = class_notional.get(ac, 0.0) + notional
        total += notional

    if total == 0:
        return {}
    return {k: v / total for k, v in class_notional.items()}


def position_concentration(
    account: MarginAccount, prices: dict[str, float]
) -> dict[str, float]:
    """
    Fraction of total notional per individual position label.
    """
    if not account.positions:
        return {}

    notionals = {}
    total = 0.0
    for p in account.positions:
        current = prices.get(p.asset.ticker, p.entry_price)
        notional = p.current_notional(current)
        notionals[p.label] = notional
        total += notional

    if total == 0:
        return {}
    return {k: v / total for k, v in notionals.items()}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dollar_weights(
    account: MarginAccount, prices: dict[str, float]
) -> dict[str, float]:
    """
    Dollar-value weights per ticker (sum of notional across all positions for that ticker).
    Used internally for covariance-based risk calculations.
    """
    weights: dict[str, float] = {}
    for p in account.positions:
        ticker = p.asset.ticker
        current = prices.get(ticker, p.entry_price)
        notional = p.current_notional(current)
        # Sign: LONG = positive exposure, SHORT = negative
        signed = notional if p.direction == "LONG" else -notional
        weights[ticker] = weights.get(ticker, 0.0) + signed
    return weights
