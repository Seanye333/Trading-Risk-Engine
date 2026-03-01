"""
Monte Carlo simulation engine.

Implements:
  - Single-asset GBM path generation
  - Correlated multi-asset GBM via Cholesky decomposition
  - Per-position liquidation probability
  - Portfolio-level liquidation probability
  - Fan-chart data (percentile bands) for visualisation
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from risk_engine.market_data.assets import Asset, Position
from risk_engine.market_data.feeds import estimate_vol_mu, build_covariance_matrix
from risk_engine.risk_models.liquidation import liquidation_price, is_position_liquidated
from risk_engine.risk_models.margin import MarginAccount

_TRADING_DAYS = 252


# ── Single-asset GBM ──────────────────────────────────────────────────────────

def gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T_days: int,
    n_steps: int | None = None,
    n_paths: int = 10_000,
    seed: int | None = None,
) -> np.ndarray:
    """
    Simulate `n_paths` price paths via Geometric Brownian Motion.

    Args:
        S0:      Starting price
        mu:      Annualised drift
        sigma:   Annualised volatility
        T_days:  Simulation horizon in trading days
        n_steps: Number of time steps (defaults to T_days — daily steps)
        n_paths: Number of Monte Carlo paths
        seed:    Optional RNG seed for reproducibility

    Returns:
        np.ndarray of shape (n_paths, n_steps + 1)
    """
    if n_steps is None:
        n_steps = T_days

    rng = np.random.default_rng(seed)
    dt = T_days / (_TRADING_DAYS * n_steps)

    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    Z = rng.standard_normal((n_paths, n_steps))
    log_returns = drift + diffusion * Z

    # Prepend zeros for initial price, cumsum, then exponentiate
    log_price = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
    )
    return S0 * np.exp(log_price)


# ── Correlated multi-asset GBM ────────────────────────────────────────────────

def correlated_gbm_paths(
    tickers: list[str],
    current_prices: dict[str, float],
    T_days: int = 30,
    n_steps: int | None = None,
    n_paths: int = 10_000,
    period: str = "1y",
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Simulate correlated GBM paths for multiple assets using Cholesky decomposition.

    Args:
        tickers:        List of ticker symbols
        current_prices: {ticker: current_price}
        T_days:         Simulation horizon in trading days
        n_steps:        Number of time steps per path (default = T_days)
        n_paths:        Number of simulation paths
        period:         Historical data period for covariance estimation
        seed:           Optional RNG seed

    Returns:
        {ticker: np.ndarray of shape (n_paths, n_steps + 1)}
    """
    if n_steps is None:
        n_steps = T_days

    rng = np.random.default_rng(seed)
    dt = T_days / (_TRADING_DAYS * n_steps)

    # Get annualised mu and sigma per ticker
    mus, sigmas = {}, {}
    for t in tickers:
        mu, sigma = estimate_vol_mu(t, period)
        mus[t] = mu
        sigmas[t] = sigma

    # Annualised covariance matrix → daily covariance
    cov_annual = build_covariance_matrix(tickers, period)
    cov_annual = cov_annual.reindex(index=tickers, columns=tickers).fillna(0)

    # Ensure positive semi-definite
    cov_matrix = cov_annual.values * dt
    cov_matrix += np.eye(len(tickers)) * 1e-10

    try:
        L = np.linalg.cholesky(cov_matrix)
    except np.linalg.LinAlgError:
        # Fallback: eigenvalue correction
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)
        eigvals = np.maximum(eigvals, 1e-10)
        cov_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
        L = np.linalg.cholesky(cov_matrix)

    n = len(tickers)

    # Independent standard normals → correlated via Cholesky
    Z_indep = rng.standard_normal((n_paths, n_steps, n))
    Z_corr = Z_indep @ L.T  # shape (n_paths, n_steps, n)

    paths: dict[str, np.ndarray] = {}
    for i, ticker in enumerate(tickers):
        S0 = current_prices.get(ticker, 100.0)
        mu = mus[ticker]
        drift = (mu - 0.5 * sigmas[ticker] ** 2) * dt
        log_returns = drift + Z_corr[:, :, i]  # shape (n_paths, n_steps)
        log_price = np.concatenate(
            [np.zeros((n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
        )
        paths[ticker] = S0 * np.exp(log_price)

    return paths


# ── Liquidation probability ───────────────────────────────────────────────────

def liquidation_probability(
    paths: np.ndarray,
    liq_price: float,
    direction: str = "LONG",
) -> float:
    """
    Estimate the probability that a position gets liquidated over the simulation.

    Args:
        paths:      (n_paths, n_steps+1) price array
        liq_price:  Price at which liquidation triggers
        direction:  "LONG" or "SHORT"

    Returns:
        Float in [0, 1] — fraction of paths that hit the liquidation level.
    """
    if direction == "LONG":
        hit = paths.min(axis=1) <= liq_price
    else:
        hit = paths.max(axis=1) >= liq_price
    return float(hit.mean())


def position_liquidation_probability(
    position: Position,
    current_price: float,
    T_days: int = 30,
    n_paths: int = 10_000,
    period: str = "1y",
    seed: int | None = None,
) -> float:
    """
    End-to-end: estimate the liquidation probability for a single position.
    """
    liq = liquidation_price(position)
    mu, sigma = estimate_vol_mu(position.asset.ticker, period)
    paths = gbm_paths(
        S0=current_price,
        mu=mu,
        sigma=sigma,
        T_days=T_days,
        n_paths=n_paths,
        seed=seed,
    )
    return liquidation_probability(paths, liq, position.direction)


def portfolio_liquidation_probability(
    account: MarginAccount,
    prices: dict[str, float],
    T_days: int = 30,
    n_paths: int = 10_000,
    period: str = "1y",
    seed: int | None = None,
) -> float:
    """
    Estimate the probability that the overall account gets liquidated
    at any point during the simulation horizon.

    Uses correlated multi-asset GBM paths, then replays each scenario
    against the full account.

    Returns:
        Float in [0, 1].
    """
    if not account.positions:
        return 0.0

    tickers = list({p.asset.ticker for p in account.positions})
    mc_paths = correlated_gbm_paths(
        tickers=tickers,
        current_prices=prices,
        T_days=T_days,
        n_paths=n_paths,
        period=period,
        seed=seed,
    )

    n_steps = mc_paths[tickers[0]].shape[1]
    liquidation_count = 0

    for path_idx in range(n_paths):
        account_blown = False
        for step in range(n_steps):
            step_prices = {t: mc_paths[t][path_idx, step] for t in tickers}
            if account.is_liquidated(step_prices):
                account_blown = True
                break
        if account_blown:
            liquidation_count += 1

    return liquidation_count / n_paths


# ── Fan chart data ────────────────────────────────────────────────────────────

def survival_fan_chart_data(
    paths: np.ndarray,
    percentiles: list[int] = [5, 25, 50, 75, 95],
) -> dict[str, np.ndarray]:
    """
    Compute price percentile bands across all paths at each time step.

    Returns:
        {
            "p5": array of shape (n_steps+1,),
            "p25": ...,
            "p50": ...,
            "p75": ...,
            "p95": ...,
        }
    """
    result = {}
    for p in percentiles:
        result[f"p{p}"] = np.percentile(paths, p, axis=0)
    return result
