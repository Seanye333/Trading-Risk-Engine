"""
Position sizing engine.

Implements three strategies:
  1. Kelly Criterion   — theoretically optimal bet size
  2. Fixed Fractional  — risk a fixed % of balance per trade
  3. MC-Safe Sizing    — binary-search to find max size with < target liquidation prob

Also exposes a helper that computes liq probability vs size curve
for the dashboard chart.
"""

from __future__ import annotations
import numpy as np

from risk_engine.market_data.assets import Asset, Position
from risk_engine.market_data.feeds import estimate_vol_mu
from risk_engine.risk_models.liquidation import liquidation_price
from risk_engine.simulation.monte_carlo import gbm_paths, liquidation_probability


# ── 1. Kelly Criterion ────────────────────────────────────────────────────────

def kelly_fraction(win_rate: float, win_loss_ratio: float) -> float:
    """
    Full Kelly fraction of capital to bet.

    f* = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio

    Args:
        win_rate:       Probability of a winning trade (0 < p < 1)
        win_loss_ratio: Average win / average loss (e.g. 2.0 = 2:1 R/R)

    Returns:
        Fraction of capital (0–1). Negative means edge is negative — don't trade.
    """
    if win_loss_ratio <= 0 or not (0 < win_rate < 1):
        return 0.0
    return (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio


def kelly_position_size(
    balance: float,
    win_rate: float,
    win_loss_ratio: float,
    entry_price: float,
    leverage: float = 1.0,
    fraction: float = 0.5,   # half-Kelly by default (safer)
) -> float:
    """
    Kelly-optimal number of units to buy.

    Args:
        balance:        Account balance ($)
        win_rate:       Win probability
        win_loss_ratio: Avg win / avg loss
        entry_price:    Asset entry price
        leverage:       Leverage multiplier (applied to capital)
        fraction:       Kelly fraction scaling (0.5 = half-Kelly)

    Returns:
        Number of units.
    """
    f = kelly_fraction(win_rate, win_loss_ratio)
    f = max(0.0, f) * fraction
    capital_to_deploy = balance * f * leverage
    if entry_price <= 0:
        return 0.0
    return capital_to_deploy / entry_price


# ── 2. Fixed Fractional ───────────────────────────────────────────────────────

def fixed_fractional_size(
    balance: float,
    risk_pct: float,
    stop_loss_pct: float,
    entry_price: float,
    leverage: float = 1.0,
) -> float:
    """
    Risk a fixed percentage of balance per trade, defined by a stop-loss.

    Risk Amount = balance × risk_pct
    Units       = Risk Amount / (entry_price × stop_loss_pct)

    Args:
        balance:       Account balance ($)
        risk_pct:      Fraction of balance to risk (e.g. 0.02 = 2%)
        stop_loss_pct: Distance from entry to stop-loss (e.g. 0.05 = 5%)
        entry_price:   Asset price at entry
        leverage:      Leverage multiplier (increases position, not risk cap)

    Returns:
        Number of units.
    """
    if stop_loss_pct <= 0 or entry_price <= 0:
        return 0.0
    risk_amount = balance * risk_pct
    units = risk_amount / (entry_price * stop_loss_pct)
    return units * leverage


# ── 3. Monte Carlo Safe Position Sizing ──────────────────────────────────────

def mc_safe_position_size(
    balance: float,
    asset: Asset,
    entry_price: float,
    leverage: float,
    target_liq_prob: float = 0.01,
    T_days: int = 30,
    n_paths: int = 5_000,
    period: str = "1y",
    direction: str = "LONG",
    seed: int | None = None,
) -> float:
    """
    Find the largest position (in notional $) such that the liquidation
    probability over `T_days` stays below `target_liq_prob`.

    Uses binary search between 0 and balance × leverage.

    Returns:
        Maximum safe notional value ($). Divide by entry_price for units.
    """
    mu, sigma = estimate_vol_mu(asset.ticker, period)

    def liq_prob_for_notional(notional: float) -> float:
        size = notional / entry_price
        pos = Position(
            asset=asset,
            entry_price=entry_price,
            size=size,
            leverage=leverage,
            direction=direction,
        )
        liq = liquidation_price(pos)
        paths = gbm_paths(
            S0=entry_price,
            mu=mu,
            sigma=sigma,
            T_days=T_days,
            n_paths=n_paths,
            seed=seed,
        )
        return liquidation_probability(paths, liq, direction)

    # Quick sanity check: even smallest size (1% of equity) might be fine
    low = balance * 0.001
    high = balance * leverage  # max possible notional at this leverage

    # If even the maximum size is safe, return it
    if liq_prob_for_notional(high) <= target_liq_prob:
        return high

    # If even the minimum size is too risky, return 0
    if liq_prob_for_notional(low) > target_liq_prob:
        return 0.0

    # Binary search
    for _ in range(20):
        mid = (low + high) / 2.0
        prob = liq_prob_for_notional(mid)
        if prob <= target_liq_prob:
            low = mid
        else:
            high = mid

    return low


def max_leverage_for_risk(
    balance: float,
    asset: Asset,
    entry_price: float,
    position_size: float,
    target_liq_prob: float = 0.01,
    T_days: int = 30,
    n_paths: int = 5_000,
    period: str = "1y",
    direction: str = "LONG",
    seed: int | None = None,
) -> float:
    """
    Find the maximum leverage such that liq probability < target_liq_prob
    for a given position size (in units).

    Binary search between 1x and asset.max_leverage.
    """
    mu, sigma = estimate_vol_mu(asset.ticker, period)

    def liq_prob_for_leverage(lev: float) -> float:
        pos = Position(
            asset=asset,
            entry_price=entry_price,
            size=position_size,
            leverage=lev,
            direction=direction,
        )
        liq = liquidation_price(pos)
        paths = gbm_paths(
            S0=entry_price,
            mu=mu,
            sigma=sigma,
            T_days=T_days,
            n_paths=n_paths,
            seed=seed,
        )
        return liquidation_probability(paths, liq, direction)

    low, high = 1.0, asset.max_leverage

    if liq_prob_for_leverage(low) > target_liq_prob:
        return 0.0
    if liq_prob_for_leverage(high) <= target_liq_prob:
        return high

    for _ in range(20):
        mid = (low + high) / 2.0
        if liq_prob_for_leverage(mid) <= target_liq_prob:
            low = mid
        else:
            high = mid

    return low


# ── Liq prob vs size curve (for dashboard) ────────────────────────────────────

def liq_prob_curve(
    asset: Asset,
    entry_price: float,
    leverage: float,
    balance: float,
    n_points: int = 20,
    T_days: int = 30,
    n_paths: int = 3_000,
    period: str = "1y",
    direction: str = "LONG",
    seed: int | None = None,
) -> tuple[list[float], list[float]]:
    """
    Compute liquidation probability for a range of position sizes.

    Returns (sizes_notional, probs) — suitable for a risk chart.
    """
    mu, sigma = estimate_vol_mu(asset.ticker, period)
    max_notional = balance * leverage
    notionals = np.linspace(max_notional * 0.05, max_notional, n_points)
    probs = []

    # Pre-generate one set of paths to share across all sizes
    paths = gbm_paths(
        S0=entry_price,
        mu=mu,
        sigma=sigma,
        T_days=T_days,
        n_paths=n_paths,
        seed=seed,
    )

    for notional in notionals:
        size = notional / entry_price
        pos = Position(
            asset=asset,
            entry_price=entry_price,
            size=size,
            leverage=leverage,
            direction=direction,
        )
        liq = liquidation_price(pos)
        prob = liquidation_probability(paths, liq, direction)
        probs.append(prob * 100)  # convert to %

    return notionals.tolist(), probs
