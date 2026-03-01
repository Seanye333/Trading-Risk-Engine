"""
Liquidation engine.

Computes per-position liquidation prices, distance-to-liquidation,
cascade risk analysis, and a full liquidation ladder.
"""

from __future__ import annotations
import pandas as pd

from risk_engine.market_data.assets import Position
from risk_engine.risk_models.margin import MarginAccount


# ── Per-position liquidation price ───────────────────────────────────────────

def liquidation_price(position: Position) -> float:
    """
    Compute the exact price at which a position gets liquidated.

    Formula:
      LONG:  entry × (1 - (IM - MM) / leverage)
      SHORT: entry × (1 + (IM - MM) / leverage)

    where IM = initial_margin, MM = maintenance_margin (as fractions).
    """
    im = position.asset.initial_margin
    mm = position.asset.maintenance_margin
    lev = position.leverage
    entry = position.entry_price

    margin_buffer = (im - mm) / lev
    if position.direction == "LONG":
        return entry * (1.0 - margin_buffer)
    else:
        return entry * (1.0 + margin_buffer)


def distance_to_liquidation(position: Position, current_price: float) -> float:
    """
    Percentage price move from current_price to the liquidation price.

    Positive  → price must fall this much to liquidate a LONG
                 (or rise this much to liquidate a SHORT).
    Negative  → position is already beyond liquidation threshold.
    """
    liq = liquidation_price(position)
    if position.direction == "LONG":
        return (current_price - liq) / current_price
    else:
        return (liq - current_price) / current_price


def is_position_liquidated(position: Position, current_price: float) -> bool:
    """Return True if current_price has breached the liquidation threshold."""
    liq = liquidation_price(position)
    if position.direction == "LONG":
        return current_price <= liq
    else:
        return current_price >= liq


# ── Liquidation ladder ────────────────────────────────────────────────────────

def build_liquidation_ladder(
    account: MarginAccount, prices: dict[str, float]
) -> pd.DataFrame:
    """
    Build a table summarising every position's liquidation metrics.

    Columns:
        label, ticker, asset_class, direction, leverage,
        entry_price, current_price, liq_price,
        distance_pct, notional, margin_required, pnl, status
    """
    rows = []
    for p in account.positions:
        ticker = p.asset.ticker
        current = prices.get(ticker, p.entry_price)
        liq = liquidation_price(p)
        dist = distance_to_liquidation(p, current)
        rows.append({
            "label":          p.label,
            "ticker":         ticker,
            "asset_class":    p.asset.asset_class.value,
            "direction":      p.direction,
            "leverage":       p.leverage,
            "entry_price":    p.entry_price,
            "current_price":  current,
            "liq_price":      liq,
            "distance_pct":   dist * 100,
            "notional":       p.current_notional(current),
            "margin_required": p.margin_required(),
            "pnl":            p.pnl(current),
            "status":         "LIQUIDATED" if dist < 0 else (
                              "DANGER" if dist < 0.05 else (
                              "WARNING" if dist < 0.15 else "SAFE")),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("distance_pct").reset_index(drop=True)
    return df


# ── Cascade / shock analysis ──────────────────────────────────────────────────

def cascade_risk(
    account: MarginAccount,
    prices: dict[str, float],
    shock_pct: float,
) -> dict:
    """
    Simulate a uniform price shock of `shock_pct` (e.g. 0.20 = 20% drop)
    across all positions and return the cascade impact.

    The shock direction is:
      - Adverse for LONG  → prices fall by shock_pct
      - Adverse for SHORT → prices rise by shock_pct

    Returns a dict with:
        shocked_prices:        new price dict after shock
        equity_before:         account equity before shock
        equity_after:          account equity after shock
        pnl_impact:            change in equity
        liquidated_positions:  list of Position objects liquidated
        surviving_positions:   list of Position objects that survive
        account_liquidated:    bool — is the whole account blown up?
    """
    shocked_prices: dict[str, float] = {}
    for ticker, price in prices.items():
        shocked_prices[ticker] = price * (1.0 - shock_pct)

    eq_before = account.equity(prices)
    eq_after = account.equity(shocked_prices)

    liquidated = []
    surviving = []
    for p in account.positions:
        sp = shocked_prices.get(p.asset.ticker, p.entry_price)
        if is_position_liquidated(p, sp):
            liquidated.append(p)
        else:
            surviving.append(p)

    return {
        "shocked_prices":       shocked_prices,
        "equity_before":        eq_before,
        "equity_after":         eq_after,
        "pnl_impact":           eq_after - eq_before,
        "liquidated_positions": liquidated,
        "surviving_positions":  surviving,
        "account_liquidated":   account.is_liquidated(shocked_prices),
    }


def cascade_by_asset_class(
    account: MarginAccount,
    prices: dict[str, float],
    shocks: dict[str, float],
) -> dict:
    """
    Apply different shocks per asset class (e.g. from a stress scenario).

    Args:
        shocks: {"STOCK": -0.35, "CRYPTO": -0.50, ...}
    """
    from risk_engine.market_data.assets import AssetClass

    shocked_prices: dict[str, float] = dict(prices)
    for p in account.positions:
        ticker = p.asset.ticker
        ac = p.asset.asset_class.value
        shock = shocks.get(ac, 0.0)
        if ticker in shocked_prices:
            shocked_prices[ticker] = prices[ticker] * (1.0 + shock)

    eq_before = account.equity(prices)
    eq_after = account.equity(shocked_prices)

    liquidated = []
    surviving = []
    for p in account.positions:
        sp = shocked_prices.get(p.asset.ticker, p.entry_price)
        if is_position_liquidated(p, sp):
            liquidated.append(p)
        else:
            surviving.append(p)

    return {
        "shocked_prices":       shocked_prices,
        "equity_before":        eq_before,
        "equity_after":         eq_after,
        "pnl_impact":           eq_after - eq_before,
        "liquidated_positions": liquidated,
        "surviving_positions":  surviving,
        "account_liquidated":   account.is_liquidated(shocked_prices),
    }
