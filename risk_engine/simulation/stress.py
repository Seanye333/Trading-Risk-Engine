"""
Stress testing engine.

Applies historical crash scenarios (and custom shocks) to a portfolio
and returns equity impact, liquidated positions, and PnL tables.
"""

from __future__ import annotations
import pandas as pd

from risk_engine.risk_models.margin import MarginAccount
from risk_engine.risk_models.liquidation import cascade_by_asset_class

# ── Historical scenario library ───────────────────────────────────────────────
# Shocks are expressed as fractions of current price (negative = price drop).
# Each scenario specifies a shock per asset class.
# FOREX shocks are smaller (flight-to-safety / reserve currency effects).

SCENARIOS: dict[str, dict[str, float]] = {
    "1987 Black Monday": {
        "STOCK":     -0.23,
        "CRYPTO":    -0.10,  # crypto didn't exist; proxy for risk-off
        "FOREX":     -0.03,
        "COMMODITY": -0.08,
    },
    "Dot-Com Crash 2000": {
        "STOCK":     -0.40,
        "CRYPTO":    -0.15,
        "FOREX":     -0.05,
        "COMMODITY": -0.05,
    },
    "GFC 2008": {
        "STOCK":     -0.50,
        "CRYPTO":    -0.20,
        "FOREX":     -0.10,
        "COMMODITY": -0.35,
    },
    "COVID Crash 2020": {
        "STOCK":     -0.35,
        "CRYPTO":    -0.50,
        "FOREX":     -0.08,
        "COMMODITY": -0.30,
    },
    "Crypto Winter 2022": {
        "STOCK":     -0.20,
        "CRYPTO":    -0.75,
        "FOREX":     -0.03,
        "COMMODITY": -0.15,
    },
    "Flash Crash": {
        "STOCK":     -0.10,
        "CRYPTO":    -0.20,
        "FOREX":     -0.05,
        "COMMODITY": -0.05,
    },
    "Rate Shock (+300bps)": {
        "STOCK":     -0.25,
        "CRYPTO":    -0.40,
        "FOREX":      0.05,   # USD strengthens; other pairs fall
        "COMMODITY": -0.10,
    },
    "Oil Price Collapse": {
        "STOCK":     -0.10,
        "CRYPTO":    -0.05,
        "FOREX":     -0.03,
        "COMMODITY": -0.60,
    },
}


def apply_scenario(
    account: MarginAccount,
    prices: dict[str, float],
    scenario_name: str,
    custom_shocks: dict[str, float] | None = None,
) -> dict:
    """
    Apply a named stress scenario to the portfolio.

    Args:
        account:        The MarginAccount
        prices:         Current market prices {ticker: price}
        scenario_name:  Key in SCENARIOS dict (or "Custom" for custom_shocks)
        custom_shocks:  Used when scenario_name == "Custom" or to override

    Returns dict with:
        scenario:             scenario name
        shocked_prices:       new prices after shock
        equity_before:        account equity before shock
        equity_after:         account equity after shock
        pnl_impact:           equity change (negative = loss)
        pnl_impact_pct:       PnL as % of equity_before
        liquidated_positions: list of Position objects
        n_liquidated:         count of liquidated positions
        account_liquidated:   bool
    """
    if scenario_name == "Custom" and custom_shocks is not None:
        shocks = custom_shocks
    else:
        shocks = SCENARIOS.get(scenario_name, {})

    result = cascade_by_asset_class(account, prices, shocks)

    eq_before = result["equity_before"]
    eq_after = result["equity_after"]
    pnl_pct = (eq_after - eq_before) / eq_before if eq_before != 0 else 0.0

    return {
        "scenario":             scenario_name,
        "shocks":               shocks,
        "shocked_prices":       result["shocked_prices"],
        "equity_before":        eq_before,
        "equity_after":         eq_after,
        "pnl_impact":           result["pnl_impact"],
        "pnl_impact_pct":       pnl_pct * 100,
        "liquidated_positions": result["liquidated_positions"],
        "n_liquidated":         len(result["liquidated_positions"]),
        "account_liquidated":   result["account_liquidated"],
    }


def stress_test_all(
    account: MarginAccount,
    prices: dict[str, float],
    extra_scenarios: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """
    Run every scenario in the library (plus any extras) against the portfolio.

    Returns a DataFrame with one row per scenario:
        scenario, equity_before, equity_after, pnl_impact, pnl_impact_pct,
        n_liquidated, account_liquidated
    """
    all_scenarios = dict(SCENARIOS)
    if extra_scenarios:
        all_scenarios.update(extra_scenarios)

    rows = []
    for name in all_scenarios:
        r = apply_scenario(account, prices, name)
        rows.append({
            "Scenario":           r["scenario"],
            "Equity Before ($)":  r["equity_before"],
            "Equity After ($)":   r["equity_after"],
            "PnL Impact ($)":     r["pnl_impact"],
            "PnL Impact (%)":     r["pnl_impact_pct"],
            "Positions Liquidated": r["n_liquidated"],
            "Account Blown Up":   r["account_liquidated"],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("PnL Impact ($)").reset_index(drop=True)
    return df
