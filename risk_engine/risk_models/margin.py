"""
MarginAccount — the core portfolio risk object.

Tracks all open positions, computes equity, margin ratios,
utilisation, and liquidation alert levels.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

from risk_engine.market_data.assets import Position

AlertLevel = Literal["SAFE", "WARNING", "DANGER", "LIQUIDATION"]


@dataclass
class MarginAccount:
    """
    A leveraged trading account holding multiple positions across asset classes.

    Args:
        balance:   Cash balance (unrealised PnL is added to this for equity).
        positions: List of open Position objects.
    """
    balance: float
    positions: list[Position] = field(default_factory=list)

    # ── Derived metrics ──────────────────────────────────────────────────────

    def equity(self, prices: dict[str, float]) -> float:
        """
        Account equity = cash balance + sum of all unrealised PnL.

        Args:
            prices: {ticker: current_price} for all held positions.
        """
        unrealised = sum(
            p.pnl(prices[p.asset.ticker])
            for p in self.positions
            if p.asset.ticker in prices
        )
        return self.balance + unrealised

    def margin_used(self) -> float:
        """
        Total initial margin locked across all open positions.
        = sum(notional / leverage) per position.
        """
        return sum(p.margin_required() for p in self.positions)

    def margin_ratio(self, prices: dict[str, float]) -> float:
        """
        Equity / Margin Used.  Values above 1.0 are healthy.
        Returns inf when no positions are open (no margin in use).
        """
        mu = self.margin_used()
        if mu == 0:
            return float("inf")
        return self.equity(prices) / mu

    def free_margin(self, prices: dict[str, float]) -> float:
        """Equity minus margin currently in use."""
        return self.equity(prices) - self.margin_used()

    def margin_utilization(self, prices: dict[str, float]) -> float:
        """
        Fraction of equity consumed by open positions (0–1+).
        > 1.0 means the account is technically over-leveraged on current equity.
        """
        eq = self.equity(prices)
        if eq <= 0:
            return float("inf")
        return self.margin_used() / eq

    def total_notional(self, prices: dict[str, float]) -> float:
        """Sum of all position values at current prices."""
        return sum(
            p.current_notional(prices[p.asset.ticker])
            for p in self.positions
            if p.asset.ticker in prices
        )

    def effective_leverage(self, prices: dict[str, float]) -> float:
        """
        Portfolio-level effective leverage = total notional / equity.
        """
        eq = self.equity(prices)
        if eq <= 0:
            return float("inf")
        return self.total_notional(prices) / eq

    # ── Liquidation logic ────────────────────────────────────────────────────

    def min_maintenance_margin(self) -> float:
        """
        The strictest maintenance margin ratio across all positions.
        The account is liquidated when margin_ratio drops below this.
        """
        if not self.positions:
            return 0.0
        return max(p.asset.maintenance_margin for p in self.positions)

    def is_margin_call(self, prices: dict[str, float]) -> bool:
        """True when equity drops below total initial margin (margin call zone)."""
        return self.equity(prices) < self.margin_used()

    def is_liquidated(self, prices: dict[str, float]) -> bool:
        """
        True when the account's margin ratio falls below the
        maintenance margin threshold of any individual position.
        """
        mr = self.margin_ratio(prices)
        return mr < self.min_maintenance_margin()

    def alert_level(self, prices: dict[str, float]) -> AlertLevel:
        """
        Human-readable risk level for the dashboard.

          SAFE         margin_ratio > 2.0
          WARNING      1.5 < margin_ratio <= 2.0
          DANGER       maintenance_margin < margin_ratio <= 1.5
          LIQUIDATION  margin_ratio <= maintenance_margin
        """
        if not self.positions:
            return "SAFE"
        mr = self.margin_ratio(prices)
        mm = self.min_maintenance_margin()
        if mr <= mm:
            return "LIQUIDATION"
        if mr <= 1.5:
            return "DANGER"
        if mr <= 2.0:
            return "WARNING"
        return "SAFE"

    # ── Portfolio summary ────────────────────────────────────────────────────

    def summary(self, prices: dict[str, float]) -> dict:
        """Return a flat dict of key risk metrics for display."""
        eq = self.equity(prices)
        mu = self.margin_used()
        mr = self.margin_ratio(prices)
        return {
            "balance":           self.balance,
            "equity":            eq,
            "margin_used":       mu,
            "free_margin":       self.free_margin(prices),
            "margin_ratio":      mr,
            "margin_utilization": self.margin_utilization(prices),
            "effective_leverage": self.effective_leverage(prices),
            "total_notional":    self.total_notional(prices),
            "unrealised_pnl":    eq - self.balance,
            "alert_level":       self.alert_level(prices),
            "n_positions":       len(self.positions),
        }

    # ── Position management ──────────────────────────────────────────────────

    def add_position(self, position: Position) -> None:
        """Add an open position to the account."""
        self.positions.append(position)

    def remove_position(self, label: str) -> None:
        """Remove the first position matching the given label."""
        self.positions = [p for p in self.positions if p.label != label]

    def __repr__(self) -> str:
        return (
            f"MarginAccount(balance={self.balance:,.2f}, "
            f"positions={len(self.positions)})"
        )
