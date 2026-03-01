"""
Asset and Position dataclasses for the multi-asset risk engine.

Supports: STOCK, CRYPTO, FOREX, COMMODITY
Each asset class has default margin rules and max leverage.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class AssetClass(Enum):
    STOCK = "STOCK"
    CRYPTO = "CRYPTO"
    FOREX = "FOREX"
    COMMODITY = "COMMODITY"


# Default margin parameters per asset class
_CLASS_DEFAULTS: dict[AssetClass, dict] = {
    AssetClass.STOCK:     {"initial_margin": 0.50, "maintenance_margin": 0.25, "max_leverage": 4},
    AssetClass.CRYPTO:    {"initial_margin": 0.10, "maintenance_margin": 0.05, "max_leverage": 20},
    AssetClass.FOREX:     {"initial_margin": 0.02, "maintenance_margin": 0.01, "max_leverage": 50},
    AssetClass.COMMODITY: {"initial_margin": 0.10, "maintenance_margin": 0.05, "max_leverage": 10},
}


@dataclass
class Asset:
    """
    Represents a tradable instrument with its margin rules.

    Attributes:
        ticker:              Exchange ticker symbol (e.g. "BTC-USD", "AAPL")
        asset_class:         One of STOCK, CRYPTO, FOREX, COMMODITY
        initial_margin:      Fraction of notional required to open (e.g. 0.10 = 10%)
        maintenance_margin:  Fraction below which liquidation is triggered (e.g. 0.05 = 5%)
        max_leverage:        Maximum allowed leverage multiplier
        name:                Human-readable name (optional)
    """
    ticker: str
    asset_class: AssetClass
    initial_margin: float = None
    maintenance_margin: float = None
    max_leverage: float = None
    name: str = ""

    def __post_init__(self):
        defaults = _CLASS_DEFAULTS[self.asset_class]
        if self.initial_margin is None:
            self.initial_margin = defaults["initial_margin"]
        if self.maintenance_margin is None:
            self.maintenance_margin = defaults["maintenance_margin"]
        if self.max_leverage is None:
            self.max_leverage = defaults["max_leverage"]
        if not self.name:
            self.name = self.ticker

    @classmethod
    def stock(cls, ticker: str, name: str = "") -> Asset:
        return cls(ticker=ticker, asset_class=AssetClass.STOCK, name=name or ticker)

    @classmethod
    def crypto(cls, ticker: str, name: str = "") -> Asset:
        return cls(ticker=ticker, asset_class=AssetClass.CRYPTO, name=name or ticker)

    @classmethod
    def forex(cls, ticker: str, name: str = "") -> Asset:
        return cls(ticker=ticker, asset_class=AssetClass.FOREX, name=name or ticker)

    @classmethod
    def commodity(cls, ticker: str, name: str = "") -> Asset:
        return cls(ticker=ticker, asset_class=AssetClass.COMMODITY, name=name or ticker)


Direction = Literal["LONG", "SHORT"]


@dataclass
class Position:
    """
    A single open leveraged position.

    Attributes:
        asset:         The underlying Asset
        entry_price:   Price at which the position was opened
        size:          Number of units held (contracts, shares, coins, etc.)
        leverage:      Leverage multiplier applied (e.g. 10 = 10x)
        direction:     "LONG" or "SHORT"
        label:         Optional human-readable label
    """
    asset: Asset
    entry_price: float
    size: float
    leverage: float
    direction: Direction = "LONG"
    label: str = ""

    def __post_init__(self):
        if self.leverage <= 0:
            raise ValueError("Leverage must be > 0")
        if self.leverage > self.asset.max_leverage:
            raise ValueError(
                f"Leverage {self.leverage}x exceeds max {self.asset.max_leverage}x for {self.asset.ticker}"
            )
        if not self.label:
            self.label = f"{self.asset.ticker} {self.direction}"

    def notional(self) -> float:
        """Full position value at entry (size × entry_price)."""
        return self.size * self.entry_price

    def margin_required(self) -> float:
        """Initial margin locked up to open this position."""
        return self.notional() / self.leverage

    def pnl(self, current_price: float) -> float:
        """Unrealized profit/loss at current_price."""
        price_change = current_price - self.entry_price
        if self.direction == "SHORT":
            price_change = -price_change
        return price_change * self.size

    def return_pct(self, current_price: float) -> float:
        """PnL as a percentage of margin required (leveraged return)."""
        mr = self.margin_required()
        if mr == 0:
            return 0.0
        return self.pnl(current_price) / mr

    def current_notional(self, current_price: float) -> float:
        """Position value at current market price."""
        return self.size * current_price

    def __repr__(self) -> str:
        return (
            f"Position({self.label}, entry={self.entry_price:.4f}, "
            f"size={self.size}, {self.leverage}x {self.direction})"
        )


# ── Preset assets for demo / testing ────────────────────────────────────────
PRESET_ASSETS: dict[str, Asset] = {
    "BTC-USD":  Asset.crypto("BTC-USD", "Bitcoin"),
    "ETH-USD":  Asset.crypto("ETH-USD", "Ethereum"),
    "AAPL":     Asset.stock("AAPL", "Apple"),
    "SPY":      Asset.stock("SPY", "S&P 500 ETF"),
    "EURUSD=X": Asset.forex("EURUSD=X", "EUR/USD"),
    "GC=F":     Asset.commodity("GC=F", "Gold Futures"),
    "CL=F":     Asset.commodity("CL=F", "Crude Oil Futures"),
}
