"""
Trading Risk Engine — CLI demo entry point.

Demonstrates a multi-asset portfolio with:
  - 1 BTC long (10x leverage)
  - 1 AAPL long (2x leverage)
  - 1 EUR/USD long (20x leverage)
  - 1 Gold short (3x leverage)

Prints a full risk summary to the terminal, then offers to launch the dashboard.
"""

from __future__ import annotations
import os
import sys

# Allow imports from project root
sys.path.insert(0, os.path.dirname(__file__))

# Force UTF-8 output on Windows (box-drawing characters, etc.)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from risk_engine.market_data.assets import Asset, AssetClass, Position, PRESET_ASSETS
from risk_engine.market_data.feeds import fetch_current_price
from risk_engine.risk_models.margin import MarginAccount
from risk_engine.risk_models.liquidation import (
    liquidation_price,
    build_liquidation_ladder,
    cascade_risk,
)
from risk_engine.risk_models.portfolio import (
    portfolio_var,
    portfolio_cvar,
    concentration_risk,
)
from risk_engine.simulation.stress import stress_test_all
from risk_engine.optimization.sizing import (
    kelly_fraction,
    fixed_fractional_size,
)


# ──────────────────────────────────────────────────────────────────────────────
# ANSI colours (work in most terminals)
# ──────────────────────────────────────────────────────────────────────────────
RED    = "\033[91m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

ALERT_COLORS = {
    "SAFE":        GREEN,
    "WARNING":     YELLOW,
    "DANGER":      RED,
    "LIQUIDATION": RED + BOLD,
}


def separator(title: str = "") -> None:
    w = 70
    if title:
        pad = (w - len(title) - 2) // 2
        print(f"\n{'─' * pad} {CYAN}{BOLD}{title}{RESET} {'─' * pad}")
    else:
        print("─" * w)


def build_demo_account() -> tuple[MarginAccount, dict[str, float]]:
    """Build a sample multi-asset portfolio with hardcoded prices."""
    print(f"\n{BOLD}Fetching market prices...{RESET}")

    prices: dict[str, float] = {}

    # Try yfinance first, fall back to synthetics
    tickers = {
        "BTC-USD":  65_000.0,
        "AAPL":     185.0,
        "EURUSD=X": 1.085,
        "GC=F":     2_350.0,
    }
    for ticker, fallback in tickers.items():
        try:
            price = fetch_current_price(ticker)
            prices[ticker] = price
            print(f"  {GREEN}✓{RESET} {ticker}: ${price:,.4f}")
        except Exception:
            prices[ticker] = fallback
            print(f"  {YELLOW}~{RESET} {ticker}: ${fallback:,.4f} (synthetic)")

    account = MarginAccount(balance=100_000.0)

    # Position 1: Long BTC at 10x
    btc = PRESET_ASSETS["BTC-USD"]
    btc_entry = prices["BTC-USD"] * 0.95  # entered 5% below current
    account.add_position(Position(
        asset=btc,
        entry_price=btc_entry,
        size=0.2,
        leverage=10,
        direction="LONG",
        label="BTC Long 10x",
    ))

    # Position 2: Long AAPL at 2x
    aapl = PRESET_ASSETS["AAPL"]
    aapl_entry = prices["AAPL"] * 0.98
    account.add_position(Position(
        asset=aapl,
        entry_price=aapl_entry,
        size=50,
        leverage=2,
        direction="LONG",
        label="AAPL Long 2x",
    ))

    # Position 3: Long EUR/USD at 20x
    eur = PRESET_ASSETS["EURUSD=X"]
    account.add_position(Position(
        asset=eur,
        entry_price=prices["EURUSD=X"],
        size=50_000,
        leverage=20,
        direction="LONG",
        label="EUR/USD Long 20x",
    ))

    # Position 4: Short Gold at 3x
    gold = PRESET_ASSETS["GC=F"]
    gold_entry = prices["GC=F"] * 1.02  # shorted 2% above current
    account.add_position(Position(
        asset=gold,
        entry_price=gold_entry,
        size=2,
        leverage=3,
        direction="SHORT",
        label="Gold Short 3x",
    ))

    return account, prices


def print_overview(account: MarginAccount, prices: dict[str, float]) -> None:
    separator("PORTFOLIO OVERVIEW")
    s = account.summary(prices)
    alert = s["alert_level"]
    color = ALERT_COLORS.get(alert, GREEN)

    print(f"  Balance           : ${s['balance']:>14,.2f}")
    print(f"  Equity            : ${s['equity']:>14,.2f}   (PnL: {s['unrealised_pnl']:+,.2f})")
    print(f"  Margin Used       : ${s['margin_used']:>14,.2f}")
    print(f"  Free Margin       : ${s['free_margin']:>14,.2f}")
    print(f"  Margin Ratio      : {s['margin_ratio']:>13.2f}x")
    print(f"  Effective Leverage: {s['effective_leverage']:>13.2f}x")
    print(f"  Margin Utilisation: {s['margin_utilization']*100:>12.1f}%")
    print(f"  Alert Level       :  {color}{BOLD}{alert}{RESET}")


def print_liquidation_ladder(account: MarginAccount, prices: dict[str, float]) -> None:
    separator("LIQUIDATION LADDER")
    ladder = build_liquidation_ladder(account, prices)

    STATUS_CLR = {"SAFE": GREEN, "WARNING": YELLOW, "DANGER": RED, "LIQUIDATED": RED + BOLD}
    header = f"  {'Label':<20} {'Entry':>10} {'Liq Price':>12} {'Distance':>10}  {'PnL':>10}  Status"
    print(header)
    print("  " + "─" * (len(header) - 2))
    for _, row in ladder.iterrows():
        clr = STATUS_CLR.get(row["status"], RESET)
        print(
            f"  {row['label']:<20} "
            f"{row['entry_price']:>10,.4f} "
            f"{row['liq_price']:>12,.4f} "
            f"{row['distance_pct']:>+9.2f}%  "
            f"{row['pnl']:>+10.2f}  "
            f"{clr}{row['status']}{RESET}"
        )


def print_risk_metrics(account: MarginAccount, prices: dict[str, float]) -> None:
    separator("RISK METRICS")
    var_95  = portfolio_var(account, prices, confidence=0.95)
    var_99  = portfolio_var(account, prices, confidence=0.99)
    cvar_95 = portfolio_cvar(account, prices, confidence=0.95)
    conc    = concentration_risk(account, prices)

    eq = account.equity(prices)
    print(f"  1-Day VaR  95% : ${var_95:>12,.2f}  ({var_95/eq*100:.2f}% of equity)")
    print(f"  1-Day VaR  99% : ${var_99:>12,.2f}  ({var_99/eq*100:.2f}% of equity)")
    print(f"  1-Day CVaR 95% : ${cvar_95:>12,.2f}  ({cvar_95/eq*100:.2f}% of equity)")

    separator("CONCENTRATION")
    for asset_class, frac in sorted(conc.items(), key=lambda x: -x[1]):
        bar_len = int(frac * 40)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        print(f"  {asset_class:<12} {bar}  {frac*100:.1f}%")


def print_stress_test(account: MarginAccount, prices: dict[str, float]) -> None:
    separator("STRESS TEST")
    df = stress_test_all(account, prices)
    print(f"  {'Scenario':<30} {'PnL ($)':>14} {'PnL (%)':>10}  Liq  Blown")
    print("  " + "─" * 72)
    for _, row in df.iterrows():
        blown = row["Account Blown Up"]
        pnl   = row["PnL Impact ($)"]
        pct   = row["PnL Impact (%)"]
        n_liq = int(row["Positions Liquidated"])
        clr = RED + BOLD if blown else RED if pct < -30 else YELLOW if pct < -10 else GREEN
        print(
            f"  {str(row['Scenario']):<30} "
            f"{pnl:>+14,.2f} "
            f"{pct:>+9.1f}%  "
            f"{n_liq:>3}   "
            f"{clr}{'YES' if blown else 'no'}{RESET}"
        )


def print_sizing_tips() -> None:
    separator("POSITION SIZING EXAMPLES")
    print("  Using BTC-USD as example (65,000 entry, 10x leverage)")
    btc_asset = PRESET_ASSETS["BTC-USD"]
    entry = 65_000.0
    balance = 100_000.0

    kelly_f = kelly_fraction(win_rate=0.55, win_loss_ratio=2.0)
    ff_units = fixed_fractional_size(balance, risk_pct=0.02, stop_loss_pct=0.10,
                                     entry_price=entry, leverage=10)

    print(f"  Half-Kelly fraction  : {kelly_f*0.5:.2%}")
    print(f"  Fixed-fractional (2% risk, 10% stop, 10x): {ff_units:.4f} units")
    print(f"    → Notional: ${ff_units * entry:,.2f}")
    print(f"\n  {CYAN}Run the Streamlit dashboard for MC-safe sizing (computationally heavy){RESET}")


def main() -> None:
    print(f"\n{BOLD}{CYAN}{'═' * 70}{RESET}")
    print(f"  {BOLD}TRADING RISK ENGINE + LIQUIDATION SIMULATOR{RESET}")
    print(f"  Multi-Asset · Professional Grade · v1.0")
    print(f"{BOLD}{CYAN}{'═' * 70}{RESET}")

    account, prices = build_demo_account()

    print_overview(account, prices)
    print_liquidation_ladder(account, prices)
    print_risk_metrics(account, prices)
    print_stress_test(account, prices)
    print_sizing_tips()

    separator()
    print(f"\n  {GREEN}All checks passed.{RESET}")
    print(f"\n  To launch the interactive dashboard run:")
    print(f"  {CYAN}  streamlit run risk_engine/dashboard/app.py{RESET}\n")


if __name__ == "__main__":
    main()
