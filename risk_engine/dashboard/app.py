"""
Trading Risk Engine — Streamlit Dashboard
==========================================

6 panels:
  1. Portfolio Overview    — equity, margin ratio, alert level, allocation pie
  2. Liquidation Ladder    — per-position liq prices + distance bar chart
  3. Monte Carlo           — fan chart + liquidation probability for a position
  4. Stress Test           — historical crash scenarios table
  5. Position Sizer        — Kelly / fixed-fractional / MC-safe size + risk curve
  6. Risk Analytics        — correlation heatmap, VaR/CVaR, concentration donut

Run with:  streamlit run risk_engine/dashboard/app.py
"""

from __future__ import annotations
import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from risk_engine.market_data.assets import Asset, AssetClass, Position, PRESET_ASSETS
from risk_engine.market_data.feeds import fetch_current_price
from risk_engine.risk_models.margin import MarginAccount
from risk_engine.risk_models.liquidation import (
    liquidation_price,
    build_liquidation_ladder,
    distance_to_liquidation,
)
from risk_engine.risk_models.portfolio import (
    correlation_matrix,
    portfolio_var,
    portfolio_cvar,
    concentration_risk,
    portfolio_beta,
)
from risk_engine.simulation.monte_carlo import (
    gbm_paths,
    liquidation_probability,
    survival_fan_chart_data,
)
from risk_engine.simulation.stress import stress_test_all, SCENARIOS
from risk_engine.optimization.sizing import (
    kelly_position_size,
    fixed_fractional_size,
    mc_safe_position_size,
    liq_prob_curve,
    kelly_fraction,
)
from risk_engine.market_data.feeds import estimate_vol_mu

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trading Risk Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Colour helpers
# ─────────────────────────────────────────────────────────────────────────────
ALERT_COLORS = {
    "SAFE":        "#00c853",
    "WARNING":     "#ffd600",
    "DANGER":      "#ff6d00",
    "LIQUIDATION": "#d50000",
}

STATUS_COLORS = {
    "SAFE":       "#00c853",
    "WARNING":    "#ffd600",
    "DANGER":     "#ff6d00",
    "LIQUIDATED": "#d50000",
}


def _color_status(val: str) -> str:
    color = STATUS_COLORS.get(str(val), "#ffffff")
    return f"background-color: {color}30; color: {color}; font-weight: bold"


def _color_pnl(val: float) -> str:
    if val > 0:
        return "color: #00c853"
    if val < 0:
        return "color: #d50000"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Session state — persistent portfolio
# ─────────────────────────────────────────────────────────────────────────────
if "account" not in st.session_state:
    st.session_state.account = MarginAccount(balance=100_000.0)

if "prices" not in st.session_state:
    st.session_state.prices: dict[str, float] = {}

account: MarginAccount = st.session_state.account


def _refresh_prices():
    """Re-fetch current prices for all held positions."""
    for p in account.positions:
        t = p.asset.ticker
        if t not in st.session_state.prices:
            with st.spinner(f"Fetching {t}..."):
                st.session_state.prices[t] = fetch_current_price(t)


_refresh_prices()
prices = st.session_state.prices


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — account controls + add position
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 Risk Engine")
    st.divider()

    # Account balance
    new_balance = st.number_input(
        "Account Balance ($)",
        min_value=1_000.0,
        max_value=100_000_000.0,
        value=float(account.balance),
        step=1_000.0,
        format="%.2f",
    )
    if new_balance != account.balance:
        account.balance = new_balance

    st.divider()
    st.subheader("Add Position")

    # Asset class
    ac_choice = st.selectbox(
        "Asset Class",
        options=["CRYPTO", "STOCK", "FOREX", "COMMODITY"],
    )

    # Preset ticker or custom
    preset_by_class = {
        "CRYPTO":    ["BTC-USD", "ETH-USD"],
        "STOCK":     ["AAPL", "SPY"],
        "FOREX":     ["EURUSD=X"],
        "COMMODITY": ["GC=F", "CL=F"],
    }
    presets = preset_by_class.get(ac_choice, [])
    ticker_options = presets + ["Custom..."]
    selected_ticker = st.selectbox("Ticker", ticker_options)
    if selected_ticker == "Custom...":
        selected_ticker = st.text_input("Enter ticker (e.g. TSLA, SOL-USD)")

    if selected_ticker and selected_ticker != "Custom...":
        direction = st.radio("Direction", ["LONG", "SHORT"], horizontal=True)

        # Current price
        if selected_ticker not in prices:
            if st.button("Fetch Price"):
                with st.spinner("Fetching..."):
                    prices[selected_ticker] = fetch_current_price(selected_ticker)
                    st.session_state.prices = prices
        current_price_input = st.number_input(
            "Entry Price ($)",
            value=float(prices.get(selected_ticker, 100.0)),
            min_value=0.0001,
            format="%.4f",
        )

        ac_map = {
            "STOCK":     AssetClass.STOCK,
            "CRYPTO":    AssetClass.CRYPTO,
            "FOREX":     AssetClass.FOREX,
            "COMMODITY": AssetClass.COMMODITY,
        }
        asset = Asset(
            ticker=selected_ticker,
            asset_class=ac_map[ac_choice],
        )
        max_lev = int(asset.max_leverage)
        leverage = st.slider("Leverage", 1, max_lev, min(5, max_lev))

        size = st.number_input(
            "Position Size (units)",
            min_value=0.0001,
            value=1.0,
            format="%.4f",
        )

        label = st.text_input("Label (optional)", value=f"{selected_ticker} {direction}")

        if st.button("Add Position", type="primary"):
            try:
                pos = Position(
                    asset=asset,
                    entry_price=current_price_input,
                    size=size,
                    leverage=leverage,
                    direction=direction,
                    label=label or f"{selected_ticker} {direction}",
                )
                account.add_position(pos)
                if selected_ticker not in prices:
                    prices[selected_ticker] = current_price_input
                st.session_state.prices = prices
                st.success(f"Added: {pos.label}")
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    st.divider()

    # Remove position
    if account.positions:
        st.subheader("Remove Position")
        labels = [p.label for p in account.positions]
        to_remove = st.selectbox("Select", labels, key="remove_select")
        if st.button("Remove", type="secondary"):
            account.remove_position(to_remove)
            st.rerun()

    st.divider()
    if st.button("Refresh Prices"):
        for t in list(st.session_state.prices.keys()):
            del st.session_state.prices[t]
        _refresh_prices()
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main area — tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Overview",
    "💣 Liquidation Ladder",
    "🎲 Monte Carlo",
    "🌪️ Stress Test",
    "📐 Position Sizer",
    "🔬 Risk Analytics",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Portfolio Overview
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Portfolio Overview")

    if not account.positions:
        st.info("No positions open. Use the sidebar to add a position.")
    else:
        summary = account.summary(prices)
        alert = summary["alert_level"]
        alert_color = ALERT_COLORS.get(alert, "#ffffff")

        # Alert banner
        st.markdown(
            f"""
            <div style="padding:12px 20px; border-radius:8px;
                        background:{alert_color}20; border-left:5px solid {alert_color};
                        font-size:1.1rem; font-weight:bold; color:{alert_color}">
                {alert} — Margin Ratio: {summary['margin_ratio']:.2f}x
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")

        # Metric row 1
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Equity", f"${summary['equity']:,.2f}",
                  f"{summary['unrealised_pnl']:+,.2f}")
        c2.metric("Margin Used", f"${summary['margin_used']:,.2f}")
        c3.metric("Free Margin", f"${summary['free_margin']:,.2f}")
        c4.metric("Margin Ratio", f"{summary['margin_ratio']:.2f}x")

        # Metric row 2
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Margin Utilisation",
                  f"{summary['margin_utilization']*100:.1f}%")
        c6.metric("Effective Leverage",
                  f"{summary['effective_leverage']:.2f}x")
        c7.metric("Total Notional",
                  f"${summary['total_notional']:,.2f}")
        c8.metric("Open Positions", summary["n_positions"])

        st.divider()

        # Allocation pie chart
        conc = concentration_risk(account, prices)
        if conc:
            col_pie, col_pos = st.columns([1, 1])
            with col_pie:
                st.subheader("Notional Allocation by Asset Class")
                fig_pie = px.pie(
                    names=list(conc.keys()),
                    values=[v * 100 for v in conc.values()],
                    color_discrete_sequence=px.colors.qualitative.Set3,
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                fig_pie.update_layout(showlegend=False, margin=dict(t=0, b=0))
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_pos:
                st.subheader("Open Positions")
                pos_data = []
                for p in account.positions:
                    cp = prices.get(p.asset.ticker, p.entry_price)
                    pnl = p.pnl(cp)
                    pos_data.append({
                        "Label":       p.label,
                        "Ticker":      p.asset.ticker,
                        "Class":       p.asset.asset_class.value,
                        "Direction":   p.direction,
                        "Leverage":    f"{p.leverage}x",
                        "Entry":       f"${p.entry_price:,.4f}",
                        "Current":     f"${cp:,.4f}",
                        "PnL ($)":     pnl,
                        "Return (%)":  p.return_pct(cp) * 100,
                    })
                pos_df = pd.DataFrame(pos_data)
                st.dataframe(
                    pos_df.style.applymap(_color_pnl, subset=["PnL ($)"])
                               .format({"PnL ($)": "{:+,.2f}", "Return (%)": "{:+.2f}%"}),
                    use_container_width=True,
                    height=300,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Liquidation Ladder
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Liquidation Ladder")

    if not account.positions:
        st.info("No positions to display.")
    else:
        ladder = build_liquidation_ladder(account, prices)

        # Colour-coded table
        st.subheader("Position Liquidation Summary")

        display = ladder[[
            "label", "ticker", "direction", "leverage",
            "entry_price", "current_price", "liq_price",
            "distance_pct", "pnl", "status",
        ]].copy()
        display.columns = [
            "Label", "Ticker", "Dir", "Lev",
            "Entry ($)", "Current ($)", "Liq Price ($)",
            "Distance (%)", "PnL ($)", "Status",
        ]

        styled = (
            display.style
            .applymap(_color_status, subset=["Status"])
            .applymap(_color_pnl, subset=["PnL ($)"])
            .format({
                "Entry ($)":    "{:,.4f}",
                "Current ($)":  "{:,.4f}",
                "Liq Price ($)": "{:,.4f}",
                "Distance (%)": "{:+.2f}%",
                "PnL ($)":      "{:+,.2f}",
            })
        )
        st.dataframe(styled, use_container_width=True)

        st.divider()

        # Bar chart: distance to liquidation
        st.subheader("Distance to Liquidation per Position")
        fig_bar = go.Figure()
        colors = [
            STATUS_COLORS.get(s, "#888888") for s in ladder["status"]
        ]
        fig_bar.add_trace(go.Bar(
            x=ladder["label"],
            y=ladder["distance_pct"],
            marker_color=colors,
            text=[f"{d:.1f}%" for d in ladder["distance_pct"]],
            textposition="outside",
        ))
        fig_bar.add_hline(y=0, line_color="red", line_dash="dash",
                          annotation_text="Liquidation", annotation_position="top left")
        fig_bar.update_layout(
            yaxis_title="Distance to Liq (%)",
            xaxis_title="Position",
            showlegend=False,
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font_color="#fafafa",
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Monte Carlo Simulation
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Monte Carlo Price Simulation")

    if not account.positions:
        st.info("Add a position first.")
    else:
        col_ctrl, col_metric = st.columns([2, 1])
        with col_ctrl:
            pos_labels = [p.label for p in account.positions]
            selected_label = st.selectbox("Select Position", pos_labels)
            T_days = st.slider("Horizon (trading days)", 5, 252, 30)
            n_paths = st.select_slider(
                "Number of Paths",
                options=[1_000, 5_000, 10_000, 25_000],
                value=5_000,
            )

        sel_pos = next(p for p in account.positions if p.label == selected_label)
        ticker = sel_pos.asset.ticker
        S0 = prices.get(ticker, sel_pos.entry_price)
        liq = liquidation_price(sel_pos)

        if st.button("Run Simulation", type="primary"):
            with st.spinner(f"Running {n_paths:,} paths over {T_days} days..."):
                mu, sigma = estimate_vol_mu(ticker)
                paths = gbm_paths(
                    S0=S0, mu=mu, sigma=sigma,
                    T_days=T_days, n_paths=n_paths,
                )
                fan = survival_fan_chart_data(paths)
                liq_prob = liquidation_probability(paths, liq, sel_pos.direction)

            with col_metric:
                st.metric(
                    "Liquidation Probability",
                    f"{liq_prob*100:.2f}%",
                    help="Fraction of simulated paths that hit the liquidation price",
                )
                st.metric("Liquidation Price", f"${liq:,.4f}")
                st.metric("Current Price", f"${S0:,.4f}")
                dist = distance_to_liquidation(sel_pos, S0) * 100
                st.metric("Distance to Liq", f"{dist:.2f}%")

            # Fan chart
            x = list(range(T_days + 1))
            fig_fan = go.Figure()

            # Shaded bands
            fig_fan.add_trace(go.Scatter(
                x=x + x[::-1], y=fan["p95"].tolist() + fan["p5"].tolist()[::-1],
                fill="toself", fillcolor="rgba(99,110,250,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="5–95th pct",
            ))
            fig_fan.add_trace(go.Scatter(
                x=x + x[::-1], y=fan["p75"].tolist() + fan["p25"].tolist()[::-1],
                fill="toself", fillcolor="rgba(99,110,250,0.30)",
                line=dict(color="rgba(0,0,0,0)"), name="25–75th pct",
            ))

            # Median
            fig_fan.add_trace(go.Scatter(
                x=x, y=fan["p50"].tolist(),
                line=dict(color="#636efa", width=2),
                name="Median",
            ))

            # Liquidation line
            fig_fan.add_hline(
                y=liq, line_color="red", line_dash="dash",
                annotation_text=f"Liq ${liq:,.2f}",
                annotation_position="bottom right",
            )

            fig_fan.update_layout(
                title=f"{ticker} — {n_paths:,}-path GBM Fan Chart ({T_days}d)",
                xaxis_title="Trading Days",
                yaxis_title="Price ($)",
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_fan, use_container_width=True)

        else:
            st.info("Configure parameters above and click **Run Simulation**.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Stress Test
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Stress Test — Historical Crash Scenarios")

    if not account.positions:
        st.info("Add positions to run stress tests.")
    else:
        # Custom shock
        with st.expander("Custom Black Swan Shock"):
            c1, c2, c3, c4 = st.columns(4)
            custom_stock  = c1.slider("Stocks (%)", -100, 50, -30) / 100
            custom_crypto = c2.slider("Crypto (%)", -100, 50, -60) / 100
            custom_forex  = c3.slider("Forex (%)",  -100, 50, -5)  / 100
            custom_comm   = c4.slider("Commodity (%)", -100, 50, -20) / 100
            custom_shocks = {
                "STOCK": custom_stock, "CRYPTO": custom_crypto,
                "FOREX": custom_forex, "COMMODITY": custom_comm,
            }

        if st.button("Run All Scenarios", type="primary"):
            extra = {"Custom Black Swan": custom_shocks}
            with st.spinner("Stress testing..."):
                df = stress_test_all(account, prices, extra_scenarios=extra)

            def color_blown(val):
                return "background-color: #d5000030; color: #d50000" if val else ""

            def color_pnl_pct(val: float) -> str:
                return f"color: {'#d50000' if val < 0 else '#00c853'}"

            styled_df = (
                df.style
                .applymap(color_blown, subset=["Account Blown Up"])
                .applymap(color_pnl_pct, subset=["PnL Impact (%)"])
                .format({
                    "Equity Before ($)": "${:,.2f}",
                    "Equity After ($)":  "${:,.2f}",
                    "PnL Impact ($)":    "${:+,.2f}",
                    "PnL Impact (%)":    "{:+.1f}%",
                })
                .background_gradient(
                    subset=["PnL Impact (%)"], cmap="RdYlGn", vmin=-100, vmax=50
                )
            )
            st.dataframe(styled_df, use_container_width=True)

            # Bar chart of PnL impact
            fig_stress = go.Figure(go.Bar(
                x=df["Scenario"],
                y=df["PnL Impact (%)"],
                marker_color=[
                    "#d50000" if blown else "#ff6d00" if pnl < -30 else "#ffd600" if pnl < -10 else "#00c853"
                    for blown, pnl in zip(df["Account Blown Up"], df["PnL Impact (%)"])
                ],
                text=[f"{v:+.1f}%" for v in df["PnL Impact (%)"]],
                textposition="outside",
            ))
            fig_stress.add_hline(y=0, line_color="white", line_width=1)
            fig_stress.update_layout(
                title="Portfolio PnL Impact by Scenario",
                yaxis_title="PnL Impact (%)",
                xaxis_tickangle=-30,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
            )
            st.plotly_chart(fig_stress, use_container_width=True)
        else:
            st.info("Click **Run All Scenarios** to stress-test the portfolio.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Position Sizer
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Position Sizer")
    st.caption("Find the safe position size before you enter a trade.")

    col_l, col_r = st.columns([1, 1])
    with col_l:
        ac_sz = st.selectbox("Asset Class", ["CRYPTO", "STOCK", "FOREX", "COMMODITY"], key="sz_ac")
        ac_map_sz = {
            "STOCK": AssetClass.STOCK, "CRYPTO": AssetClass.CRYPTO,
            "FOREX": AssetClass.FOREX, "COMMODITY": AssetClass.COMMODITY,
        }
        sz_ticker = st.text_input("Ticker", value="BTC-USD", key="sz_ticker")
        sz_asset  = Asset(ticker=sz_ticker, asset_class=ac_map_sz[ac_sz])
        sz_entry  = st.number_input("Entry Price ($)", value=65_000.0, min_value=0.0001, format="%.4f", key="sz_entry")
        sz_lev    = st.slider("Leverage", 1, int(sz_asset.max_leverage), min(5, int(sz_asset.max_leverage)), key="sz_lev")
        sz_dir    = st.radio("Direction", ["LONG", "SHORT"], horizontal=True, key="sz_dir")

    with col_r:
        sz_win_rate   = st.slider("Win Rate (%)", 30, 80, 55, key="sz_wr") / 100
        sz_rr         = st.number_input("Avg Win / Avg Loss (R:R)", min_value=0.1, value=2.0, step=0.1, key="sz_rr")
        sz_risk_pct   = st.slider("Risk per Trade (%)", 1, 20, 2, key="sz_rp") / 100
        sz_stop_loss  = st.slider("Stop Loss (%)", 1, 50, 10, key="sz_sl") / 100
        sz_target_prob = st.slider("Max Liq Probability (%)", 1, 20, 1, key="sz_tp") / 100
        sz_horizon    = st.slider("MC Horizon (days)", 5, 90, 30, key="sz_hz")

    if st.button("Calculate Safe Sizes", type="primary"):
        with st.spinner("Computing..."):
            kelly_f = kelly_fraction(sz_win_rate, sz_rr)
            kelly_units = kelly_position_size(
                account.balance, sz_win_rate, sz_rr, sz_entry, sz_lev
            )
            ff_units = fixed_fractional_size(
                account.balance, sz_risk_pct, sz_stop_loss, sz_entry, sz_lev
            )
            mc_notional = mc_safe_position_size(
                account.balance, sz_asset, sz_entry, sz_lev,
                target_liq_prob=sz_target_prob, T_days=sz_horizon,
                n_paths=3_000, direction=sz_dir,
            )
            mc_units = mc_notional / sz_entry if sz_entry > 0 else 0

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Kelly Size (units)", f"{kelly_units:.4f}",
                  help=f"Half-Kelly. f*={kelly_f:.1%}")
        c2.metric("Fixed-Fractional (units)", f"{ff_units:.4f}",
                  help=f"Risk {sz_risk_pct:.1%} with {sz_stop_loss:.1%} stop")
        c3.metric("MC-Safe Size (units)", f"{mc_units:.4f}",
                  help=f"Max size with liq prob < {sz_target_prob:.1%} over {sz_horizon}d")

        c1.caption(f"Notional: ${kelly_units * sz_entry:,.2f}")
        c2.caption(f"Notional: ${ff_units * sz_entry:,.2f}")
        c3.caption(f"Notional: ${mc_notional:,.2f}")

        st.divider()

        # Liq prob vs size curve
        with st.spinner("Building risk curve..."):
            notionals, probs = liq_prob_curve(
                sz_asset, sz_entry, sz_lev, account.balance,
                n_points=15, T_days=sz_horizon, n_paths=2_000, direction=sz_dir,
            )

        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(
            x=notionals,
            y=probs,
            mode="lines+markers",
            line=dict(color="#636efa", width=2),
            name="Liq Prob",
        ))
        fig_curve.add_hline(
            y=sz_target_prob * 100,
            line_color="red", line_dash="dash",
            annotation_text=f"Target {sz_target_prob:.1%}",
            annotation_position="top right",
        )
        fig_curve.update_layout(
            title="Liquidation Probability vs Position Size",
            xaxis_title="Position Notional ($)",
            yaxis_title="Liquidation Probability (%)",
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font_color="#fafafa",
        )
        st.plotly_chart(fig_curve, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Risk Analytics
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.header("Risk Analytics")

    if not account.positions:
        st.info("Add positions to see analytics.")
    else:
        tickers = list({p.asset.ticker for p in account.positions})

        col_a, col_b = st.columns([1, 1])

        with col_a:
            st.subheader("VaR / CVaR (1-Day Parametric)")
            with st.spinner("Computing risk metrics..."):
                var_95  = portfolio_var(account, prices, confidence=0.95)
                var_99  = portfolio_var(account, prices, confidence=0.99)
                cvar_95 = portfolio_cvar(account, prices, confidence=0.95)
                beta    = portfolio_beta(account, prices)

            r1, r2 = st.columns(2)
            r1.metric("VaR 95%", f"${var_95:,.2f}", help="Max 1-day loss at 95% confidence")
            r2.metric("VaR 99%", f"${var_99:,.2f}", help="Max 1-day loss at 99% confidence")
            r1.metric("CVaR 95%", f"${cvar_95:,.2f}", help="Expected loss beyond VaR")
            r2.metric("Portfolio Beta", f"{beta:.2f}", help="vs SPY")

            # VaR as % of equity
            eq = account.equity(prices)
            if eq > 0:
                st.caption(
                    f"VaR 95% = **{var_95/eq*100:.2f}%** of equity | "
                    f"CVaR = **{cvar_95/eq*100:.2f}%** of equity"
                )

        with col_b:
            st.subheader("Concentration Risk")
            conc = concentration_risk(account, prices)
            if conc:
                fig_donut = go.Figure(go.Pie(
                    labels=list(conc.keys()),
                    values=[v * 100 for v in conc.values()],
                    hole=0.55,
                    textinfo="percent+label",
                ))
                fig_donut.update_layout(
                    showlegend=False,
                    margin=dict(t=0, b=0, l=0, r=0),
                    plot_bgcolor="#0e1117",
                    paper_bgcolor="#0e1117",
                    font_color="#fafafa",
                )
                st.plotly_chart(fig_donut, use_container_width=True)

        st.divider()

        if len(tickers) > 1:
            st.subheader("Return Correlation Heatmap")
            with st.spinner("Fetching return data..."):
                corr = correlation_matrix(tickers)

            fig_heat = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                aspect="auto",
            )
            fig_heat.update_layout(
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                margin=dict(t=30, b=10),
            )
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Add positions in at least 2 different assets to see the correlation heatmap.")
