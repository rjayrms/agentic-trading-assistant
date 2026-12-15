import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from src.broker import BrokerAdapter
from src.config import DEFAULT_RISK_LIMITS, DEFAULT_WATCHLIST, MODELS, SETTINGS
from src.ledger import TradeLedger
from src.optimizer import BEST_STRATEGY_PATH, run_self_improvement_loop
from src.runner import run_autonomous_cycle

st.set_page_config(
    page_title="Agentic Multi-Asset Trading Dashboard",
    page_icon="📈",
    layout="wide",
)

broker = BrokerAdapter()
ledger = TradeLedger()

# --- Sidebar: Runtime Controls & Guardrails ---
with st.sidebar:
    st.header("⚙️ System & Safety Controls")
    mode_badge = "🟢 PAPER MODE" if SETTINGS.paper_mode else "🔴 LIVE MODE"
    st.markdown(f"**Execution Mode:** {mode_badge}")
    st.markdown(f"**Broker Adapter:** `{broker.mode_label}`")
    st.markdown(f"**Autonomous Enabled:** `{SETTINGS.autonomous_enabled}`")
    st.markdown(f"**Analyst LLM:** `{MODELS['analyst']}`")
    st.markdown(f"**Strategist LLM:** `{MODELS['strategist']}`")

    st.divider()
    st.subheader("🛡️ Active Risk Circuit Breakers")
    st.write(f"• **Max Position Size:** `{DEFAULT_RISK_LIMITS.max_position_pct:.0%}`")
    st.write(f"• **Max Open Positions:** `{DEFAULT_RISK_LIMITS.max_open_positions}`")
    st.write(f"• **Max Daily Drawdown:** `{DEFAULT_RISK_LIMITS.max_daily_drawdown_pct:.0%}`")
    st.write(f"• **Min Risk/Reward:** `{DEFAULT_RISK_LIMITS.min_risk_reward_ratio:.2f}x`")
    st.write(f"• **Symbol Cooldown:** `{DEFAULT_RISK_LIMITS.cooldown_minutes} min`")

    st.divider()
    timeframe = st.selectbox("Candle Timeframe", options=["1h", "1d"], index=0)
    if st.button("▶️ Run Autonomous Cycle Now", width="stretch", type="primary"):
        with st.spinner("Scanning watchlist with gemma4:12b & evaluating risk guardrails..."):
            run_autonomous_cycle(timeframe=timeframe)
        st.success("Cycle complete! Audit ledger updated.")
        st.rerun()

# --- Main Header & Portfolio Metrics ---
st.title("📈 Agentic Multi-Asset Trading Assistant")
st.caption(
    "Local-first autonomous trading dashboard for US equities and crypto powered by Ollama (gemma4:12b) "
    "& deterministic Python risk guardrails. Strictly for paper-trading simulation and research."
)

acct = broker.get_account_state()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Portfolio Equity", f"${acct.equity_usd:,.2f}", f"{acct.daily_pnl_pct:+.2%} today")
col2.metric("Available Cash", f"${acct.cash_usd:,.2f}")
col3.metric("Open Positions", f"{acct.open_positions_count} / {DEFAULT_RISK_LIMITS.max_open_positions}")
col4.metric("Tracked Assets", f"{len(DEFAULT_WATCHLIST)} ({', '.join(a.broker_symbol for a in DEFAULT_WATCHLIST)})")

st.divider()

tab_live, tab_optimizer = st.tabs(
    ["📡 Live Paper Execution & Telemetry", "🧬 Strategy Optimizer & Backtest Lab"]
)
with tab_live:
    # --- Live Alpaca Open Positions Table ---
    st.subheader("💼 Live Open Positions (Alpaca Paper)")
    open_positions = broker.get_open_positions()

    if not broker.has_credentials:
        st.info("Running in `local_dry_run` mode. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` to `.env` to track live paper fills.")
    elif not open_positions:
        st.caption("No open positions currently held on your Alpaca Paper account.")
    else:
        st.dataframe(pd.DataFrame(open_positions), width="stretch", hide_index=True)

        close_col1, close_col2 = st.columns([2, 1])
        with close_col1:
            pos_to_close = st.selectbox(
                "Select Position to Flatten",
                options=[p["Symbol"] for p in open_positions],
                label_visibility="collapsed",
                key="close_pos_select",
            )
        with close_col2:
            if st.button(f"🛑 Close {pos_to_close}", width="stretch"):
                res = broker.close_position(pos_to_close)
                if res.submitted:
                    st.success(res.message)
                    st.rerun()
                else:
                    st.error(res.message)


    st.divider()

    # --- Visual Market & Agent Decision Charts ---
    st.subheader("📊 Visual Market Structure & Agent Trade Levels")
    logs = ledger.get_recent_logs(limit=50)

    chart_col1, chart_col2 = st.columns([2, 1])

    with chart_col1:
        selected_asset = st.selectbox(
            "Select Asset to Inspect",
            options=DEFAULT_WATCHLIST,
            format_func=lambda a: f"{a.broker_symbol} ({a.asset_type})",
            key="live_asset_select",
        )

        hist = yf.Ticker(selected_asset.data_symbol).history(period="14d", interval=timeframe, auto_adjust=True)
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(0)

        if not hist.empty:
            hist["EMA_20"] = hist["Close"].ewm(span=20, adjust=False).mean()
            hist["EMA_50"] = hist["Close"].ewm(span=50, adjust=False).mean()
            plot_df = hist.tail(60)

            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=plot_df.index,
                    open=plot_df["Open"],
                    high=plot_df["High"],
                    low=plot_df["Low"],
                    close=plot_df["Close"],
                    name="Price",
                )
            )
            fig.add_trace(
                go.Scatter(x=plot_df.index, y=plot_df["EMA_20"], mode="lines", name="EMA 20", line=dict(color="#00CC96", width=1.5))
            )
            fig.add_trace(
                go.Scatter(x=plot_df.index, y=plot_df["EMA_50"], mode="lines", name="EMA 50", line=dict(color="#FFA15A", width=1.5))
            )

            # Overlay latest logged agent levels for this asset
            matching_logs = [r for r in logs if r["broker_symbol"] == selected_asset.broker_symbol and r["entry_price"] is not None]
            if matching_logs:
                latest = matching_logs[0]
                fig.add_hline(
                    y=latest["entry_price"],
                    line_dash="dot",
                    line_color="#636EFA",
                    annotation_text=f"Proposed Entry (${latest['entry_price']:,.2f})",
                )
                if latest["stop_loss_price"] is not None:
                    fig.add_hline(
                        y=latest["stop_loss_price"],
                        line_dash="dash",
                        line_color="#EF553B",
                        annotation_text=f"Stop-Loss (${latest['stop_loss_price']:,.2f})",
                    )
                if latest["take_profit_price"] is not None:
                    fig.add_hline(
                        y=latest["take_profit_price"],
                        line_dash="dash",
                        line_color="#00CC96",
                        annotation_text=f"Take-Profit (${latest['take_profit_price']:,.2f})",
                    )

            fig.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=30, b=10),
                xaxis_rangeslider_visible=False,
                template="plotly_dark",
                title=f"{selected_asset.broker_symbol} ({timeframe}) — Price, EMAs & Latest Agent Levels",
            )
            st.plotly_chart(fig, width="stretch")

    with chart_col2:
        st.markdown("**Agent Action & Confidence Summary**")
        if logs:
            df_chart = pd.DataFrame(logs)
            action_counts = df_chart["action"].value_counts().reset_index()
            action_counts.columns = ["Action", "Count"]
            pie_fig = px.pie(
                action_counts,
                names="Action",
                values="Count",
                hole=0.45,
                color="Action",
                color_discrete_map={"BUY": "#00CC96", "SELL": "#EF553B", "HOLD": "#636EFA"},
                template="plotly_dark",
            )
            pie_fig.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(pie_fig, width="stretch")

            conf_df = df_chart.dropna(subset=["confidence"]).head(12).iloc[::-1]
            if not conf_df.empty:
                bar_fig = px.bar(
                    conf_df,
                    x="broker_symbol",
                    y="confidence",
                    color="action",
                    color_discrete_map={"BUY": "#00CC96", "SELL": "#EF553B", "HOLD": "#636EFA"},
                    range_y=[0, 1.0],
                    template="plotly_dark",
                    title="Recent Confidence Scores (0.65 Threshold)",
                )
                bar_fig.add_hline(y=0.65, line_dash="dash", line_color="yellow")
                bar_fig.update_layout(height=210, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(bar_fig, width="stretch")
        else:
            st.info("Run a cycle to populate agent decision charts.")

    st.divider()

    # --- Audit Ledger & Decision Inspection ---
    st.subheader("📋 Autonomous Cycle Audit Log")

    if not logs:
        st.info("No cycles logged yet. Click **Run Autonomous Cycle Now** in the sidebar to evaluate your watchlist.")
    else:
        df = pd.DataFrame(logs)
        display_cols = [
            "id",
            "logged_at_utc",
            "broker_symbol",
            "asset_type",
            "timeframe",
            "action",
            "confidence",
            "risk_approved",
            "order_submitted",
            "notional_usd",
            "entry_price",
            "stop_loss_price",
            "take_profit_price",
            "rejection_reason",
        ]
        st.dataframe(df[display_cols], width="stretch", hide_index=True)

        csv_data = df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Export Audit Log (.csv)",
            data=csv_data,
            file_name="trading_audit_log.csv",
            mime="text/csv",
        )

        st.subheader("🔍 Agent Rationale & Guardrail Details")
        for row in logs[:10]:
            badge = "✅ EXECUTED" if row["order_submitted"] else ("🟡 APPROVED" if row["risk_approved"] else "⛔ BLOCKED / HOLD")
            conf_str = f"{row['confidence']:.2f}" if row["confidence"] is not None else "N/A"
            header = (
                f"#{row['id']} | {row['broker_symbol']} ({row['timeframe']}) — "
                f"{row['action']} (Conf: {conf_str}) | {badge}"
            )
            with st.expander(header):
                st.markdown(f"**Candle Timestamp (UTC):** `{row['candle_timestamp_utc']}`")

                entry_str = f"${row['entry_price']:,.2f}" if row["entry_price"] is not None else "N/A"
                sl_str = f"${row['stop_loss_price']:,.2f}" if row["stop_loss_price"] is not None else "N/A"
                tp_str = f"${row['take_profit_price']:,.2f}" if row["take_profit_price"] is not None else "N/A"
                st.markdown(f"**Levels:** Entry `{entry_str}` | Stop-Loss `{sl_str}` | Take-Profit `{tp_str}`")

                if row["rejection_reason"]:
                    st.warning(f"**Guardrail Note:** {row['rejection_reason']}")
                if row["broker_order_id"]:
                    st.success(f"**Broker Order ID:** `{row['broker_order_id']}`")
                st.markdown(f"**Strategist Rationale:** {row['rationale']}")
with tab_optimizer:
    st.subheader("🧬 Self-Improving Strategy Optimizer (`data/best_strategy.json`)")
    st.caption(
        "Evaluates candidate StrategyParams across a 70% Train / 30% Out-of-Sample Validation split "
        "(with 0.20% round-trip fee/slippage drag) and persists verified rules for the Strategist agent."
    )

    with st.container(border=True):
        st.markdown("**🚀 Launch New Backtest Optimization Run**")
        opt_col1, opt_col2, opt_col3, opt_col4 = st.columns(4)

        with opt_col1:
            opt_asset = st.selectbox(
                "Target Asset",
                options=DEFAULT_WATCHLIST,
                format_func=lambda a: f"{a.data_symbol} ({a.asset_type})",
                key="opt_asset_select",
            )
        with opt_col2:
            opt_period = st.selectbox("Lookback Period", options=["6mo", "1y", "2y"], index=1)
        with opt_col3:
            opt_interval = st.selectbox("Bar Interval", options=["1h", "1d"], index=0)
        with opt_col4:
            opt_iters = st.number_input("Max Iterations", min_value=3, max_value=25, value=10, step=1)

        if st.button("🔬 Run LLM Strategy Optimization Loop", type="primary"):
            with st.spinner(
                f"Running {opt_iters}-iteration optimization on {opt_asset.data_symbol} ({opt_period} @ {opt_interval})..."
            ):
                run_self_improvement_loop(
                    symbol=opt_asset.data_symbol,
                    period=opt_period,
                    interval=opt_interval,
                    max_iterations=int(opt_iters),
                )
            st.success(f"Optimization complete! Updated `{BEST_STRATEGY_PATH.name}`.")
            st.rerun()

    st.divider()

    if not BEST_STRATEGY_PATH.exists():
        st.info("No `data/best_strategy.json` file found yet. Run an optimization loop above to generate one.")
    else:
        strategy_data = json.loads(BEST_STRATEGY_PATH.read_text(encoding="utf-8"))
        verified = strategy_data.get("out_of_sample_verified", False)
        status_pill = (
            "✅ VERIFIED PROFITABLE (In-Sample & Out-of-Sample)"
            if verified
            else "⚠️ IN-SAMPLE ONLY (Out-of-Sample Unverified — Caution Advised)"
        )

        st.markdown(f"### Active Saved Configuration: `{strategy_data.get('symbol')}` ({strategy_data.get('timeframe')})")
        st.markdown(f"**Validation Status:** {status_pill}  |  **Updated:** `{strategy_data.get('updated_at_utc')}`")

        train_m = strategy_data.get("train_metrics", {})
        val_m = strategy_data.get("validation_metrics", {})
        params = strategy_data.get("params", {})

        comp_df = pd.DataFrame(
            [
                {
                    "Split": "70% In-Sample (Train)",
                    "Total Trades": train_m.get("total_trades"),
                    "Win Rate (%)": train_m.get("win_rate_pct"),
                    "Net Return (%)": train_m.get("net_return_pct"),
                    "Profit Factor": train_m.get("profit_factor"),
                    "Max Drawdown (%)": train_m.get("max_drawdown_pct"),
                    "Sharpe Estimate": train_m.get("sharpe_estimate"),
                },
                {
                    "Split": "30% Out-of-Sample (Validation)",
                    "Total Trades": val_m.get("total_trades"),
                    "Win Rate (%)": val_m.get("win_rate_pct"),
                    "Net Return (%)": val_m.get("net_return_pct"),
                    "Profit Factor": val_m.get("profit_factor"),
                    "Max Drawdown (%)": val_m.get("max_drawdown_pct"),
                    "Sharpe Estimate": val_m.get("sharpe_estimate"),
                },
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("**🎛️ Learned Strategy Parameters**")
            param_rows = [
                {"Parameter": "EMA Fast / Slow", "Value": f"{params.get('ema_fast')} / {params.get('ema_slow')}"},
                {"Parameter": "RSI Entry Window", "Value": f"{params.get('rsi_entry_min')} – {params.get('rsi_entry_max')}"},
                {"Parameter": "Min Volume Ratio", "Value": f"{params.get('min_volume_ratio')}x"},
                {"Parameter": "ATR Stop-Loss Multiplier", "Value": f"{params.get('atr_stop_mult')}x"},
                {"Parameter": "ATR Take-Profit Multiplier", "Value": f"{params.get('atr_tp_mult')}x"},
            ]
            st.dataframe(pd.DataFrame(param_rows), width="stretch", hide_index=True)

        with p_col2:
            st.markdown("**🧠 LLM Researcher Rationale**")
            st.info(params.get("rationale", "No rationale recorded."))
