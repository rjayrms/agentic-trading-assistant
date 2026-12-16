from datetime import datetime, timezone
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from apscheduler.schedulers.background import BackgroundScheduler

from src.broker import BrokerAdapter
from src.config import DEFAULT_RISK_LIMITS, DEFAULT_WATCHLIST, MODELS, SETTINGS
from src.ledger import TradeLedger
from src.optimizer import (
    BEST_STRATEGY_PATH,
    load_all_strategies,
    run_self_improvement_loop,
    update_strategy_notes,
)
from src.runner import enforce_crypto_software_brackets, run_autonomous_cycle

st.set_page_config(
    page_title="Agentic Multi-Asset Trading Dashboard",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def get_background_scheduler() -> BackgroundScheduler:
    """Singleton scheduler with Auto-Run enabled on launch and a 60s crypto SL/TP bracket monitor."""
    sched = BackgroundScheduler(timezone="UTC")
    sched.add_job(
        run_autonomous_cycle,
        trigger="interval",
        minutes=60,
        id="auto_cycle",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        next_run_time=datetime.now(timezone.utc),
        kwargs={"timeframe": "1h"},
    )
    sched.add_job(
        enforce_crypto_software_brackets,
        trigger="interval",
        seconds=60,
        id="crypto_bracket_guard",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    sched.start()
    return sched


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_chart_history(data_symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Cache yfinance OHLCV history for 60s to prevent HTTP 429 throttling during live streams."""
    hist = yf.Ticker(data_symbol).history(period=period, interval=interval, auto_adjust=True)
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)
    return hist


scheduler = get_background_scheduler()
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
    st.write(
        f"• **Stop-Loss Floor:** `{DEFAULT_RISK_LIMITS.default_stop_loss_pct:.0%}` stocks / "
        f"`{DEFAULT_RISK_LIMITS.crypto_stop_loss_pct:.0%}` crypto"
    )
    st.write(f"• **Min Risk/Reward:** `{DEFAULT_RISK_LIMITS.min_risk_reward_ratio:.2f}x`")
    st.write(f"• **Symbol Cooldown:** `{DEFAULT_RISK_LIMITS.cooldown_minutes} min`")

    st.divider()
    st.subheader("⏱️ Execution & Auto-Run")
    timeframe = st.selectbox("Candle Timeframe", options=["5m", "15m", "30m", "1h", "1d"], index=3)

    auto_enabled = st.toggle("🔄 Enable Background Auto-Run", value=(scheduler.get_job("auto_cycle") is not None))
    auto_interval = st.number_input("Auto-Run Interval (min)", min_value=5, max_value=1440, value=60, step=5)
    live_stream_mode = st.toggle("📺 Live Stream Auto-Refresh (30s)", value=False)

    existing_job = scheduler.get_job("auto_cycle")
    if auto_enabled:
        existing_interval = int(existing_job.trigger.interval.total_seconds() // 60) if existing_job else None
        if existing_job is None or existing_job.kwargs.get("timeframe") != timeframe or existing_interval != int(auto_interval):
            scheduler.add_job(
                run_autonomous_cycle,
                trigger="interval",
                minutes=int(auto_interval),
                id="auto_cycle",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                kwargs={"timeframe": timeframe},
            )
        st.caption(f"🟢 Auto-run active: scanning every `{auto_interval}m` on `{timeframe}` bars (+60s crypto SL/TP guard).")
    else:
        if existing_job is not None:
            scheduler.remove_job("auto_cycle")
        st.caption("⚪ Auto-run paused (60s crypto SL/TP guard still active).")

    if st.button("▶️ Run Autonomous Cycle Now", width="stretch", type="primary"):
        with st.spinner(f"Scanning watchlist ({timeframe}) with gemma4:12b & evaluating risk..."):
            run_autonomous_cycle(timeframe=timeframe)
        st.success("Cycle complete! Audit ledger updated.")
        st.rerun()

# --- Main Header ---
st.title("📈 Agentic Multi-Asset Trading Assistant")
st.caption(
    "Local-first autonomous trading dashboard for US equities and crypto powered by Ollama (gemma4:12b) "
    "& deterministic Python risk guardrails. Strictly for paper-trading simulation and research."
)
refresh_interval = "30s" if live_stream_mode else None


@st.fragment(run_every=refresh_interval)
def render_live_telemetry_section():
    acct = broker.get_account_state()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Portfolio Equity", f"${acct.equity_usd:,.2f}", f"{acct.daily_pnl_pct:+.2%} today")
    col2.metric("Available Cash", f"${acct.cash_usd:,.2f}")
    col3.metric("Open Positions", f"{acct.open_positions_count} / {DEFAULT_RISK_LIMITS.max_open_positions}")
    with col4:
        st.metric("Tracked Assets", f"{len(DEFAULT_WATCHLIST)}")
        with st.popover(f"📋 View {len(DEFAULT_WATCHLIST)} Assets", width="stretch"):
            st.markdown("**Active Watchlist**")
            for asset in DEFAULT_WATCHLIST:
                st.write(f"• **{asset.broker_symbol}** (`{asset.asset_type}`)")

    st.divider()

    tab_live, tab_optimizer = st.tabs(
        ["📡 Live Paper Execution & Telemetry", "🧬 Strategy Optimizer & Backtest Lab"]
    )

    with tab_live:
        if live_stream_mode:
            st.caption("🔴 **LIVE STREAM MODE:** Telemetry & positions auto-refreshing every `30s` (charts cached `60s`).")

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
        st.subheader("📊 Visual Market Structure & Agent Trade Levels")
        logs = ledger.get_recent_logs(limit=50)
        chart_col1, chart_col2 = st.columns([2, 1])

        with chart_col1:
            c_sel1, c_sel2 = st.columns([3, 1])
            with c_sel1:
                selected_asset = st.selectbox(
                    "Select Asset to Inspect",
                    options=DEFAULT_WATCHLIST,
                    format_func=lambda a: f"{a.broker_symbol} ({a.asset_type})",
                    key="live_asset_select",
                )
            with c_sel2:
                chart_timeframe = st.selectbox(
                    "Chart Interval",
                    options=["5m", "15m", "30m", "1h", "1d"],
                    index=0,
                    key="live_chart_tf",
                )

            chart_period = "5d" if chart_timeframe in ("5m", "15m") else ("14d" if chart_timeframe in ("30m", "1h") else "6mo")
            hist = get_cached_chart_history(selected_asset.data_symbol, chart_period, chart_timeframe).copy()

            if not hist.empty:
                hist["EMA_20"] = hist["Close"].ewm(span=20, adjust=False).mean()
                hist["EMA_50"] = hist["Close"].ewm(span=50, adjust=False).mean()
                plot_df = hist.tail(60)

                fig = go.Figure()
                fig.add_trace(go.Candlestick(x=plot_df.index, open=plot_df["Open"], high=plot_df["High"], low=plot_df["Low"], close=plot_df["Close"], name="Price"))
                fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA_20"], mode="lines", name="EMA 20", line=dict(color="#00CC96", width=1.5)))
                fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA_50"], mode="lines", name="EMA 50", line=dict(color="#FFA15A", width=1.5)))

                active_trade = ledger.get_latest_executed_trade(selected_asset.broker_symbol)
                matching_logs = [r for r in logs if r["broker_symbol"] == selected_asset.broker_symbol and r["entry_price"] is not None]
                target_row = active_trade if (active_trade and selected_asset.broker_symbol in acct.held_symbols) else (matching_logs[0] if matching_logs else None)

                if target_row:
                    fig.add_hline(y=target_row["entry_price"], line_dash="dot", line_color="#636EFA", annotation_text=f"Entry (${target_row['entry_price']:,.2f})")
                    if target_row["stop_loss_price"] is not None:
                        fig.add_hline(y=target_row["stop_loss_price"], line_dash="dash", line_color="#EF553B", annotation_text=f"SL (${target_row['stop_loss_price']:,.2f})")
                    if target_row["take_profit_price"] is not None:
                        fig.add_hline(y=target_row["take_profit_price"], line_dash="dash", line_color="#00CC96", annotation_text=f"TP (${target_row['take_profit_price']:,.2f})")

                fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False, template="plotly_dark", title=f"{selected_asset.broker_symbol} ({chart_timeframe})")
                st.plotly_chart(fig, width="stretch")

        with chart_col2:
            st.markdown("**Agent Action & Confidence Summary**")
            if logs:
                df_chart = pd.DataFrame(logs)
                action_counts = df_chart["action"].value_counts().reset_index()
                action_counts.columns = ["Action", "Count"]
                pie_fig = px.pie(action_counts, names="Action", values="Count", hole=0.45, color="Action", color_discrete_map={"BUY": "#00CC96", "SELL": "#EF553B", "HOLD": "#636EFA"}, template="plotly_dark")
                pie_fig.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(pie_fig, width="stretch")

                conf_df = df_chart.dropna(subset=["confidence"]).head(12).iloc[::-1]
                if not conf_df.empty:
                    bar_fig = px.bar(conf_df, x="broker_symbol", y="confidence", color="action", color_discrete_map={"BUY": "#00CC96", "SELL": "#EF553B", "HOLD": "#636EFA"}, range_y=[0, 1.0], template="plotly_dark", title="Recent Confidence (0.65 Min)")
                    bar_fig.add_hline(y=0.65, line_dash="dash", line_color="yellow")
                    bar_fig.update_layout(height=210, margin=dict(l=10, r=10, t=35, b=10))
                    st.plotly_chart(bar_fig, width="stretch")
            else:
                st.info("Run a cycle to populate charts.")

        st.divider()
        st.subheader("📋 Autonomous Cycle Audit Log")
        if not logs:
            st.info("No cycles logged yet.")
        else:
            df = pd.DataFrame(logs)
            display_cols = ["id", "logged_at_utc", "broker_symbol", "asset_type", "timeframe", "action", "confidence", "risk_approved", "order_submitted", "notional_usd", "entry_price", "stop_loss_price", "take_profit_price", "rejection_reason"]
            st.dataframe(df[display_cols], width="stretch", hide_index=True)
            st.download_button("⬇️ Export Audit Log (.csv)", data=df[display_cols].to_csv(index=False).encode("utf-8"), file_name="trading_audit_log.csv", mime="text/csv")

            st.subheader("🔍 Agent Rationale & Guardrail Details")
            for row in logs[:10]:
                badge = "✅ EXECUTED" if row["order_submitted"] else ("🟡 APPROVED" if row["risk_approved"] else "⛔ BLOCKED / HOLD")
                conf_str = f"{row['confidence']:.2f}" if row["confidence"] is not None else "N/A"
                with st.expander(f"#{row['id']} | {row['broker_symbol']} ({row['timeframe']}) — {row['action']} (Conf: {conf_str}) | {badge}"):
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

    return tab_optimizer


tab_optimizer = render_live_telemetry_section()
with tab_optimizer:
    st.subheader("🧬 Per-Symbol Strategy Optimizer & Notes (`data/best_strategy.json`)")
    st.caption("Each asset maintains its own learned parameters, validation status, and human operator notes injected into the Strategist prompt.")

    with st.container(border=True):
        st.markdown("**🚀 Launch Backtest Optimization for a Symbol**")
        opt_col1, opt_col2, opt_col3, opt_col4 = st.columns(4)

        with opt_col1:
            opt_asset = st.selectbox("Target Asset", options=DEFAULT_WATCHLIST, format_func=lambda a: f"{a.data_symbol} ({a.asset_type})", key="opt_asset_select")
        with opt_col2:
            opt_period = st.selectbox("Lookback Period", options=["60d", "6mo", "1y", "2y"], index=2)
        with opt_col3:
            opt_interval = st.selectbox("Bar Interval", options=["5m", "15m", "30m", "1h", "1d"], index=3)
        with opt_col4:
            opt_iters = st.number_input("Max Iterations", min_value=3, max_value=25, value=10, step=1)

        if st.button("🔬 Run LLM Strategy Optimization Loop", type="primary"):
            with st.spinner(f"Optimizing {opt_asset.data_symbol} ({opt_period} @ {opt_interval})..."):
                run_self_improvement_loop(symbol=opt_asset.data_symbol, period=opt_period, interval=opt_interval, max_iterations=int(opt_iters))
            st.success(f"Updated strategy profile for `{opt_asset.data_symbol}`!")
            st.rerun()

    st.divider()

    store = load_all_strategies(BEST_STRATEGY_PATH)
    strategies = store.get("strategies", {})
    watchlist_symbols = [a.data_symbol for a in DEFAULT_WATCHLIST]
    available_symbols = list(dict.fromkeys(watchlist_symbols + list(strategies.keys())))

    view_sym = st.selectbox("Select Symbol Profile to Inspect & Annotate", options=available_symbols, key="view_profile_sym")
    entry = strategies.get(view_sym)

    if not entry:
        st.info(f"No optimization run saved yet for `{view_sym}`. You can still add operator Strategy Notes below or run an optimization above.")
    else:
        verified = entry.get("out_of_sample_verified", False)
        status_pill = "✅ VERIFIED PROFITABLE (In-Sample & Out-of-Sample)" if verified else "⚠️ IN-SAMPLE ONLY (Out-of-Sample Unverified — Caution Advised)"
        st.markdown(f"### Saved Profile: `{view_sym}` ({entry.get('timeframe', '1h')})")
        st.markdown(f"**Validation Status:** {status_pill}  |  **Updated:** `{entry.get('updated_at_utc', 'N/A')}`")

        train_m = entry.get("train_metrics", {})
        val_m = entry.get("validation_metrics", {})
        params = entry.get("params", {})

        if train_m:
            comp_df = pd.DataFrame([
                {"Split": "70% In-Sample (Train)", "Total Trades": train_m.get("total_trades"), "Win Rate (%)": train_m.get("win_rate_pct"), "Net Return (%)": train_m.get("net_return_pct"), "Profit Factor": train_m.get("profit_factor"), "Max Drawdown (%)": train_m.get("max_drawdown_pct"), "Sharpe Estimate": train_m.get("sharpe_estimate")},
                {"Split": "30% Out-of-Sample (Validation)", "Total Trades": val_m.get("total_trades"), "Win Rate (%)": val_m.get("win_rate_pct"), "Net Return (%)": val_m.get("net_return_pct"), "Profit Factor": val_m.get("profit_factor"), "Max Drawdown (%)": val_m.get("max_drawdown_pct"), "Sharpe Estimate": val_m.get("sharpe_estimate")},
            ])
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

    st.markdown(f"**📝 Operator Strategy Notes for `{view_sym}`** *(Stored in `data/best_strategy.json` -> `strategies['{view_sym}']['notes']`)*")

    saved_msg_key = f"notes_saved_msg_{view_sym}"
    if st.session_state.get(saved_msg_key):
        st.success(st.session_state.pop(saved_msg_key))

    current_notes = entry.get("notes", "") if entry else ""
    updated_notes = st.text_area(
        "Strategy Notes",
        value=current_notes,
        placeholder="e.g., Avoid long entries ahead of FOMC/earnings; require strong volume confirmation above 1.4x.",
        label_visibility="collapsed",
        key=f"notes_input_{view_sym}",
    )

    note_col1, note_col2 = st.columns([1, 2])
    with note_col1:
        if st.button(f"💾 Save Strategy Notes for {view_sym}", width="stretch"):
            update_strategy_notes(view_sym, updated_notes)
            st.session_state[saved_msg_key] = f"✅ Strategy note is saved for {view_sym} in data/best_strategy.json!"
            st.toast(f"Strategy note is saved for {view_sym}!", icon="✅")
            st.rerun()
    with note_col2:
        last_note_ts = entry.get("notes_updated_at_utc") if entry else None
        if last_note_ts:
            st.caption(f"Last saved: `{last_note_ts}`")
