import pandas as pd
import streamlit as st

from src.broker import BrokerAdapter
from src.config import DEFAULT_RISK_LIMITS, DEFAULT_WATCHLIST, MODELS, SETTINGS
from src.ledger import TradeLedger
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

# --- Audit Ledger & Decision Inspection ---
st.subheader("📋 Autonomous Cycle Audit Log")
logs = ledger.get_recent_logs(limit=50)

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

    # Export Button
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
