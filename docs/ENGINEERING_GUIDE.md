# Agentic Multi-Asset Trading Assistant — Engineering Guide (v0.5.0)

**Author:** Ralph Justin Ramos  
**Repository:** [rjayrms/agentic-trading-assistant](https://github.com/rjayrms/agentic-trading-assistant)  
**Target Version:** v0.5.0 (Phase 6 Hardening Ready)  
**Core Stack:** Python 3.11+, Local Ollama (`gemma4:12b`), Pydantic v2, Alpaca Paper API (`alpaca-py`), SQLite (`WAL`), Streamlit

---

## 1. Architectural Philosophy: Probabilistic Reasoning vs. Deterministic Control

Modern language models excel at synthesizing multi-indicator context and news catalysts into structured hypotheses, yet probabilistic outputs cannot safely hold direct order execution authority. This architecture enforces a hard operational boundary:

- **Probabilistic AI Zone (Advisory Only):** Local Ollama models (`temperature=0.0`) generate validated JSON market syntheses and trade proposals with zero direct broker credentials or order-submission access.
- **Deterministic Guardrail Zone (Execution Authority):** Hard-coded Python circuit breakers, regime gates, stop-loss floors, sizing formulas, and SQLite idempotency locks hold exclusive control over trade approval and broker dispatch.

```mermaid
flowchart TD
    G0["0. Clock & Dedup Gate (ledger.py)"] --> D1["1. Closed-Bar Data & Indicators (data.py)"]
    D1 --> A1["2. Analyst Agent JSON (agents.py)"]
    A1 --> A2["3. Strategist Agent JSON (agents.py)"]
    A2 --> R1["4. 9-Gate Risk Engine (risk.py)"]
    R1 -- "Approved" --> B1["5. Broker Adapter (broker.py)"]
    R1 -- "Hold / Rejected" --> L1[("7. SQLite Audit Ledger (WAL)")]
    B1 --> L1
    D1 -. "Clamped Timestamp" .-> S1["6. Shadow Sentiment (sentiment.py)"]
    S1 -. "Read-Only Score" .-> L1
```

---

## 2. Configuration & Closed-Bar Data Engine (`config.py`, `data.py`)

Centralized Pydantic settings define watchlist symbols, asset classes, and immutable risk thresholds, while `data.py` slices off the active incomplete candle (`iloc[:-1]`) before computing indicators so intra-bar ticks never trigger false signals.

```python
class RiskThresholds(BaseModel):
    max_equity_per_trade: float = 0.05
    max_concurrent_slots: int = 3
    daily_loss_halt: float = 0.02
    stock_stop_floor: float = 0.03
    crypto_stop_floor: float = 0.05
    min_rr_multiple: float = 1.50
```

- **Closed-Candle Slicing:** Dropping the trailing incomplete row guarantees both live execution and backtesting evaluate finalized OHLCV bars.
- **Unified Ticker Mapping:** Normalizes Yahoo Finance symbols (`BTC-USD`) to Alpaca execution pairs (`BTC/USD`) across `5m`, `15m`, `30m`, `1h`, and `1d` intervals.

---

## 3. Two-Stage Multi-Agent Reasoning & Schema Contracts (`agents.py`)

Separating market diagnosis from trade construction prevents a single prompt from rationalizing weak setups:

1. **Stage 1 (`Analyst`):** Classifies macro regime, momentum alignment, key levels, and risk flags into a strict Pydantic schema.
2. **Stage 2 (`Strategist`):** Evaluates the analyst report alongside operator Strategy Notes to propose `BUY`, `SELL`, or `HOLD` with explicit entry, stop-loss, and take-profit levels.

```python
class TradeSignal(BaseModel):
    side: Literal["BUY", "SELL", "HOLD"]
    confidence: float = Field(ge=0.0, le=1.0)
    entry_price: float = Field(gt=0.0)
    stop_price: float = Field(gt=0.0)
    target_price: float = Field(gt=0.0)
```

---

## 4. Deterministic Risk Gatekeeper (`risk.py`)

Every non-`HOLD` proposal passes sequentially through nine deterministic gates before reaching the broker adapter:

1. **Action Gate:** Exits cleanly on `HOLD` proposals with zero broker calls.
2. **Daily Drawdown Halt:** Blocks new entries when intraday equity loss reaches `2.0%`.
3. **Concurrency Cap:** Enforces at most `3` simultaneous open positions across the watchlist.
4. **Cooldown Timer:** Prevents re-entering the same symbol within `60` minutes of a prior trade.
5. **Macro Regime Filter:** Blocks `BUY` signals below the `1h` `EMA-200` and blocks `SELL` entries above `EMA-200`.
6. **Asset-Class Short Guard:** Disables short entries on spot crypto pairs (`BTC/USD`, `ETH/USD`, `SOL/USD`).
7. **Stop-Loss Floor Clamping:** Widens stops narrower than `3.0%` (stocks) or `5.0%` (crypto) *before* calculating Risk/Reward.
8. **Risk/Reward Gate:** Rejects setups whose clamped reward-to-risk ratio falls below `1.50x`.
9. **Position Sizing:** Caps order notional at `5.0%` of total equity and `95.0%` of available buying power.

```python
min_floor = limits.crypto_stop_floor if is_crypto else limits.stock_stop_floor
clamped_stop = min(signal.stop_price, entry * (1.0 - min_floor))
rr_ratio = (signal.target_price - entry) / (entry - clamped_stop)
if rr_ratio < limits.min_rr_multiple:
    return RiskVerdict(approved=False, reason="R/R below 1.50x after stop floor")
```

---

## 5. Execution, Idempotent Ledger & Shadow Sentiment (`broker.py`, `ledger.py`, `sentiment.py`)

- **Broker Routing (`broker.py`):** Submits whole-share `BRACKET` orders for US equities and fractional `GTC` notional orders for spot crypto, backed by a `60`-second software bracket monitor in `runner.py`.
- **SQLite Idempotency (`ledger.py`):** Uses `PRAGMA journal_mode=WAL` and a composite `UNIQUE(broker_symbol, timeframe, candle_timestamp_utc)` constraint so restarts never duplicate orders.
- **Point-in-Time Shadow Sentiment (`sentiment.py`):** Queries news headlines strictly bounded by `end=candle_timestamp_utc` inside isolated `try/except` blocks so feed timeouts never interrupt trade logging.
```python
# --- src/broker.py, src/ledger.py & src/sentiment.py ---

# 1. Equity whole-share bracket vs. crypto fractional notional execution (src/broker.py)
if asset_type == "stock":
    order_req = MarketOrderRequest(
        symbol=broker_symbol,
        qty=max(1, int(decision.qty)),
        side=order_side,
        time_in_force=TimeInForce.DAY,  # Phase 6: upgrading to TimeInForce.GTC + 60s guard
        order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=round(decision.final_take_profit, 2)),
        stop_loss=StopLossRequest(stop_price=round(decision.final_stop_loss, 2)),
    )
else:
    order_req = MarketOrderRequest(
        symbol=broker_symbol,
        notional=round(decision.notional_usd, 2),
        side=order_side,
        time_in_force=TimeInForce.GTC,
    )

# 2. Idempotent SQLite cycle check & WAL connection (src/ledger.py)
def was_candle_processed(self, broker_symbol: str, timeframe: str, candle_ts: str) -> bool:
    row = self.conn.execute(
        """SELECT 1 FROM cycle_logs
           WHERE broker_symbol = ? AND timeframe = ? AND candle_timestamp_utc = ?""",
        (broker_symbol, timeframe, candle_ts),
    ).fetchone()
    return row is not None

# 3. Point-in-time news clamping to prevent look-ahead bias (src/sentiment.py)
def fetch_point_in_time_headlines(symbol: str, as_of_utc: datetime, lookback_hours: int = 12) -> list[str]:
    start_utc = as_of_utc - timedelta(hours=lookback_hours)
    req = NewsRequest(symbols=symbol, start=start_utc, end=as_of_utc, limit=8)
    return [article.headline for article in news_client.get_news(req).news]
# 4. Main orchestration loop tying all gates together (src/runner.py)
def process_single_asset(asset: AssetConfig, broker: BrokerAdapter, ledger: TradeLedger, timeframe: str = "1h") -> str:
    if not broker.is_asset_tradable_now(asset.asset_type):
        return f"[SKIP] {asset.broker_symbol}: Market closed."
    snapshot = fetch_market_snapshot(asset.data_symbol, asset.asset_type, interval=timeframe)
    if ledger.was_candle_processed(asset.broker_symbol, timeframe, snapshot.candle_timestamp_utc):
        return f"[DEDUP] {asset.broker_symbol}: Candle already evaluated."
    report = run_analyst_agent(snapshot)
    proposal = run_strategist_agent(snapshot, report)
    decision = evaluate_trade_risk(proposal, broker.get_account_state(), snapshot, asset.asset_type, ledger, LIMITS)
    exec_result = broker.execute_order(...) if decision.approved else None
    shadow = evaluate_shadow_sentiment(..., candle_timestamp_utc=snapshot.candle_timestamp_utc)
    ledger.log_cycle(..., sentiment_score=shadow.sentiment_score, sentiment_summary=shadow.summary)
```

---

## 6. Walk-Forward Backtester, Strategy Optimizer & UI (`backtest.py`, `optimizer.py`, `app.py`)

`backtest.py` replays historical bars using the identical indicator pipeline and `0.20%` round-trip fee/slippage drag (`0.10%` per side) across a strict **70% In-Sample Train / 30% Out-of-Sample Validation** split. `optimizer.py` persists validated per-symbol parameter profiles and operator Strategy Notes inside `data/best_strategy.json`, while `app.py` renders a two-tab Streamlit control center with live telemetry, candlestick stop/target overlays, and CSV exports.

```python
# --- src/backtest.py & src/optimizer.py ---

# 1. Strict 70% Train / 30% Out-of-Sample Validation with 10 bps/side fee drag (src/backtest.py)
split_idx = int(len(bars) * 0.70)
train_bars, val_bars = bars.iloc[:split_idx], bars.iloc[split_idx:]
train_stats = simulate_bars(train_bars, candidate_params, fee_bps=10.0)
val_stats = simulate_bars(val_bars, candidate_params, fee_bps=10.0)

# 2. Persist validated per-symbol strategy profile & operator notes (src/optimizer.py)
if val_stats.profit_factor > 1.25 and val_stats.trades >= 5:
    profiles[broker_symbol] = {
        "params": candidate_params.model_dump(),
        "out_of_sample_pf": round(val_stats.profit_factor, 2),
        "strategy_notes": operator_notes.strip(),
    }
    Path("data/best_strategy.json").write_text(json.dumps(profiles, indent=2))
```

---

## 7. Live Forward-Test Findings & Phase 6 Hardening Roadmap (`feat/phase6-studio`)

Running `main` untouched during live paper forward testing surfaced four concrete engineering lessons queued for Phase 6 hardening:

- **Asymmetric Short Pyramiding (`risk.py`, `coordinator.py`):** `BUY` orders checked existing holdings, whereas `SELL` orders lacked a same-direction short guard, allowing repeated entries across `60`-minute cooldowns. Phase 6 adds a cumulative `5.0%` per-symbol exposure cap, a `20.0%` global exposure ceiling, and a same-direction pyramiding lock.
- **Overnight Equity Bracket Expiration (`broker.py`, `runner.py`):** Equity `DAY` brackets expire at `16:00 ET` on multi-day holds. Phase 6 upgrades equity brackets to `GTC` and extends the `60`-second software bracket guard across both equities and crypto.
- **`HOLD` Price Schema Validation & Raw Audit Persistence (`agents.py`, `ledger.py`):** Relaxing `HOLD` price fields (`ge=0.0` with `current_price` fallback) prevents validation drops when `HOLD` emits `0.0`, while persisting raw `proposal_json` and a `<= 0.75%` single-trade equity risk cap strengthens auditability.
- **Deterministic Offline Testing & UI Safeguards (`tests/`, `app.py`):** Adds `pytest` failure suites (`monkeypatch` broker/Ollama mocks), read-only forward-test evaluation scripts, multi-model Ollama routing (`data/agent_config.json`), and a two-step `@st.dialog` modal before manual position liquidation.

---

## 8. 5-Minute Quick-Start & Local Verification

```bash
# 1. Clone repository and activate Python 3.11+ environment
git clone https://github.com/rjayrms/agentic-trading-assistant.git
cd agentic-trading-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Pull local Ollama model and verify endpoint
ollama pull gemma4:12b
curl http://localhost:11434/api/tags

# 3. Configure Alpaca Paper credentials and run single verification scan
copy .env.example .env
python -m src.runner --timeframe 1h
streamlit run app.py
```

---

## 9. Reference Workstation & Local Inference Environment

- **CPU & Memory:** AMD Ryzen 9 9950X3D | 64 GB DDR5 RAM
- **GPU & Storage:** NVIDIA GeForce RTX 5080 (16 GB VRAM) | NVMe SSD
- **Inference Latency:** `~1–3 seconds` per structured JSON pass (`gemma4:12b`, `temperature=0.0`), with lower-VRAM portability down to `12 GB` GPUs or lighter `gemma4:4b` models.

---

## 10. Glossary of Engineering & Quantitative Terms

- **ATR (Average True Range):** Volatility indicator measuring average price range over `14` bars, used to calibrate stop distances and volatility-scaled sizing.
- **Basis Points (bps):** Financial unit equal to `0.01%` (`10 bps = 0.10%`), used in `backtest.py` to model realistic per-side trading fees and slippage.
- **Bracket Order:** Entry order paired with linked stop-loss and take-profit exit legs so downside risk is capped automatically upon fill.
- **Circuit Breaker (Deterministic Risk Gate):** Hard-coded Python validation rule that blocks or modifies trades independently of LLM confidence.
- **Closed-Bar Evaluation:** Slicing off the active incomplete candle (`iloc[:-1]`) so indicators and decisions rely exclusively on finalized prices.
- **EMA-200 (200-Period Exponential Moving Average):** Long-term trend filter separating bullish regimes (price above `EMA-200`) from bearish regimes (price below `EMA-200`).
- **GTC vs. DAY (Time-in-Force):** Order expiration policies; `DAY` cancels unfilled or resting child bracket orders at `16:00 ET` market close, whereas `GTC` (Good-Til-Canceled) remains active across sessions.
- **Idempotency:** Guarantee that re-running a cycle on the same `(symbol, timeframe, candle_timestamp)` never submits duplicate broker orders.
- **Out-of-Sample Validation:** Testing tuned parameters on an unseen `30%` holdout slice after optimizing on the initial `70%` training slice to detect overfitting.
- **Point-in-Time Clamping:** Restricting historical news queries to `end=candle_timestamp_utc` so sentiment evaluation never peeks at future headlines.
- **Profit Factor:** Ratio of gross winning trade dollars to gross losing trade dollars (`> 1.0` indicates net profitability; `optimizer.py` requires `> 1.25` out-of-sample).
- **Pydantic Schema Validation:** Runtime Python data-validation library that enforces strict field types, numeric bounds, and literal enums on every LLM output and risk threshold before execution.
- **Pyramiding:** Adding multiple positions in the same direction on an asset already held, increasing concentrated exposure if uncapped.
- **Risk/Reward Ratio (R/R):** Potential profit distance (`|target - entry|`) divided by stop-loss risk distance (`|entry - stop|`), enforced at `>= 1.50x` after stop clamping.
- **RSI-14 (Relative Strength Index):** Momentum oscillator (`0–100`) calculated over `14` periods to identify overbought (`> 70`) or oversold (`< 30`) price conditions.
- **Shadow Mode:** Running a new scoring module in production to log telemetry without allowing it to trigger or block live orders until validated.
- **Structured Output (Schema-Constrained Decoding):** Forcing an LLM to emit JSON conforming strictly to a predefined JSON Schema (`model_json_schema()`) at `temperature=0.0` so responses parse deterministically without regex scraping.
- **WAL Mode (Write-Ahead Logging):** SQLite concurrency configuration allowing simultaneous dashboard/monitor reads alongside ledger writes without database lock errors.

---

## Copyright & Usage

Copyright © 2026 Ralph Justin Ramos. All Rights Reserved.  
Published publicly for **portfolio, educational, and architectural review purposes only**. No license is granted to copy, modify, distribute, or use this software or documentation for commercial or production purposes without prior written permission from the author.
