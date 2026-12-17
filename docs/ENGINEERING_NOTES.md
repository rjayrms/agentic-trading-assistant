# 🧠 Engineering Notes & Design Decisions

This document outlines the architectural trade-offs, failure modes encountered during development, and deterministic safeguards built into the **Agentic Multi-Asset Trading Assistant**.

---

## 1. Separating Probabilistic LLM Reasoning from Deterministic Risk Guardrails

* **Problem:** Large Language Models excel at synthesizing multi-indicator context into structured hypotheses, but they should never be trusted to enforce hard capital preservation rules, calculate position sizes, or verify portfolio state. During live testing, `gemma4:12b` proposed a high-confidence `SELL` order (`0.82`) on `SPY` when no long position was held—which would have opened an unintended short position if sent directly to a broker.
* **Design Solution:** The LLM layer (`src/agents.py`) is strictly restricted to outputting a Pydantic-validated `TradeProposal` (`BUY`, `SELL`, or `HOLD`) with `temperature=0.0`. Every proposal passes through `evaluate_trade_risk()` in `src/risk.py`, which enforces hard Python invariants before order routing:
  * **Asset-Aware Directional Enforcement:** Initially enforced strict long-only exits (`SELL` rejected unless held) in v1, and evolved in v2 (see Section 8) to distinguish closing existing long positions from opening authorized short bracket entries on marginable US equities (`price < ema_200`) while rejecting unauthorized short exposure on long-only spot crypto (`BTC/USD`, `ETH/USD`, `SOL/USD`).
  * **Position Sizing & Concurrency Caps:** Hard-caps single-trade allocation at `5%` of portfolio equity and blocks new entries when `open_positions_count >= 3`.
  * **Risk/Reward & Stop-Loss Floors:** Automatically rejects setups with a Risk/Reward ratio below `1.5x` and clamps stop-loss distances to a `3%` maximum floor.
  * **Daily Drawdown Kill-Switch:** Halts all new trade approvals if intraday equity drawdown reaches `-2.0%`.

---

## 2. Resolving LLM Parameter Overshoot in the Self-Improvement Loop

* **Problem:** During Phase 5 optimization runs (`src/optimizer.py`), `gemma4:12b` correctly diagnosed that tight take-profit targets on hourly crypto bars were losing to fee drag, and repeatedly attempted to set `atr_tp_mult` between `6.5` and `7.5`. Because the initial Pydantic schema enforced `le=6.0`, iterations 4 through 12 repeatedly threw `ValidationError` exceptions without recording feedback into the optimization history.
* **Design Solution:**
  1. **Expanded Parameter Bounds:** Widened `atr_tp_mult` to `[1.0, 12.0]` and `atr_stop_mult` to `[0.5, 6.0]` in `StrategyParams` to accommodate multi-day trend swings on `1h` bars.
  2. **Deterministic Pre-Validation Clamping:** Added range clamping (`max/min`) and relational invariant checks (`ema_slow >= ema_fast + 15`, `rsi_entry_max >= rsi_entry_min + 10`) on the raw JSON dictionary before `StrategyParams.model_validate()` executes. This eliminated validation stalls and allowed all 12 optimization iterations to complete cleanly.

---

## 3. Accounting for Fee Drag & Overfitting in Historical Backtests

* **Problem:** A naive backtest without realistic friction can make high-frequency hourly strategies look profitable on paper while losing money in live execution. On `1h` `BTC-USD` data, the baseline strategy executed `141` trades and lost `-1.20%` (`0.75` Profit Factor) largely due to round-trip fee and slippage drag.
* **Design Solution:**
  * **Realistic Transaction Costs:** Embedded a `0.10%` per-side (`0.20%` round-trip) fee and slippage penalty directly into `run_backtest()` (`src/backtest.py`).
  * **Strict 70/30 Train vs. Out-of-Sample Validation Split:** The optimizer scores candidates exclusively on the 70% Train window—where `gemma4:12b` reduced trade frequency from `141` to `21` high-conviction trades and improved Train return to `+0.88%` (`1.59` Profit Factor)—and evaluates the winning configuration on the unseen 30% holdout window (`-0.35%`).
  * **Explicit Verification Flagging:** Rather than hiding holdout drawdown, `data/best_strategy.json` persists `"out_of_sample_verified": false` whenever validation returns remain negative, giving downstream agents and operators full transparency into regime sensitivity.

---

## 4. Asset-Agnostic Broker Normalization & Idempotent State Tracking

* **Problem:** US equities and cryptocurrencies differ in ticker conventions (`BTC-USD` vs. `BTC/USD`), trading schedules (US market hours vs. 24/7), fractional precision, and supported bracket order legs. Additionally, scheduled polling loops (`APScheduler`) risk submitting duplicate orders if restarted within the same candle interval.
* **Design Solution:**
  * **Unified Broker Adapter (`src/broker.py`):** Normalizes asset metadata in `src/config.py`, checks US market hours via Alpaca's `get_clock()` only for equities, routes `OrderClass.BRACKET` orders (with server-side stop-loss and take-profit legs) for stocks, routes `GTC` market orders for crypto, and degrades gracefully to `local_dry_run` mode when API keys are absent.
  * **SQLite Candle Deduplication (`src/ledger.py`):** Enforces a `UNIQUE(broker_symbol, timeframe, candle_timestamp_utc)` constraint alongside a configurable `60-minute` symbol cooldown, guaranteeing idempotent execution across restarts and full `.csv` auditability.

---

## 5. Human-in-the-Loop Strategy Inspection via Two-Tab Telemetry UI

* **Problem:** Running optimization scripts purely in the CLI makes it easy to lose track of whether `data/best_strategy.json` is stale, which symbol/timeframe generated it, or whether it passed out-of-sample holdout validation.
* **Design Solution:** Split `app.py` into dedicated **Live Paper Execution & Telemetry** and **Strategy Optimizer & Backtest Lab** tabs. Operators can verify `out_of_sample_verified` status, compare Train vs. Validation metrics side-by-side, inspect `gemma4:12b`'s optimization rationale, and trigger bounded parameter searches directly from the browser before live paper cycles consume the updated rules.

---

## 6. Multi-Timeframe Support (`5m`–`1d`) & Intraday Lookback Clamping

* **Problem:** Supporting sub-hourly intervals (`5m`, `15m`, `30m`) alongside `1h` and `1d` introduces upstream API constraints—specifically, `yfinance` restricts sub-hourly historical queries to a maximum 60-day lookback window and raises empty-data errors if a user requests `6mo`, `1y`, or `2y` on a 15-minute chart.
* **Design Solution:**
  * **Interval-Aware Default Lookbacks (`src/data.py`):** Added `INTERVAL_DEFAULT_PERIODS` so live watchlist scans (`period=None`) automatically fetch appropriate warmup windows (`7d` for `5m`, `14d` for `15m`, `30d` for `30m`, `60d` for `1h`, `1y` for `1d`).
  * **Automatic Sub-Hourly Clamping (`src/backtest.py`):** Added `SUB_HOURLY_INTERVALS` guard logic inside `load_train_val_data()` to automatically clamp long lookback requests (`6mo`–`2y`) to `"60d"` whenever `5m`, `15m`, or `30m` is selected in the Optimizer Lab, paired with dynamic chart window scaling (`5d` / `14d` / `6mo`) in `app.py`.
  
  ---

## 7. In-App Background Scheduling, Per-Symbol Profiles & Strategy Notes

* **Problem:** Running scheduled trading loops required launching a separate terminal process (`python -m src.runner --loop`), while storing a single global `best_strategy.json` meant optimizing `NVDA` overwrote `SPY` or `BTC-USD` parameters. Additionally, operators needed a way to pass qualitative regime context (e.g., earnings or macro events) to the Strategist agent without editing Python source code.
* **Design Solution:**
  * **Singleton Background Scheduler (`app.py`):** Cached an `APScheduler` `BackgroundScheduler` via `@st.cache_resource` so Streamlit UI reruns never spawn duplicate threads, enabling a one-click **Enable Background Auto-Run** toggle and interval selector directly in the sidebar.
  * **Per-Symbol Profile Store & Auto-Migration (`src/optimizer.py`, `src/agents.py`):** Upgraded `data/best_strategy.json` to store independent configurations keyed by ticker (`strategies[symbol]`) with automatic migration from legacy single-symbol files, ensuring `run_strategist_agent()` loads the exact parameters matching `snapshot.data_symbol`.
  * **Human-in-the-Loop Strategy Notes (`app.py`, `src/agents.py`):** Added a per-symbol Strategy Notes editor in the Optimizer Lab tab (`update_strategy_notes()`) that appends operator guidance directly into the Strategist's prompt context.

  ---

## 8. Macro `EMA-200` Regime Gate & Realistic Equity-Only Shorting

* **Problem:** Early long-only backtests using only `EMA-20` and `EMA-50` suffered heavy Out-of-Sample Validation losses (`-0.54%` on `SPY` with `0/9` wins, `-1.34%` on `ETH-USD` with `0/10` wins) because short-term bounces above `EMA-50` inside broader bear markets triggered counter-trend `BUY` entries. However, enabling unrestricted shorting across all assets would create unrealistic backtest results for `BTC/USD` and `ETH/USD`, since Alpaca's spot crypto API does not support short selling.
* **Design Solution:**
  * **Macro `EMA-200` Trend Gate (`src/data.py`, `src/risk.py`, `src/backtest.py`):** Added `ema_200` across indicators, risk checks, and backtests—requiring `price > ema_200` for `BUY` orders and `price < ema_200` for short `SELL` orders.
  * **Broker-Aligned Bidirectional Rules (`src/backtest.py`, `src/risk.py`, `src/broker.py`):** Enabled short bracket orders (`OrderSide.SELL` with `OrderClass.BRACKET`) exclusively on marginable US stocks (`SPY`, `NVDA`) while keeping spot crypto (`BTC/USD`, `ETH/USD`) long-only.
  * **Empirical Impact:** Out-of-Sample Validation turned positive on both `NVDA` (`-0.06%` -> **`+1.66%`**, `1.87` Profit Factor) and `SPY` (`-0.54%` -> **`+0.21%`**, `1.57` Profit Factor), while holdout drawdown on `ETH-USD` was cut by **64%** (`-1.34%` -> `-0.48%`).
  ---
  
---

## 9. Deterministic Software Brackets & Asset-Class Stop-Loss Floors

* **Problem:** During live paper testing, US equities (`SPY`, `NVDA`) automatically enforced stop-losses and take-profits via Alpaca's server-side `OrderClass.BRACKET`, whereas Alpaca's spot crypto API (`BTC/USD`, `ETH/USD`, `SOL/USD`) only accepts plain `MarketOrderRequest` entries without server-side bracket legs. Consequently, open crypto positions relied on future LLM cycles proposing `SELL` to exit—leaving stop-loss levels unenforced between hourly scans—while the dashboard chart overlay displayed reference levels from the most recent `HOLD` candle rather than the executed `BUY` entry. Additionally, a uniform `3%` stop-loss floor was overly tight for volatile 24/7 crypto swings compared to US equities.
* **Design Solution:**
  * **Asset-Specific Stop-Loss Floors (`src/config.py`, `src/risk.py`):** Separated `default_stop_loss_pct` (`3%` for US stocks) from `crypto_stop_loss_pct` (`5%` for spot crypto) so volatile crypto entries have room to absorb normal intraday noise while maintaining a strict hard stop floor.
  * **Deterministic Software Bracket Monitor (`src/ledger.py`, `src/runner.py`, `app.py`):** Added `get_latest_executed_trade()` in SQLite and `enforce_crypto_software_brackets()` running every `60 seconds` in `APScheduler` (as well as prior to each autonomous cycle) to automatically close any open crypto position the moment live price crosses its stored `stop_loss_price` or `take_profit_price`.
  * **Active-Trade Chart Overlay (`app.py`):** Updated the Plotly candlestick overlay to pin horizontal `Entry`, `SL`, and `TP` lines directly to the active executed trade whenever a position is held, preventing later `HOLD` reference levels from masking true exit thresholds.

---

## 10. Shadow-Mode Sentiment Telemetry & Point-in-Time Integrity (Phase 6 Prep)

* **Problem:** Injecting live news or social sentiment directly into an active paper-trading run introduces two engineering risks: (1) **Baseline Drift**, because the current 70/30 out-of-sample backtest benchmarks were validated strictly on closed-candle OHLCV and technical indicators (`EMA-200`, `RSI-14`, `MACD`), so altering the Strategist's inputs mid-forward-test breaks apples-to-apples comparison between live paper fills and historical validation; and (2) **Look-Ahead Bias**, as free historical social feeds rarely preserve exact intraday publication timestamps.
* **Design Solution:**
  * **Read-Only Shadow Collector (`src/sentiment.py`):** Evaluates point-in-time financial headlines via Alpaca `NewsClient` (with `yfinance` and Crypto Fear & Greed Index fallbacks) filtered strictly at or before `candle_timestamp_utc`.
  * **Bounded Pydantic Scoring (`gemma4:12b`):** Converts raw headlines into a validated `SentimentSnapshot` (`sentiment_score` in `[-1.0, +1.0]`, `catalyst_type`, `headline_count`, and a 1-sentence `summary`) at `temperature=0.0`.
  * **Zero Execution Coupling (`src/runner.py`, `src/ledger.py`, `app.py`):** Persists `sentiment_score` and `sentiment_summary` into `cycle_logs` (with backward-compatible SQLite `ALTER TABLE` migration) and surfaces them inside the Streamlit audit log expander and `.csv` export while leaving `run_strategist_agent()` and `evaluate_trade_risk()` untouched until sufficient shadow data is collected for Phase 6 validation.

---

## 11. Planned Phase 6 Architecture: Deterministic Arbitration, Pyramiding Guards & Reproducibility

* **Problem:** Scaling from a single-LLM loop to multiple specialist agents and configurable models introduces three engineering challenges: (1) **Resource Contention & Position Pyramiding**, where multiple assets trigger simultaneously or re-enter after a cooldown window expires; (2) **Non-Deterministic Allocation**, if an LLM is allowed to arbitrate final portfolio weights; and (3) **Audit Drift**, where changing models, prompts, or strategy JSON parameters makes historical live fills difficult to reproduce.
  * *Empirical Forward-Test Observation (December 16, 2026):* During live paper forward testing on `1h` bars, `evaluate_trade_risk()` validated individual order notional (`<= 5%` of equity) and open symbol count (`2 / 3`), but did not inspect cumulative market value already held in a ticker. Once the `60-minute` symbol cooldown expired during a persistent bearish `EMA-200` regime, consecutive hourly cycles stacked three separate short tranches on both `NVDA` (`-123` shares / `$14,798.75`, ~`14.8%` of equity) and `SPY` (`-21` shares / `$14,550.69`, ~`14.6%` of equity)—reaching ~`29.4%` combined short exposure.
  ![Unintended Short Pyramiding Case Study](case_study_pyramiding.png)
* **Design Solution:**
  * **Cumulative Per-Symbol Exposure Cap & Same-Direction Pyramiding Guard (`src/risk.py`, `src/coordinator.py`):** Enforce `abs(existing_notional) + new_notional <= max_position_pct * equity` (`5%` total per symbol) and reject new entries when `broker_symbol` already holds an open position in the same direction.
  * **Deterministic Portfolio Coordinator:** Keep final slot allocation strictly deterministic—ranking simultaneous proposals by Risk/Reward ratio and filtering high cross-asset correlation.
  * **Full Execution Reproducibility & Tri-State Risk Audits (`src/ledger.py`, `src/broker.py`):** Persist immutable `decision_id` UUIDs, deterministic `client_order_id` keys, `models_used`, active `best_strategy.json` parameters, `DEFAULT_RISK_LIMITS`, and structured Python check outcomes (`PASS` / `FAIL` / `NOT_APPLICABLE` with observed vs. permitted values) per cycle.
  * **Fail-Safe State Reconciliation:** Harden software-based crypto bracket monitoring (`enforce_crypto_software_brackets`) with startup reconciliation and stale-quote checks to ensure open positions recover cleanly after network or process interruptions.
  
  ---

## 12. Overnight Equity Bracket Expiration (`TimeInForce.DAY` vs. `GTC`) & Universal Software Backstop

* **Problem:** During live paper forward testing (December 16–17, 2026), an open short position in `SPY` (`-21` shares at `$692.25` average entry) breached its `$714.38` stop-loss level on the following morning (`$715.83`), yet the server-side stop-loss leg did not execute. Inspection of `src/broker.py` (`execute_order`) revealed that US equity bracket orders (`OrderClass.BRACKET`) were submitted with `time_in_force=TimeInForce.DAY`. While the parent `MarketOrderRequest` filled intraday, its attached `StopLossRequest` and `TakeProfitRequest` child legs automatically expired at the 4:00 PM ET market close—leaving any multi-day equity position without server-side exit protection at the next market open. Additionally, `enforce_crypto_software_brackets()` in `src/runner.py` only monitored `CRYPTO` positions.
* **Design Solution (Queued for Phase 6):**
  * **Good-Til-Canceled (`TimeInForce.GTC`) Equity Brackets (`src/broker.py`):** Update equity `MarketOrderRequest` bracket submissions from `TimeInForce.DAY` to `TimeInForce.GTC` so server-side stop-loss and take-profit legs persist across overnight sessions until triggered or canceled.
  * **Universal Software Bracket Monitor (`src/runner.py`):** Generalize `enforce_crypto_software_brackets()` into `enforce_software_brackets()` covering both long/short US equities (during regular market hours) and spot crypto (24/7) as a deterministic secondary safety net alongside broker-side orders.
  * **Regression Test Coverage (`tests/test_broker.py`):** Add a deterministic unit test asserting that all stock bracket `MarketOrderRequest` payloads enforce `TimeInForce.GTC`.






