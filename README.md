# 📈 Agentic Multi-Asset Trading Assistant

A local-first, autonomous paper-trading and backtesting system for **US Equities and Crypto** powered by **Ollama** (`gemma4:12b`), deterministic Python risk circuit breakers, and the **Alpaca Trading API**.

> **Disclaimer:** Engineered strictly for quantitative software architecture, historical backtesting, and simulated paper trading—not financial or investment advice.

---

## 🖥️ Dashboard Previews

### Live Paper Execution & Market Telemetry
![Live Paper Execution & Market Telemetry](docs/ui_live_telemetry1.png)

### Autonomous Cycle Audit Log & Agent Rationale
![Autonomous Cycle Audit Log & Agent Rationale](docs/ui_audit_log.png)

### Per-Symbol Strategy Optimizer & Backtest Lab
![Per-Symbol Strategy Optimizer & Backtest Lab](docs/ui_optimizer_lab.png)

---

## 🎯 Problem & Motivation

Automated trading prototypes often fail in three predictable ways:

* **Unbounded LLM Execution Risk:** Allowing an LLM to submit raw broker orders without deterministic sizing, stop-loss floors, or position caps exposes portfolios to erratic behavior.
* **Overfitting on Historical Noise:** Tuning indicator parameters blindly on a single dataset creates curve-fitted strategies that collapse on unseen market regimes.
* **Lack of Auditability & Idempotency:** Polling loops without deduplication or persistent state logs risk duplicate orders on restarts and provide zero visibility into why a trade was taken or rejected.

This project addresses all three constraints with a **local-first, multi-agent pipeline** that pairs structured LLM reasoning (`gemma4:12b`) with hard-coded Pydantic circuit breakers, a tamper-evident SQLite audit ledger, and out-of-sample backtest validation.

---

## 🎯 Key Features

* **100% Local & Configurable Multi-Agent Reasoning (`src/agents.py`):** Decouples **Analyst** (market regime & momentum synthesis) and **Strategist** (`BUY`/`SELL`/`HOLD` JSON proposals) roles via **Ollama** (`gemma4:12b`, `temperature=0.0`), with per-role model routing ready for multi-model scaling.
* **Unified Multi-Timeframe Stocks & Crypto Data Engine (`src/data.py`):** Normalizes equity (`SPY`, `NVDA`) and crypto (`BTC-USD` -> `BTC/USD`, `ETH/USD`, `SOL/USD`) tickers across `5m`, `15m`, `30m`, `1h`, and `1d` bar intervals with automatic `yfinance` lookback mapping (`INTERVAL_DEFAULT_PERIODS`) and deterministic indicators (`RSI-14`, `EMA-20/50/200`, `MACD`, `ATR-14`, volume ratio).
* **Deterministic Risk Circuit Breakers & Macro Regime Gate (`src/risk.py`):** Enforces hard-coded Python guardrails before any order reaches the broker—including an `EMA-200` macro trend gate (blocking counter-trend buys below `EMA-200` and short entries above `EMA-200`), equity-only short bracket execution (matching Alpaca spot crypto long-only rules), asset-specific stop-loss floors (`3%` stocks / `5%` crypto), max 5% position sizing, 3-position concurrency cap, 2% daily drawdown kill-switch, 1.5x minimum Risk/Reward ratio, and 60-minute symbol cooldowns.
* **Alpaca Paper Execution & 60-Second Crypto Software Brackets (`src/broker.py`, `src/runner.py`):** Submits equity bracket orders (`OrderClass.BRACKET` with server-side stop-loss and take-profit legs) and spot crypto GTC orders via `alpaca-py` (with `local_dry_run` fallback), paired with a `60-second` background software bracket monitor (`enforce_crypto_software_brackets`) that automatically flattens open crypto positions when stored `SL`/`TP` levels are breached.
* **Idempotent SQLite Audit Ledger & Shadow Telemetry (`src/ledger.py`, `src/sentiment.py`):** Logs every evaluated candle (`UNIQUE(broker_symbol, timeframe, candle_timestamp_utc)`) along with read-only point-in-time news/macro sentiment scores (`sentiment_score`, `sentiment_summary`) for Phase 6 validation, preventing duplicate orders on restart while keeping every decision exportable to `.csv`.
* **Per-Symbol Backtest Optimizer & Strategy Notes (`src/backtest.py`, `src/optimizer.py`):** Evaluates candidate `StrategyParams` across a strict **70% Train / 30% Out-of-Sample Validation** split (accounting for `0.20%` round-trip fee/slippage drag) and persists independent per-symbol profiles and operator notes inside `data/best_strategy.json`.
* **Two-Tab Streamlit Control & Live Stream UI (`app.py`):** Combines a **Live Paper Execution & Telemetry** view (in-app `BackgroundScheduler` auto-run toggle, optional `30s` live-stream fragment auto-refresh with `60s` cached chart fetches, decoupled chart/agent timeframes, live Alpaca positions, manual position flattening, active-trade Plotly candlestick overlays, and `.csv` audit exports) with a persistent **Strategy Optimizer & Backtest Lab** to inspect per-symbol profiles, edit Strategy Notes injected into `gemma4:12b`, and launch new optimization runs from the browser.
---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Market Data (yfinance • Stocks & Crypto)"] --> B["src/data.py • Technical Indicators"]
    B --> C["src/agents.py • Analyst & Strategist (gemma4:12b)"]
    C --> D["src/risk.py • Deterministic Circuit Breakers"]
    D -- "Approved" --> E["src/broker.py • Alpaca Paper / Dry-Run"]
    D -- "Rejected / Hold" --> F[("src/ledger.py • SQLite Audit Log")]
    E --> F
    E -. "60s SL/TP Guard" .-> G["src/runner.py • Software Bracket Monitor"]
    G --> E
    F --> H["app.py • Streamlit & Plotly Dashboard"]

    I["Historical OHLCV (70% Train / 30% Val)"] --> J["src/backtest.py • Fee-Adjusted Simulator"]
    J <--> K["src/optimizer.py • LLM Parameter Search"]
    K --> L["data/best_strategy.json"]
    L -.-> C
    M["News & Macro Feeds (Alpaca • yfinance • F&G)"] --> N["src/sentiment.py • Shadow Scorer (gemma4:12b)"]
    N -. "Read-Only Telemetry" .-> F

```

- 📖 **[Engineering Notes & Design Decisions](docs/ENGINEERING_NOTES.md)** — Deep dive into deterministic risk guardrails, LLM schema clamping, software brackets, fee-adjusted backtesting, and out-of-sample validation.
- 📘 **[Complete System Architecture & Engineering Guide (PDF)](docs/Agentic_Trading_Assistant_Engineering_Guide.pdf)** — Full reference manual with vector architecture diagrams, module walkthroughs, Pydantic contracts, and Phase 6 hardening roadmap.

---

## 📊 Backtest & Optimization Benchmarks

Evaluated across 1-year (`BTC-USD`, `ETH-USD`, `SOL-USD`) and 2-year (`SPY`, `NVDA`) hourly (`1h`) bars using a strict **70% In-Sample (Train) / 30% Out-of-Sample (Validation)** split with `0.10%` simulated fee/slippage per side (`0.20%` round-trip):

| Asset | Baseline Out-of-Sample Return (Long-Only, No EMA-200) | New Out-of-Sample Return (`EMA-200` + Equity Shorts) | New Out-of-Sample Profit Factor | Validation Status |
| :--- | :--- | :--- | :--- | :--- |
| **`NVDA` (`2y @ 1h`)** | `-0.06%` (`0.81` PF, 3 trades) | **`+1.66%`** (`44.44%` win rate, 36 trades) | **`1.87`** (`1.52` Sharpe) | **✅ Positive Holdout (`1.87` PF; forward test active)** |
| **`SPY` (`2y @ 1h`)** | `-0.54%` (`0.00` PF, 9 trades) | **`+0.21%`** (`28.57%` win rate, 7 trades) | **`1.57`** (`0.44` Sharpe) | **✅ Positive Holdout (7 trades; forward test active)** |
| **`BTC-USD` (`1y @ 1h`)** | `-0.51%` (`0.24` PF, 8 trades) | **`-0.28%`** (`0.29%` max DD, 7 trades) | `0.39` | ⚠️ Holdout loss cut ~45% (long-only spot) |
| **`ETH-USD` (`1y @ 1h`)** | `-1.34%` (`0.00` PF, 10 trades) | **`-0.48%`** (`0.48%` max DD, 6 trades) | `0.33` | ⚠️ Holdout loss cut **64%** (long-only spot) |
| **`SOL-USD` (`1y @ 1h`)** | N/A (Added in v2) | **`-0.46%`** (`+2.14%` Train, `1.70` Train PF) | `0.34` | ⚠️ Strong Train PF (`1.70`); capped holdout DD (`0.46%`) |

---

## 🚀 Roadmap & Progress

* [x] **Phase 1 — Data & Audit Foundation:** Multi-asset OHLCV engine and idempotent SQLite ledger (`config.py`, `data.py`, `ledger.py`).
* [x] **Phase 2 — Multi-Agent Reasoning & Guardrails:** Pydantic-enforced `gemma4:12b` agents, `EMA-200` regime filter, equity-only shorting, and asset-class stop floors (`agents.py`, `risk.py`).
* [x] **Phase 3 — Broker, Software Brackets & Scheduler:** Alpaca Paper bracket/GTC execution, `60s` software SL/TP monitor for spot crypto, dry-run fallback, and `APScheduler` runner (`broker.py`, `runner.py`).
* [x] **Phase 4 — Monitoring & Live Stream UI:** Streamlit dashboard with live positions, decoupled chart/agent timeframes, `30s` live-stream fragment auto-refresh, active-trade Plotly candlestick overlays, and `.csv` audit exports (`app.py`).
* [x] **Phase 5 — Backtester & Strategy Optimizer:** Fee-adjusted 70/30 train/validation simulator, per-symbol strategy storage, and human-in-the-loop Strategy Notes (`backtest.py`, `optimizer.py`).
* [ ] **Phase 6 (Planned) — Modular Multi-LLM Studio & Portfolio Scaling:**
  * [ ] **Dynamic Ollama Model Router & Reproducibility Snapshots (`data/agent_config.json`):** Select locally pulled Ollama models per role (`Analyst`, `Strategist`, `Sentiment`, `Portfolio Coordinator`) directly from the UI and persist `models_used`, prompt/strategy versions, and active `risk_limits` metadata in SQLite for full audit reproducibility and A/B benchmarking.
  * [ ] **Plug-and-Play Specialist Agents:** Add, remove, or toggle custom specialist agents (e.g., *Volatility & Breakout Guard*, *Altcoin Momentum Specialist*) through a standardized interface with asset-class scoping (`stock`, `crypto`, `all`).
  * [ ] **Deterministic Portfolio Slot & Correlation Coordinator:** Batch-rank competing trade proposals deterministically when multiple assets trigger simultaneously so scarce position slots prioritize high Risk/Reward, enforce per-symbol cumulative exposure caps (preventing unintended pyramiding across cooldown windows), and limit cross-asset correlation.
  * [ ] **VRAM-Aware Two-Stage Batch Inference:** Group Stage 1 (Analyst + Specialists) and Stage 2 (Strategist) passes across expanded watchlists (equities, altcoins, and high-volatility tiers) to minimize GPU model-swapping latency.
  * [ ] **News & Social Sentiment Specialist + Live Catalyst Feed (`src/sentiment.py`, `app.py`):** Currently collecting point-in-time Alpaca/Yahoo Finance headlines and Crypto Fear & Greed telemetry in **read-only shadow mode** inside SQLite without affecting live forward-test trades; will graduate to a gated Specialist Agent with deterministic veto thresholds alongside a cached live news/sentiment feed panel in Streamlit once out-of-sample shadow data is validated.
  * [ ] **Overnight `GTC` Brackets & Universal Software Backstop (`src/broker.py`, `src/runner.py`):** Upgrade equity bracket orders from `TimeInForce.DAY` to `TimeInForce.GTC` so child stop-loss/take-profit legs survive overnight closes, paired with a universal 60-second software bracket monitor covering both equities and spot crypto.


---

## ⚙️ Local Setup

### 1. Prerequisites
* Python 3.11+ and [Ollama](https://ollama.com) with `gemma4:12b` pulled:
  ```powershell
  ollama pull gemma4:12b
  ```
* **Hardware Context:** Developed and benchmarked locally on an **AMD Ryzen 9 9950X3D**, **64GB DDR5 RAM**, and an **NVIDIA RTX 5080 (16GB VRAM)** running `gemma4:12b` via Ollama (~1–3s per structured agent pass, with ample system memory for fast Ollama model caching and parallel backtests). Any CUDA/Metal GPU with **12GB+ VRAM** and **16GB–32GB RAM** can run `gemma4:12b` comfortably, or you can swap in lighter Ollama models (e.g., `gemma4:4b`) in `src/config.py` for lower-VRAM setups.


### 2. Installation & Dashboard Launch
```powershell
git clone https://github.com/rjayrms/agentic-trading-assistant
cd agentic-trading-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### 3. Optional CLI Modes
* **Single Watchlist Scan (Custom Timeframe):** `python -m src.runner --timeframe 15m`
* **Continuous Scheduled Loop:** `python -m src.runner --loop --interval 60 --timeframe 1h`
* **Strategy Optimizer:** `python -m src.optimizer`

---

## 📁 Project Structure

```text
agentic-trading-assistant/
├── app.py                      # Two-tab Streamlit & Plotly dashboard + Auto-Run & Live Stream UI
├── launch_trading_app.bat      # One-click Windows desktop launcher (binds 0.0.0.0)
├── requirements.txt            # Python dependencies
├── docs/
│   ├── ENGINEERING_NOTES.md    # Architectural trade-offs & benchmark analysis
│   ├── ui_live_telemetry1.png  # Live paper execution & candlestick chart preview
│   ├── ui_audit_log.png        # SQLite cycle audit log & rationale preview
│   └── ui_optimizer_lab.png    # Per-symbol strategy optimizer & notes preview
├── data/
│   ├── best_strategy.json      # Per-symbol learned parameters & operator strategy notes (gitignored)
│   └── trade_ledger.db         # Local SQLite audit database (gitignored)
└── src/
    ├── config.py               # Env settings, 5-asset watchlist, models & 3%/5% risk limits
    ├── data.py                 # Unified stock/crypto OHLCV & indicator fetcher (EMA-200)
    ├── ledger.py               # SQLite audit log, candle deduplication & active-trade lookup
    ├── agents.py               # Ollama Analyst & Strategist JSON agents
    ├── risk.py                 # Deterministic circuit breakers & EMA-200 regime gate
    ├── broker.py               # Alpaca Paper API & dry-run execution adapter
    ├── runner.py               # Autonomous cycle, 60s crypto SL/TP guard & APScheduler runner
    ├── sentiment.py            # Point-in-time news/macro collector & shadow sentiment scorer
    ├── backtest.py             # Fee-adjusted historical bar simulator
    └── optimizer.py            # Per-symbol Train/Validation parameter search loop
```

## 📄 Copyright & Usage

Copyright © 2026 Ralph Justin Ramos. All Rights Reserved.

This repository and its accompanying Engineering Guide are published publicly for **portfolio, educational, and architectural review purposes only**. No license is granted to copy, modify, distribute, or use this software or its documentation for commercial or production purposes without prior written permission from the author.
