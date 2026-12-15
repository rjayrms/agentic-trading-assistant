# 📈 Agentic Multi-Asset Trading Assistant

A local-first, autonomous paper-trading system for **US equities and crypto** powered by **Ollama** (`gemma4:12b`), deterministic Python risk guardrails, and **Alpaca**.

> **Disclaimer:** Built strictly for software engineering, backtesting, and simulated paper trading—not financial or investment advice.

## 🏗️ Architecture

```mermaid
flowchart TD
    A["Market Data (yfinance • Stocks & Crypto)"] --> B["src/data.py • Technical Indicators"]
    B --> C["src/agents.py • gemma4:12b JSON Proposals"]
    C --> D["src/risk.py • Deterministic Circuit Breakers"]
    D -- "Approved" --> E["src/broker.py • Alpaca Paper Execution"]
    D -- "Rejected / Hold" --> F[("src/ledger.py • SQLite Audit Log")]
    E --> F
```

## 🚀 Roadmap
* [x] **Phase 1:** Config (`src/config.py`), multi-asset data/indicators (`src/data.py`), and SQLite audit ledger (`src/ledger.py`).
* [x] **Phase 2:** Analyst & Strategist agents (`src/agents.py`) + deterministic risk guardrails (`src/risk.py`).
* [ ] **Phase 3 (In Progress):** Alpaca paper execution (`src/broker.py`) & autonomous scheduler (`src/runner.py`).
* [ ] **Phase 4:** Streamlit monitoring dashboard (`app.py`).

## ⚙️ Local Setup
```powershell
git clone https://github.com/rjayrms/agentic-trading-assistant
cd agentic-trading-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data
```

