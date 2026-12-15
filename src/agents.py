import json
from typing import List, Literal
import ollama
from pydantic import BaseModel, Field

from src.config import DATA_DIR, LLM_TEMPERATURE, MODELS, SETTINGS
from src.data import MarketSnapshot

class AnalystReport(BaseModel):
    """Structured technical regime and momentum assessment from the Analyst agent."""

    regime: Literal["bullish", "bearish", "ranging"]
    momentum_signal: Literal["strong_bullish", "weak_bullish", "neutral", "weak_bearish", "strong_bearish"]
    volatility_regime: Literal["low", "normal", "high"]
    key_observations: List[str] = Field(..., min_length=1, max_length=4)
    summary: str

class TradeProposal(BaseModel):
    """Structured trade proposal from the Strategist agent (subject to Python risk guardrails)."""

    broker_symbol: str
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    proposed_entry: float = Field(..., gt=0)
    proposed_stop_loss: float = Field(..., gt=0)
    proposed_take_profit: float = Field(..., gt=0)
    rationale: str

def _call_structured_llm(model_name: str, system_prompt: str, user_prompt: str, schema_cls: type[BaseModel]):
    """Invoke local Ollama with strict Pydantic JSON schema enforcement."""
    client = ollama.Client(host=SETTINGS.ollama_base_url)
    response = client.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format=schema_cls.model_json_schema(),
        options={"temperature": LLM_TEMPERATURE},
        think=False,
    )
    raw_content = response["message"]["content"]
    return schema_cls.model_validate_json(raw_content)

def run_analyst_agent(snapshot: MarketSnapshot) -> AnalystReport:
    """Step 1: Evaluate technical indicators and price structure without making trade decisions."""
    system_prompt = (
        "You are an objective quantitative market analyst. Analyze the provided OHLCV and technical "
        "indicator snapshot for a stock or crypto asset. Base every observation strictly on the numbers "
        "provided. Do not invent external news or prices. Output valid JSON matching the schema."
    )
    user_prompt = f"Analyze this market snapshot:\n{snapshot.model_dump_json(indent=2)}"
    return _call_structured_llm(MODELS["analyst"], system_prompt, user_prompt, AnalystReport)

def _load_active_strategy_context(symbol: str) -> str:
    """Load symbol-specific learned parameters and operator notes from data/best_strategy.json."""
    strategy_file = DATA_DIR / "best_strategy.json"
    if not strategy_file.exists():
        return f"No optimized strategy profile saved for {symbol}; use standard baseline indicator rules."
    try:
        raw = json.loads(strategy_file.read_text(encoding="utf-8"))
        strategies = raw.get("strategies", {})
        entry = strategies.get(symbol)
        if not entry:
            return f"No optimized profile saved yet for {symbol}; use standard baseline indicator rules."

        params = entry.get("params", {})
        verified = entry.get("out_of_sample_verified", False)
        notes = entry.get("notes", "").strip()
        notes_line = f"\nOperator Strategy Notes for {symbol}: {notes}" if notes else ""

        return (
            f"Learned Strategy Profile for {symbol} (Timeframe: {entry.get('timeframe', '1h')} | "
            f"Out-of-Sample Verified: {verified}): "
            f"EMA Fast={params.get('ema_fast')}, EMA Slow={params.get('ema_slow')}, "
            f"RSI Entry Window=[{params.get('rsi_entry_min')}, {params.get('rsi_entry_max')}], "
            f"Min Volume Ratio={params.get('min_volume_ratio')}, "
            f"ATR Stop Mult={params.get('atr_stop_mult')}, ATR TP Mult={params.get('atr_tp_mult')}."
            f"{notes_line}"
        )
    except Exception:
        return f"Unable to parse strategy profile for {symbol}; use standard baseline indicator rules."

def run_strategist_agent(snapshot: MarketSnapshot, report: AnalystReport) -> TradeProposal:
    """Step 2: Generate a conservative BUY, SELL, or HOLD proposal with stop-loss and take-profit levels."""
    system_prompt = (
        "You are a conservative systematic trading strategist. Given a market snapshot, analyst report, "
        "and symbol-specific strategy profile, propose an action ('BUY', 'SELL', or 'HOLD').\n"
        "Rules:\n"
        "1. Default to 'HOLD' if trend and momentum signals conflict or confidence is below 0.65.\n"
        "2. For 'BUY', proposed_stop_loss MUST be below proposed_entry and proposed_take_profit MUST be above proposed_entry.\n"
        "3. For 'SELL', proposed_stop_loss MUST be above proposed_entry and proposed_take_profit MUST be below proposed_entry.\n"
        "4. Even on 'HOLD', provide valid reference levels around current_price for stop_loss and take_profit.\n"
        "5. Output valid JSON matching the schema."
    )
    user_prompt = (
        f"Active Strategy Parameters:\n{_load_active_strategy_context(snapshot.data_symbol)}\n\n"
        f"Market Snapshot:\n{snapshot.model_dump_json(indent=2)}\n\n"
        f"Analyst Report:\n{report.model_dump_json(indent=2)}"
    )
    return _call_structured_llm(MODELS["strategist"], system_prompt, user_prompt, TradeProposal)

if __name__ == "__main__":
    from src.data import fetch_market_snapshot

    print("=== Phase 2 Per-Symbol Strategy Agent Smoke Test ===")
    snap = fetch_market_snapshot("NVDA", asset_type="stock")
    analyst_out = run_analyst_agent(snap)
    proposal = run_strategist_agent(snap, analyst_out)
    print(proposal.model_dump_json(indent=2))
