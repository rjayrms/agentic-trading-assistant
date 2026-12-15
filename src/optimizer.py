import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import ollama
from pydantic import BaseModel

from src.backtest import BacktestMetrics, StrategyParams, load_train_val_data, run_backtest
from src.config import DATA_DIR, MODELS, SETTINGS

BEST_STRATEGY_PATH = DATA_DIR / "best_strategy.json"

class OptimizationAttempt(BaseModel):
    iteration: int
    params: StrategyParams
    train_metrics: BacktestMetrics
    val_metrics: BacktestMetrics
    accepted: bool

def load_all_strategies(save_path: Path = BEST_STRATEGY_PATH) -> Dict[str, Any]:
    """Load per-symbol strategy store (migrating legacy single-symbol schema automatically)."""
    if not save_path.exists():
        return {"strategies": {}}

    raw = json.loads(save_path.read_text(encoding="utf-8"))
    if "strategies" in raw and isinstance(raw["strategies"], dict):
        return raw

    # Migrate legacy single-symbol format into per-symbol dictionary
    legacy_sym = raw.get("symbol")
    if legacy_sym:
        raw.setdefault("notes", "")
        migrated = {"strategies": {legacy_sym: raw}}
        save_path.write_text(json.dumps(migrated, indent=2), encoding="utf-8")
        return migrated

    return {"strategies": {}}

def update_strategy_notes(symbol: str, notes: str, save_path: Path = BEST_STRATEGY_PATH) -> None:
    """Save human operator strategy notes for a specific symbol profile."""
    store = load_all_strategies(save_path)
    strategies = store.setdefault("strategies", {})
    if symbol in strategies:
        strategies[symbol]["notes"] = notes
        strategies[symbol]["notes_updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        strategies[symbol] = {
            "symbol": symbol,
            "timeframe": "1h",
            "out_of_sample_verified": False,
            "notes": notes,
            "notes_updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "params": StrategyParams().model_dump(),
            "train_metrics": {},
            "validation_metrics": {},
        }
    save_path.write_text(json.dumps(store, indent=2), encoding="utf-8")

def _propose_next_params(
    symbol: str,
    history: List[OptimizationAttempt],
) -> StrategyParams:
    """Ask gemma4:12b to analyze prior backtest failures and propose refined parameters."""
    client = ollama.Client(host=SETTINGS.ollama_base_url)

    system_prompt = (
        "You are an algorithmic trading researcher optimizing a trend-following strategy. "
        "Review the previous backtest iterations and propose updated StrategyParams to improve "
        "net_return_pct, profit_factor (> 1.15), and sharpe_estimate (> 0.5) while keeping total_trades >= 15.\n"
        "Allowed Parameter Ranges (STRICT):\n"
        "- ema_fast: integer 5 to 60\n"
        "- ema_slow: integer 20 to 200 (must be at least ema_fast + 10)\n"
        "- rsi_entry_min: float 20.0 to 65.0\n"
        "- rsi_entry_max: float 50.0 to 85.0 (must be at least rsi_entry_min + 8.0)\n"
        "- min_volume_ratio: float 0.5 to 3.5\n"
        "- atr_stop_mult: float 0.5 to 6.0\n"
        "- atr_tp_mult: float 1.0 to 12.0\n"
        "Strategy Guidance:\n"
        "- If profit_factor < 1.0 due to fee drag, filter out weak setups (higher min_volume_ratio, "
        "slower EMAs like 30/100) and use wider atr_stop_mult (2.0-3.5) + atr_tp_mult (4.0-9.0) to capture multi-day swings.\n"
        "- Never repeat a parameter combination already tried in the history."
    )

    compact_history = [
        {
            "iteration": h.iteration,
            "params": h.params.model_dump(),
            "train": h.train_metrics.model_dump(),
            "accepted": h.accepted,
        }
        for h in history[-6:]
    ]

    user_prompt = (
        f"Target Symbol: {symbol}\n"
        f"Recent Optimization History (Train Set):\n{json.dumps(compact_history, indent=2)}\n\n"
        "Propose a distinct, valid candidate StrategyParams JSON."
    )

    response = client.chat(
        model=MODELS["strategist"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format=StrategyParams.model_json_schema(),
        options={"temperature": 0.4},
        think=False,
    )

    raw = json.loads(response["message"]["content"])

    raw["ema_fast"] = max(5, min(60, int(raw.get("ema_fast", 20))))
    raw["ema_slow"] = max(20, min(200, int(raw.get("ema_slow", 50))))
    raw["rsi_entry_min"] = max(20.0, min(65.0, float(raw.get("rsi_entry_min", 45.0))))
    raw["rsi_entry_max"] = max(50.0, min(85.0, float(raw.get("rsi_entry_max", 68.0))))
    raw["min_volume_ratio"] = max(0.5, min(3.5, float(raw.get("min_volume_ratio", 1.0))))
    raw["atr_stop_mult"] = max(0.5, min(6.0, float(raw.get("atr_stop_mult", 1.5))))
    raw["atr_tp_mult"] = max(1.0, min(12.0, float(raw.get("atr_tp_mult", 3.0))))

    candidate = StrategyParams.model_validate(raw)

    if candidate.ema_fast >= candidate.ema_slow - 5:
        candidate.ema_slow = min(200, candidate.ema_fast + 15)
    if candidate.rsi_entry_min >= candidate.rsi_entry_max - 5:
        candidate.rsi_entry_max = min(85.0, candidate.rsi_entry_min + 10.0)

    return candidate

def _score_metrics(m: BacktestMetrics) -> float:
    """Composite objective prioritizing positive return, Sharpe, and statistical sample size."""
    if m.total_trades < 12:
        return -999.0
    return (m.net_return_pct * 2.0) + m.sharpe_estimate + ((m.profit_factor - 1.0) * 3.0)

def run_self_improvement_loop(
    symbol: str = "BTC-USD",
    period: str = "1y",
    interval: str = "1h",
    max_iterations: int = 12,
    save_path: Path = BEST_STRATEGY_PATH,
) -> OptimizationAttempt:
    """Iteratively test and refine StrategyParams and save to that symbol's profile."""
    print(f"=== Starting Self-Improving Strategy Loop for {symbol} ({period} @ {interval}) ===")
    train_df, val_df = load_train_val_data(symbol, period=period, interval=interval)

    best_params = StrategyParams()
    best_train = run_backtest(train_df, symbol, best_params, split="train")
    best_val = run_backtest(val_df, symbol, best_params, split="validation")
    best_score = _score_metrics(best_train)

    history: List[OptimizationAttempt] = [
        OptimizationAttempt(
            iteration=0,
            params=best_params,
            train_metrics=best_train,
            val_metrics=best_val,
            accepted=True,
        )
    ]

    print(
        f"[Iter 0 - Baseline] Train Return: {best_train.net_return_pct:+.2f}% (PF: {best_train.profit_factor}, "
        f"Trades: {best_train.total_trades}) | Val Return: {best_val.net_return_pct:+.2f}% (PF: {best_val.profit_factor})"
    )

    for i in range(1, max_iterations + 1):
        try:
            candidate = _propose_next_params(symbol, history)
        except Exception as exc:
            print(f"[Iter {i}] LLM proposal failed: {exc}")
            continue

        train_res = run_backtest(train_df, symbol, candidate, split="train")
        val_res = run_backtest(val_df, symbol, candidate, split="validation")
        score = _score_metrics(train_res)

        accepted = score > best_score
        if accepted:
            best_params = candidate
            best_train = train_res
            best_val = val_res
            best_score = score

        history.append(
            OptimizationAttempt(
                iteration=i,
                params=candidate,
                train_metrics=train_res,
                val_metrics=val_res,
                accepted=accepted,
            )
        )

        status = "✅ NEW BEST" if accepted else "❌ REJECTED"
        print(
            f"[Iter {i:02d}] {status} | Train: {train_res.net_return_pct:+.2f}% (PF: {train_res.profit_factor}, "
            f"Trades: {train_res.total_trades}) | Val: {val_res.net_return_pct:+.2f}% (PF: {val_res.profit_factor}) "
            f"| Note: {candidate.rationale[:75]}..."
        )

        if (
            best_train.net_return_pct > 0
            and best_train.profit_factor >= 1.15
            and best_val.net_return_pct > 0
            and best_val.profit_factor >= 1.15
        ):
            print(f"\n🎯 Target profitability achieved on BOTH Train and Out-of-Sample Validation at iteration {i}!")
            break

    winning_attempt = next(h for h in reversed(history) if h.accepted)

    # Preserve existing per-symbol strategies and human notes
    store = load_all_strategies(save_path)
    existing_notes = store.get("strategies", {}).get(symbol, {}).get("notes", "")

    store.setdefault("strategies", {})[symbol] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": interval,
        "out_of_sample_verified": bool(best_val.net_return_pct > 0 and best_val.profit_factor > 1.0),
        "notes": existing_notes,
        "params": best_params.model_dump(),
        "train_metrics": best_train.model_dump(),
        "validation_metrics": best_val.model_dump(),
    }
    save_path.write_text(json.dumps(store, indent=2), encoding="utf-8")
    print(f"\nSaved per-symbol strategy profile for '{symbol}' to {save_path}")
    return winning_attempt

if __name__ == "__main__":
    run_self_improvement_loop(symbol="BTC-USD", period="1y", interval="1h", max_iterations=12)
