import argparse
import os
from datetime import datetime, timezone
from typing import List
from apscheduler.schedulers.blocking import BlockingScheduler

from src.agents import run_analyst_agent, run_strategist_agent
from src.broker import BrokerAdapter
from src.config import AssetConfig, DEFAULT_RISK_LIMITS, DEFAULT_WATCHLIST
from src.data import fetch_market_snapshot
from src.ledger import TradeLedger
from src.risk import evaluate_trade_risk
from src.sentiment import evaluate_shadow_sentiment


def enforce_crypto_software_brackets(
    broker: BrokerAdapter | None = None,
    ledger: TradeLedger | None = None,
    timeframe: str = "1h",
) -> list[str]:
    """Deterministically close open spot crypto positions if price hits stored SL or TP."""
    broker = broker or BrokerAdapter()
    ledger = ledger or TradeLedger()
    triggered: list[str] = []

    for pos in broker.get_open_positions():
        if pos.get("Asset Class") != "CRYPTO":
            continue
        raw_sym = pos["Symbol"]  # e.g., "BTCUSD"
        norm_sym = f"{raw_sym[:-3]}/USD" if "/" not in raw_sym and raw_sym.endswith("USD") else raw_sym
        last_trade = ledger.get_latest_executed_trade(norm_sym)
        if not last_trade or last_trade.get("action") != "BUY":
            continue

        cur_price = float(pos["Current Price"].replace("$", "").replace(",", ""))
        sl_price = last_trade.get("stop_loss_price")
        tp_price = last_trade.get("take_profit_price")

        hit_sl = sl_price is not None and cur_price <= float(sl_price)
        hit_tp = tp_price is not None and cur_price >= float(tp_price)

        if hit_sl or hit_tp:
            trigger_label = f"STOP-LOSS (${float(sl_price):,.2f})" if hit_sl else f"TAKE-PROFIT (${float(tp_price):,.2f})"
            close_res = broker.close_position(raw_sym)
            ledger.log_cycle(
                broker_symbol=norm_sym,
                asset_type="crypto",
                timeframe=timeframe,
                candle_timestamp_utc=f"bracket_exit_{datetime.now(timezone.utc).isoformat()}",
                action="SELL",
                confidence=1.0,
                risk_approved=True,
                order_submitted=close_res.submitted,
                broker_order_id=close_res.broker_order_id,
                entry_price=cur_price,
                stop_loss_price=sl_price,
                take_profit_price=tp_price,
                rationale=f"Deterministic Software Bracket triggered {trigger_label} at ${cur_price:,.2f}.",
            )
            msg = f"[BRACKET EXIT] {norm_sym}: {trigger_label} -> {close_res.status}"
            print(msg)
            triggered.append(msg)

    return triggered


def process_single_asset(
    asset: AssetConfig,
    broker: BrokerAdapter,
    ledger: TradeLedger,
    timeframe: str = "1h",
) -> str:
    """Execute one full perception -> reasoning -> risk -> execution -> audit cycle for an asset."""
    if not broker.is_asset_tradable_now(asset.asset_type):
        return f"[SKIP] {asset.broker_symbol}: Market closed."

    snapshot = fetch_market_snapshot(
        symbol=asset.data_symbol,
        asset_type=asset.asset_type,
        interval=timeframe,
    )

    if ledger.was_candle_processed(asset.broker_symbol, timeframe, snapshot.candle_timestamp_utc):
        return f"[DEDUP] {asset.broker_symbol}: Candle {snapshot.candle_timestamp_utc} already evaluated."

    report = run_analyst_agent(snapshot)
    proposal = run_strategist_agent(snapshot, report)

    account_state = broker.get_account_state()
    risk_decision = evaluate_trade_risk(
        proposal=proposal,
        account=account_state,
        snapshot=snapshot,
        asset_type=asset.asset_type,
        min_order_notional=asset.min_order_notional,
        limits=DEFAULT_RISK_LIMITS,
        ledger=ledger,
    )

    exec_result = broker.execute_order(
        broker_symbol=asset.broker_symbol,
        asset_type=asset.asset_type,
        side=proposal.action if proposal.action in ("BUY", "SELL") else "BUY",
        decision=risk_decision,
    )

    # Read-only shadow sentiment collection (Phase 6 prep — zero impact on trade execution)
    candle_dt = datetime.fromisoformat(snapshot.candle_timestamp_utc.replace("Z", "+00:00"))
    shadow = evaluate_shadow_sentiment(
        broker_symbol=asset.broker_symbol,
        yf_symbol=asset.data_symbol,
        asset_type=asset.asset_type,
        candle_timestamp_utc=candle_dt,
        model_name=os.getenv("ANALYST_MODEL", "gemma4:12b"),
        alpaca_key=os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY", ""),
        alpaca_secret=os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY", ""),
    )

    ledger.log_cycle(
        broker_symbol=asset.broker_symbol,
        asset_type=asset.asset_type,
        timeframe=timeframe,
        candle_timestamp_utc=snapshot.candle_timestamp_utc,
        action=proposal.action,
        confidence=proposal.confidence,
        risk_approved=risk_decision.approved,
        rejection_reason=risk_decision.rejection_reason,
        order_submitted=exec_result.submitted,
        broker_order_id=exec_result.broker_order_id,
        notional_usd=risk_decision.notional_usd,
        entry_price=risk_decision.final_entry,
        stop_loss_price=risk_decision.final_stop_loss,
        take_profit_price=risk_decision.final_take_profit,
        rationale=proposal.rationale,
        snapshot_payload=snapshot.model_dump(),
        proposal_payload=proposal.model_dump(),
        sentiment_score=shadow.sentiment_score,
        sentiment_summary=shadow.summary,
    )

    return (
        f"[OK] {asset.broker_symbol} | Action={proposal.action} (conf={proposal.confidence:.2f}) | "
        f"Approved={risk_decision.approved} | Status={exec_result.status} ({exec_result.message}) | "
        f"ShadowSent={shadow.sentiment_score:+.2f}"
    )


def run_autonomous_cycle(
    watchlist: List[AssetConfig] = DEFAULT_WATCHLIST,
    timeframe: str = "1h",
) -> None:
    """Run software bracket checks first, then evaluate one autonomous pass across the watchlist."""
    print(f"\n=== Starting Autonomous Trading Cycle (timeframe={timeframe}) ===")
    broker = BrokerAdapter()
    ledger = TradeLedger()

    enforce_crypto_software_brackets(broker=broker, ledger=ledger, timeframe=timeframe)

    for asset in watchlist:
        try:
            summary = process_single_asset(asset, broker, ledger, timeframe=timeframe)
            print(summary)
        except Exception as exc:
            print(f"[ERROR] {asset.broker_symbol}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous Multi-Asset Trading Runner")
    parser.add_argument("--loop", action="store_true", help="Run continuously via APScheduler")
    parser.add_argument("--interval", type=int, default=60, help="Loop interval in minutes (default: 60)")
    parser.add_argument("--timeframe", type=str, default="1h", help="OHLCV bar interval (default: 1h)")
    args = parser.parse_args()

    if not args.loop:
        run_autonomous_cycle(timeframe=args.timeframe)
    else:
        print(f"Starting APScheduler loop every {args.interval} minute(s) on {args.timeframe} bars...")
        run_autonomous_cycle(timeframe=args.timeframe)
        scheduler = BlockingScheduler()
        scheduler.add_job(run_autonomous_cycle, "interval", minutes=args.interval, kwargs={"timeframe": args.timeframe})
        scheduler.start()
