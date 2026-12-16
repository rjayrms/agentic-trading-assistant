import argparse
import time
from datetime import datetime, timezone
from apscheduler.schedulers.blocking import BlockingScheduler

from src.agents import run_analyst_agent, run_strategist_agent
from src.broker import BrokerAdapter
from src.config import AssetConfig, DEFAULT_RISK_LIMITS, DEFAULT_WATCHLIST, SETTINGS
from src.data import fetch_market_snapshot
from src.ledger import TradeLedger
from src.risk import evaluate_trade_risk


def process_single_asset(
    asset: AssetConfig,
    broker: BrokerAdapter,
    ledger: TradeLedger,
    timeframe: str = "1h",
) -> None:
    """Run one complete autonomous evaluation + execution cycle for a single stock or crypto asset."""
    print(f"\n[{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}] Evaluating {asset.broker_symbol} ({asset.asset_type})...")

    # 1. Check market hours (crypto is 24/7; stocks follow US market clock)
    if not broker.is_asset_tradable_now(asset.asset_type):
        print(f"  -> Skipped: US stock market is currently closed for {asset.broker_symbol}.")
        return

    # 2. Fetch latest market data and indicators (period=None auto-resolves valid lookback for 5m/15m/30m/1h/1d)
    try:
        snapshot = fetch_market_snapshot(
            symbol=asset.data_symbol,
            asset_type=asset.asset_type,
            period=None,
            interval=timeframe,
        )
    except Exception as exc:
        print(f"  -> [ERROR] Data fetch failed for {asset.broker_symbol}: {exc}")
        return

    # 3. Candle deduplication check (prevent duplicate orders on the same bar)
    if ledger.was_candle_processed(asset.broker_symbol, timeframe, snapshot.candle_timestamp_utc):
        print(f"  -> Skipped: Candle {snapshot.candle_timestamp_utc} already processed.")
        return

    # 4. Run Analyst & Strategist LLM agents (gemma4:12b)
    try:
        analyst_report = run_analyst_agent(snapshot)
        proposal = run_strategist_agent(snapshot, analyst_report)
    except Exception as exc:
        print(f"  -> [ERROR] LLM agent failed for {asset.broker_symbol}: {exc}")
        return

    print(
        f"  -> Strategist Proposal: {proposal.action} | Confidence: {proposal.confidence:.2f} "
        f"| Entry: ${proposal.proposed_entry:.2f}"
    )

    # 5. Deterministic Risk Guardrail Evaluation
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

    # 6. Execute approved trade (or log HOLD / Risk Rejection)
    order_submitted = False
    broker_order_id = None

    if risk_decision.approved:
        exec_result = broker.execute_order(
            broker_symbol=asset.broker_symbol,
            asset_type=asset.asset_type,
            side=proposal.action,
            decision=risk_decision,
        )
        order_submitted = exec_result.submitted
        broker_order_id = exec_result.broker_order_id
        print(f"  -> Execution [{exec_result.mode}]: {exec_result.status} — {exec_result.message}")
    else:
        print(f"  -> Risk Guardrail: REJECTED/HOLD — {risk_decision.rejection_reason}")

    # Persist full audit record to SQLite
    ledger.log_cycle(
        broker_symbol=asset.broker_symbol,
        asset_type=asset.asset_type,
        timeframe=timeframe,
        candle_timestamp_utc=snapshot.candle_timestamp_utc,
        action=proposal.action,
        confidence=proposal.confidence,
        risk_approved=risk_decision.approved,
        rejection_reason=risk_decision.rejection_reason,
        order_submitted=order_submitted,
        broker_order_id=broker_order_id,
        notional_usd=risk_decision.notional_usd,
        entry_price=risk_decision.final_entry,
        stop_loss_price=risk_decision.final_stop_loss,
        take_profit_price=risk_decision.final_take_profit,
        rationale=proposal.rationale,
        snapshot_payload=snapshot.model_dump(),
        proposal_payload=proposal.model_dump(),
    )


def run_autonomous_cycle(timeframe: str = "1h") -> None:
    """Scan the entire multi-asset watchlist in one autonomous pass."""
    print("=" * 65)
    print(
        f"AUTONOMOUS CYCLE START | Mode: {'PAPER' if SETTINGS.paper_mode else 'LIVE'} "
        f"| Enabled: {SETTINGS.autonomous_enabled} | Timeframe: {timeframe}"
    )
    print("=" * 65)

    broker = BrokerAdapter()
    ledger = TradeLedger()

    for asset in DEFAULT_WATCHLIST:
        process_single_asset(asset=asset, broker=broker, ledger=ledger, timeframe=timeframe)
        time.sleep(0.5)

    print("\nCycle complete. Audit records saved to SQLite ledger.")


def start_scheduler(interval_minutes: int = 60, timeframe: str = "1h") -> None:
    """Run the autonomous trading loop continuously on a fixed schedule."""
    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(
        run_autonomous_cycle,
        trigger="interval",
        minutes=interval_minutes,
        kwargs={"timeframe": timeframe},
        next_run_time=datetime.now(timezone.utc),
    )
    print(f"Autonomous scheduler started (scanning every {interval_minutes}m on {timeframe} bars). Press Ctrl+C to stop.")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("\nAutonomous scheduler stopped safely.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous Multi-Asset Trading Runner")
    parser.add_argument("--loop", action="store_true", help="Run continuously on a scheduled interval")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in minutes for --loop mode")
    parser.add_argument("--timeframe", type=str, default="1h", help="Candle timeframe (e.g., 5m, 15m, 30m, 1h, 1d)")
    args = parser.parse_args()

    if args.loop:
        start_scheduler(interval_minutes=args.interval, timeframe=args.timeframe)
    else:
        run_autonomous_cycle(timeframe=args.timeframe)
