import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import LEDGER_DB_PATH


class TradeLedger:
    """SQLite audit log and idempotency guard for autonomous trading cycles."""

    def __init__(self, db_path: Path = LEDGER_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cycle_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    logged_at_utc TEXT NOT NULL,
                    broker_symbol TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    candle_timestamp_utc TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence REAL,
                    risk_approved INTEGER NOT NULL,
                    rejection_reason TEXT,
                    order_submitted INTEGER NOT NULL DEFAULT 0,
                    broker_order_id TEXT,
                    notional_usd REAL,
                    entry_price REAL,
                    stop_loss_price REAL,
                    take_profit_price REAL,
                    rationale TEXT,
                    raw_snapshot_json TEXT,
                    raw_proposal_json TEXT,
                    UNIQUE(broker_symbol, timeframe, candle_timestamp_utc)
                )
                """
            )
            conn.commit()

    def was_candle_processed(
        self, broker_symbol: str, timeframe: str, candle_timestamp_utc: str
    ) -> bool:
        """Return True if this exact candle was already evaluated by the autonomous loop."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM cycle_logs
                WHERE broker_symbol = ? AND timeframe = ? AND candle_timestamp_utc = ?
                LIMIT 1
                """,
                (broker_symbol, timeframe, candle_timestamp_utc),
            ).fetchone()
            return row is not None

    def is_in_cooldown(self, broker_symbol: str, cooldown_minutes: int) -> bool:
        """Return True if an order was submitted for this symbol within the cooldown window."""
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=cooldown_minutes)).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM cycle_logs
                WHERE broker_symbol = ?
                  AND order_submitted = 1
                  AND logged_at_utc >= ?
                LIMIT 1
                """,
                (broker_symbol, cutoff),
            ).fetchone()
            return row is not None

    def is_symbol_in_cooldown(self, broker_symbol: str, cooldown_minutes: int) -> bool:
        """Alias for is_in_cooldown to ensure compatibility across risk callers."""
        return self.is_in_cooldown(broker_symbol, cooldown_minutes)

    def log_cycle(
        self,
        *,
        broker_symbol: str,
        asset_type: str,
        timeframe: str,
        candle_timestamp_utc: str,
        action: str,
        confidence: Optional[float] = None,
        risk_approved: bool = False,
        rejection_reason: Optional[str] = None,
        order_submitted: bool = False,
        broker_order_id: Optional[str] = None,
        notional_usd: Optional[float] = None,
        entry_price: Optional[float] = None,
        stop_loss_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
        rationale: str = "",
        snapshot_payload: Optional[Dict[str, Any]] = None,
        proposal_payload: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Insert or update an audit record for a single autonomous evaluation cycle."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO cycle_logs (
                    logged_at_utc, broker_symbol, asset_type, timeframe, candle_timestamp_utc,
                    action, confidence, risk_approved, rejection_reason,
                    order_submitted, broker_order_id, notional_usd,
                    entry_price, stop_loss_price, take_profit_price,
                    rationale, raw_snapshot_json, raw_proposal_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(broker_symbol, timeframe, candle_timestamp_utc)
                DO UPDATE SET
                    logged_at_utc = excluded.logged_at_utc,
                    action = excluded.action,
                    confidence = excluded.confidence,
                    risk_approved = excluded.risk_approved,
                    rejection_reason = excluded.rejection_reason,
                    order_submitted = excluded.order_submitted,
                    broker_order_id = excluded.broker_order_id,
                    notional_usd = excluded.notional_usd,
                    entry_price = excluded.entry_price,
                    stop_loss_price = excluded.stop_loss_price,
                    take_profit_price = excluded.take_profit_price,
                    rationale = excluded.rationale,
                    raw_snapshot_json = excluded.raw_snapshot_json,
                    raw_proposal_json = excluded.raw_proposal_json
                """,
                (
                    now_utc,
                    broker_symbol,
                    asset_type,
                    timeframe,
                    candle_timestamp_utc,
                    action,
                    confidence,
                    int(risk_approved),
                    rejection_reason,
                    int(order_submitted),
                    broker_order_id,
                    notional_usd,
                    entry_price,
                    stop_loss_price,
                    take_profit_price,
                    rationale,
                    json.dumps(snapshot_payload) if snapshot_payload else None,
                    json.dumps(proposal_payload) if proposal_payload else None,
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def get_recent_logs(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Fetch recent audit entries for the Streamlit dashboard."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cycle_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]


if __name__ == "__main__":
    print("=== Phase 1 Ledger Smoke Test ===")
    ledger = TradeLedger()
    row_id = ledger.log_cycle(
        broker_symbol="BTC/USD",
        asset_type="crypto",
        timeframe="1h",
        candle_timestamp_utc="2026-12-15T18:00:00+00:00",
        action="HOLD",
        confidence=0.62,
        risk_approved=False,
        rejection_reason="Test smoke run - HOLD signal",
        rationale="Smoke test entry verifying SQLite audit schema and deduplication.",
    )
    print(f"Logged row ID: {row_id}")
    print("Duplicate check:", ledger.was_candle_processed("BTC/USD", "1h", "2026-12-15T18:00:00+00:00"))
    print("Recent entries count:", len(ledger.get_recent_logs()))
