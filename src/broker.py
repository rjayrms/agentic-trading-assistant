import uuid
from typing import Optional
from pydantic import BaseModel

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest

from src.config import AssetType, SETTINGS
from src.risk import AccountState, RiskDecision


class ExecutionResult(BaseModel):
    """Standardized order execution receipt returned by the broker adapter."""

    submitted: bool
    mode: str  # "alpaca_paper", "alpaca_live", or "local_dry_run"
    broker_order_id: Optional[str] = None
    status: str
    message: str


class BrokerAdapter:
    """Unified execution client supporting Alpaca Paper/Live APIs with automatic local dry-run fallback."""

    def __init__(self) -> None:
        self.has_credentials = bool(SETTINGS.alpaca_api_key.strip() and SETTINGS.alpaca_secret_key.strip())
        self.client: Optional[TradingClient] = None

        if self.has_credentials:
            self.client = TradingClient(
                api_key=SETTINGS.alpaca_api_key.strip(),
                secret_key=SETTINGS.alpaca_secret_key.strip(),
                paper=SETTINGS.paper_mode,
            )

    @property
    def mode_label(self) -> str:
        if not self.has_credentials:
            return "local_dry_run"
        return "alpaca_paper" if SETTINGS.paper_mode else "alpaca_live"

    def is_asset_tradable_now(self, asset_type: AssetType) -> bool:
        """Crypto trades 24/7; US stocks check Alpaca market clock (or assume open in local dry-run)."""
        if asset_type == "crypto":
            return True
        if self.client is None:
            return True
        clock = self.client.get_clock()
        return bool(clock.is_open)

    def get_account_state(self) -> AccountState:
        """Retrieve live paper/live portfolio balances and open positions (or $10,000 mock in dry-run)."""
        if self.client is None:
            return AccountState(
                equity_usd=10000.0,
                cash_usd=10000.0,
                daily_pnl_pct=0.0,
                open_positions_count=0,
                held_symbols=[],
            )

        acct = self.client.get_account()
        positions = self.client.get_all_positions()

        equity = float(acct.equity)
        last_equity = float(acct.last_equity) if acct.last_equity else equity
        daily_pnl_pct = ((equity - last_equity) / last_equity) if last_equity > 0 else 0.0

        held_symbols = [pos.symbol for pos in positions]
        return AccountState(
            equity_usd=round(equity, 2),
            cash_usd=round(float(acct.cash), 2),
            daily_pnl_pct=round(daily_pnl_pct, 4),
            open_positions_count=len(held_symbols),
            held_symbols=held_symbols,
        )
    
    def get_open_positions(self) -> list[dict]:
        """Fetch live open positions with unrealized P&L from Alpaca (returns empty list in dry-run)."""
        if self.client is None:
            return []

        positions = self.client.get_all_positions()
        rows: list[dict] = []
        for pos in positions:
            qty = float(pos.qty)
            avg_entry = float(pos.avg_entry_price)
            current_price = float(pos.current_price)
            market_val = float(pos.market_value)
            unrealized_pl = float(pos.unrealized_pl)
            unrealized_plpc = float(pos.unrealized_plpc) * 100

            asset_label = getattr(pos.asset_class, "value", str(pos.asset_class)).upper()
            side_label = getattr(pos.side, "value", str(pos.side)).upper()

            rows.append(
                {
                    "Symbol": pos.symbol,
                    "Asset Class": asset_label,
                    "Side": side_label,
                    "Qty": round(qty, 6),
                    "Avg Entry": f"${avg_entry:,.2f}",
                    "Current Price": f"${current_price:,.2f}",
                    "Market Value": f"${market_val:,.2f}",
                    "Unrealized P&L ($)": f"${unrealized_pl:+,.2f}",
                    "Unrealized P&L (%)": f"{unrealized_plpc:+.2f}%",
                }
            )
        return rows

    def close_position(self, symbol: str) -> ExecutionResult:
        """Manually flatten an open position by symbol via Alpaca."""
        if self.client is None:
            return ExecutionResult(
                submitted=False,
                mode="local_dry_run",
                status="SKIPPED",
                message=f"[DRY-RUN] Simulated close for {symbol}.",
            )
        try:
            order = self.client.close_position(symbol)
            return ExecutionResult(
                submitted=True,
                mode=self.mode_label,
                broker_order_id=str(order.id),
                status=str(order.status),
                message=f"Submitted close order for {symbol}.",
            )
        except Exception as exc:
            return ExecutionResult(
                submitted=False,
                mode=self.mode_label,
                status="ERROR",
                message=f"Failed to close {symbol}: {exc}",
            )

    def execute_order(
        self,
        *,
        broker_symbol: str,
        asset_type: AssetType,
        side: str,  # "BUY" or "SELL"
        decision: RiskDecision,
    ) -> ExecutionResult:
        """Submit an approved trade decision to Alpaca or simulate a fill in dry-run mode."""
        if not decision.approved or decision.quantity <= 0:
            return ExecutionResult(
                submitted=False,
                mode=self.mode_label,
                status="SKIPPED",
                message=decision.rejection_reason or "Risk decision not approved.",
            )

        # Local dry-run fallback when API keys are not yet configured
        if self.client is None:
            sim_id = f"dryrun-{uuid.uuid4().hex[:10]}"
            return ExecutionResult(
                submitted=True,
                mode="local_dry_run",
                broker_order_id=sim_id,
                status="SIMULATED_FILLED",
                message=(
                    f"[DRY-RUN] {side} {decision.quantity} {broker_symbol} @ ~${decision.final_entry:.2f} "
                    f"(SL: ${decision.final_stop_loss:.2f}, TP: ${decision.final_take_profit:.2f})"
                ),
            )

        order_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL

        try:
            if asset_type == "stock" and order_side == OrderSide.BUY:
                # Attach server-side stop-loss and take-profit bracket legs for US equities
                req = MarketOrderRequest(
                    symbol=broker_symbol,
                    qty=decision.quantity,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=round(decision.final_take_profit, 2)),
                    stop_loss=StopLossRequest(stop_price=round(decision.final_stop_loss, 2)),
                )
            elif asset_type == "crypto":
                # Alpaca crypto requires GTC or IOC time-in-force and standard market order class
                req = MarketOrderRequest(
                    symbol=broker_symbol,
                    qty=decision.quantity,
                    side=order_side,
                    time_in_force=TimeInForce.GTC,
                )
            else:
                # Closing an existing stock position
                req = MarketOrderRequest(
                    symbol=broker_symbol,
                    qty=decision.quantity,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                )

            order = self.client.submit_order(order_data=req)
            return ExecutionResult(
                submitted=True,
                mode=self.mode_label,
                broker_order_id=str(order.id),
                status=str(order.status),
                message=f"Submitted {side} {decision.quantity} {broker_symbol} via {self.mode_label}.",
            )
        except Exception as exc:
            return ExecutionResult(
                submitted=False,
                mode=self.mode_label,
                status="ERROR",
                message=f"Broker submission failed for {broker_symbol}: {exc}",
            )


if __name__ == "__main__":
    print("=== Phase 3 Broker Adapter Smoke Test ===")
    broker = BrokerAdapter()
    print("Active Mode:", broker.mode_label)
    acct = broker.get_account_state()
    print("Account State:", acct.model_dump_json(indent=2))

    sample_decision = RiskDecision(
        approved=True,
        notional_usd=500.0,
        quantity=0.010989,
        final_entry=45500.0,
        final_stop_loss=44600.0,
        final_take_profit=47500.0,
        risk_reward_ratio=2.22,
    )
    receipt = broker.execute_order(
        broker_symbol="BTC/USD",
        asset_type="crypto",
        side="BUY",
        decision=sample_decision,
    )
    print("Execution Receipt:", receipt.model_dump_json(indent=2))
