from typing import Literal, Optional
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest
from pydantic import BaseModel

from src.config import AssetType, SETTINGS
from src.risk import AccountState, RiskDecision


class ExecutionResult(BaseModel):
    submitted: bool
    mode: Literal["alpaca_paper", "alpaca_live", "local_dry_run"]
    broker_order_id: Optional[str] = None
    status: str
    message: str


class BrokerAdapter:
    """Unified execution adapter for Alpaca Paper/Live API with local dry-run fallback."""

    def __init__(self) -> None:
        self.has_credentials = bool(SETTINGS.alpaca_api_key and SETTINGS.alpaca_secret_key)
        self.mode_label: Literal["alpaca_paper", "alpaca_live", "local_dry_run"] = (
            ("alpaca_paper" if SETTINGS.paper_mode else "alpaca_live")
            if self.has_credentials
            else "local_dry_run"
        )
        self.client: Optional[TradingClient] = (
            TradingClient(
                api_key=SETTINGS.alpaca_api_key,
                secret_key=SETTINGS.alpaca_secret_key,
                paper=SETTINGS.paper_mode,
            )
            if self.has_credentials
            else None
        )

    def is_asset_tradable_now(self, asset_type: AssetType) -> bool:
        """Crypto trades 24/7; US stocks trade only when the regular market clock is open."""
        if asset_type == "crypto":
            return True
        if self.client is None:
            return True
        clock = self.client.get_clock()
        return bool(clock.is_open)

    def get_account_state(self) -> AccountState:
        """Fetch live Alpaca paper equity/positions or return realistic simulated state."""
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
        last_equity = float(acct.last_equity)
        daily_pnl_pct = ((equity - last_equity) / last_equity) if last_equity > 0 else 0.0

        held = []
        for p in positions:
            held.append(p.symbol)
            if "/" not in p.symbol and p.symbol.endswith("USD"):
                held.append(f"{p.symbol[:-3]}/USD")

        return AccountState(
            equity_usd=equity,
            cash_usd=float(acct.cash),
            daily_pnl_pct=round(daily_pnl_pct, 5),
            open_positions_count=len(positions),
            held_symbols=held,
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
        broker_symbol: str,
        asset_type: AssetType,
        side: Literal["BUY", "SELL"],
        decision: RiskDecision,
    ) -> ExecutionResult:
        """Submit an approved stock (long or short bracket) or spot crypto order."""
        if not decision.approved:
            return ExecutionResult(
                submitted=False,
                mode=self.mode_label,
                status="REJECTED",
                message=decision.rejection_reason or "Risk check rejected order.",
            )

        if self.client is None:
            return ExecutionResult(
                submitted=False,
                mode="local_dry_run",
                status="DRY_RUN_LOGGED",
                message=(
                    f"[DRY-RUN] Simulated {side} {decision.qty} {broker_symbol} (~${decision.notional_usd:.2f}) "
                    f"| SL: ${decision.final_stop_loss:.2f} | TP: ${decision.final_take_profit:.2f}"
                ),
            )

        order_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL

        try:
            if asset_type == "stock":
                # Note: Alpaca bracket orders require whole-share quantities
                whole_qty = max(1, int(decision.qty))
                order_req = MarketOrderRequest(
                    symbol=broker_symbol,
                    qty=whole_qty,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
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

            submitted_order = self.client.submit_order(order_data=order_req)
            return ExecutionResult(
                submitted=True,
                mode=self.mode_label,
                broker_order_id=str(submitted_order.id),
                status=str(submitted_order.status),
                message=f"Submitted {side} order for {broker_symbol} (Order ID: {submitted_order.id}).",
            )
        except Exception as exc:
            return ExecutionResult(
                submitted=False,
                mode=self.mode_label,
                status="BROKER_ERROR",
                message=f"Alpaca API error submitting {side} {broker_symbol}: {exc}",
            )
