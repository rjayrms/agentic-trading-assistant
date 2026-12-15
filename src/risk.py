from typing import Optional
from pydantic import BaseModel

from src.agents import TradeProposal
from src.config import AssetType, AutonomousRiskLimits, DEFAULT_RISK_LIMITS, SETTINGS
from src.ledger import TradeLedger


class AccountState(BaseModel):
    """Snapshot of current portfolio equity and open positions."""

    equity_usd: float
    cash_usd: float
    daily_pnl_pct: float = 0.0
    open_positions_count: int = 0
    held_symbols: list[str] = []


class RiskDecision(BaseModel):
    """Deterministic risk verdict returned before any broker execution."""

    approved: bool
    rejection_reason: Optional[str] = None
    notional_usd: float = 0.0
    quantity: float = 0.0
    final_entry: float
    final_stop_loss: float
    final_take_profit: float
    risk_reward_ratio: float = 0.0


def evaluate_trade_risk(
    proposal: TradeProposal,
    account: AccountState,
    asset_type: AssetType,
    min_order_notional: float = 10.0,
    limits: AutonomousRiskLimits = DEFAULT_RISK_LIMITS,
    ledger: Optional[TradeLedger] = None,
) -> RiskDecision:
    """Enforce hard-coded circuit breakers, R/R minimums, and position sizing."""
    entry = proposal.proposed_entry
    stop_loss = proposal.proposed_stop_loss
    take_profit = proposal.proposed_take_profit

    # 1. Global autonomous kill-switch check
    if not SETTINGS.autonomous_enabled:
        return RiskDecision(
            approved=False,
            rejection_reason="Autonomous execution is disabled in config (AUTONOMOUS_ENABLED=False).",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 2. Ignore HOLD actions
    if proposal.action == "HOLD":
        return RiskDecision(
            approved=False,
            rejection_reason="Strategist proposed HOLD; no order required.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 3. Minimum confidence floor
    if proposal.confidence < 0.65:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Confidence {proposal.confidence:.2f} is below 0.65 threshold.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 4. Daily drawdown circuit breaker
    if account.daily_pnl_pct <= -limits.max_daily_drawdown_pct:
        return RiskDecision(
            approved=False,
            rejection_reason=(
                f"Daily drawdown limit hit ({account.daily_pnl_pct:.2%} <= -{limits.max_daily_drawdown_pct:.2%})."
            ),
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 5. Cooldown deduplication check
    if ledger is not None and ledger.is_in_cooldown(proposal.broker_symbol, limits.cooldown_minutes):
        return RiskDecision(
            approved=False,
            rejection_reason=f"{proposal.broker_symbol} is in {limits.cooldown_minutes}-minute order cooldown.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 6. Validate directional stop-loss & take-profit geometry + R/R ratio
    if proposal.action == "BUY":
        if proposal.broker_symbol in account.held_symbols:
            return RiskDecision(
                approved=False,
                rejection_reason=f"Already holding open position in {proposal.broker_symbol}.",
                final_entry=entry,
                final_stop_loss=stop_loss,
                final_take_profit=take_profit,
            )
        if account.open_positions_count >= limits.max_open_positions:
            return RiskDecision(
                approved=False,
                rejection_reason=f"Max open positions reached ({account.open_positions_count}/{limits.max_open_positions}).",
                final_entry=entry,
                final_stop_loss=stop_loss,
                final_take_profit=take_profit,
            )

        # Enforce maximum stop-loss distance floor (prevent excessively wide stops)
        max_allowed_stop = round(entry * (1.0 - limits.default_stop_loss_pct), 4)
        if stop_loss < max_allowed_stop:
            stop_loss = max_allowed_stop

        risk_per_unit = entry - stop_loss
        reward_per_unit = take_profit - entry

    else:  # SELL
        # For spot crypto or basic stock exits, require an existing long position to close
        if proposal.broker_symbol not in account.held_symbols:
            return RiskDecision(
                approved=False,
                rejection_reason=f"No open long position in {proposal.broker_symbol} to SELL.",
                final_entry=entry,
                final_stop_loss=stop_loss,
                final_take_profit=take_profit,
            )
        risk_per_unit = stop_loss - entry
        reward_per_unit = entry - take_profit

    if risk_per_unit <= 0 or reward_per_unit <= 0:
        return RiskDecision(
            approved=False,
            rejection_reason="Invalid stop-loss or take-profit price geometry relative to entry.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    rr_ratio = round(reward_per_unit / risk_per_unit, 2)
    if rr_ratio < limits.min_risk_reward_ratio:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Risk/Reward ratio {rr_ratio:.2f} is below minimum {limits.min_risk_reward_ratio:.2f}.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
            risk_reward_ratio=rr_ratio,
        )

    # 7. Position sizing (cap at max_position_pct of equity and available cash)
    target_notional = min(account.equity_usd * limits.max_position_pct, account.cash_usd)
    if target_notional < min_order_notional:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Allocated notional ${target_notional:.2f} is below minimum ${min_order_notional:.2f}.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
            risk_reward_ratio=rr_ratio,
        )

    raw_qty = target_notional / entry
    # Whole shares for stocks (if bracket order required); 6-decimal fractional for crypto
    quantity = float(int(raw_qty)) if asset_type == "stock" else round(raw_qty, 6)
    if quantity <= 0:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Calculated share quantity is 0 at entry price ${entry:.2f}.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
            risk_reward_ratio=rr_ratio,
        )

    final_notional = round(quantity * entry, 2)
    return RiskDecision(
        approved=True,
        rejection_reason=None,
        notional_usd=final_notional,
        quantity=quantity,
        final_entry=entry,
        final_stop_loss=stop_loss,
        final_take_profit=take_profit,
        risk_reward_ratio=rr_ratio,
    )


if __name__ == "__main__":
    print("=== Phase 2 Risk Guardrail Smoke Test ===")
    mock_account = AccountState(equity_usd=10000.0, cash_usd=10000.0)

    good_buy = TradeProposal(
        broker_symbol="BTC/USD",
        action="BUY",
        confidence=0.78,
        proposed_entry=45500.0,
        proposed_stop_loss=44600.0,
        proposed_take_profit=47500.0,
        rationale="Strong bullish breakout above EMA50 with elevated volume.",
    )
    print("\n1. Valid BUY Proposal:")
    print(evaluate_trade_risk(good_buy, mock_account, asset_type="crypto").model_dump_json(indent=2))

    bad_rr = TradeProposal(
        broker_symbol="NVDA",
        action="BUY",
        confidence=0.80,
        proposed_entry=135.0,
        proposed_stop_loss=131.0,
        proposed_take_profit=137.0,
        rationale="Weak R/R test case.",
    )
    print("\n2. Low R/R Rejection Test:")
    print(evaluate_trade_risk(bad_rr, mock_account, asset_type="stock").model_dump_json(indent=2))
