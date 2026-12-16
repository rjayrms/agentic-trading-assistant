from typing import List, Optional
from pydantic import BaseModel

from src.agents import TradeProposal
from src.config import AssetType, AutonomousRiskLimits, DEFAULT_RISK_LIMITS, SETTINGS
from src.data import MarketSnapshot
from src.ledger import TradeLedger

class AccountState(BaseModel):
    equity_usd: float
    cash_usd: float
    daily_pnl_pct: float
    open_positions_count: int
    held_symbols: List[str]

class RiskDecision(BaseModel):
    approved: bool
    rejection_reason: Optional[str] = None
    notional_usd: float = 0.0
    qty: float = 0.0
    final_entry: float = 0.0
    final_stop_loss: float = 0.0
    final_take_profit: float = 0.0
    risk_reward_ratio: float = 0.0

def evaluate_trade_risk(
    proposal: TradeProposal,
    account: AccountState,
    snapshot: MarketSnapshot,
    asset_type: AssetType,
    min_order_notional: float = 10.0,
    limits: AutonomousRiskLimits = DEFAULT_RISK_LIMITS,
    ledger: Optional[TradeLedger] = None,
) -> RiskDecision:
    """Deterministic Python circuit breakers with EMA-200 regime gate and realistic short rules."""
    symbol = proposal.broker_symbol
    entry = proposal.proposed_entry
    stop_loss = proposal.proposed_stop_loss
    take_profit = proposal.proposed_take_profit
    ema_200 = snapshot.indicators.ema_200

    # 1. HOLD requires no execution
    if proposal.action == "HOLD":
        return RiskDecision(
            approved=False,
            rejection_reason="Strategist proposed HOLD; no order required.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 2. Global kill-switch check
    if not SETTINGS.autonomous_enabled:
        return RiskDecision(
            approved=False,
            rejection_reason="AUTONOMOUS_ENABLED is False in environment configuration.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 3. Confidence floor
    if proposal.confidence < limits.min_confidence:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Confidence {proposal.confidence:.2f} below threshold {limits.min_confidence:.2f}.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    # 4. Daily drawdown kill-switch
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

    # 5. Symbol cooldown check
    if ledger is not None and ledger.is_symbol_in_cooldown(symbol, limits.cooldown_minutes):
        return RiskDecision(
            approved=False,
            rejection_reason=f"Symbol {symbol} is within {limits.cooldown_minutes}-minute trade cooldown.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    is_holding = symbol in account.held_symbols

    # 6. Action-specific position, macro EMA-200 regime, and stop/target geometry validation
    if proposal.action == "BUY":
        if is_holding:
            return RiskDecision(
                approved=False,
                rejection_reason=f"Already holding open position in {symbol}.",
                final_entry=entry,
                final_stop_loss=stop_loss,
                final_take_profit=take_profit,
            )
        if snapshot.current_price < ema_200:
            return RiskDecision(
                approved=False,
                rejection_reason=(
                    f"Macro bear regime filter: {symbol} price (${snapshot.current_price:,.2f}) is below EMA-200 (${ema_200:,.2f})."
                ),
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

        max_allowed_stop = entry * (1.0 - limits.default_stop_loss_pct)
        if stop_loss > max_allowed_stop:
            stop_loss = round(max_allowed_stop, 4)

        risk_per_unit = entry - stop_loss
        reward_per_unit = take_profit - entry

    else:  # SELL (either closing an existing long OR opening a short on marginable stocks)
        if not is_holding:
            # Alpaca spot crypto is strictly long-only; US stocks support short bracket orders
            if asset_type == "crypto":
                return RiskDecision(
                    approved=False,
                    rejection_reason=f"Spot crypto shorting not supported on Alpaca; no open long position in {symbol}.",
                    final_entry=entry,
                    final_stop_loss=stop_loss,
                    final_take_profit=take_profit,
                )
            if snapshot.current_price > ema_200:
                return RiskDecision(
                    approved=False,
                    rejection_reason=(
                        f"Macro bull regime filter: cannot short {symbol} (${snapshot.current_price:,.2f}) above EMA-200 (${ema_200:,.2f})."
                    ),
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

        min_allowed_stop = entry * (1.0 + limits.default_stop_loss_pct)
        if stop_loss < min_allowed_stop:
            stop_loss = round(min_allowed_stop, 4)

        risk_per_unit = stop_loss - entry
        reward_per_unit = entry - take_profit

    if risk_per_unit <= 0 or reward_per_unit <= 0:
        return RiskDecision(
            approved=False,
            rejection_reason="Invalid stop-loss or take-profit geometry relative to entry price.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
        )

    rr_ratio = round(reward_per_unit / risk_per_unit, 2)
    if rr_ratio < limits.min_risk_reward_ratio:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Risk/Reward ratio {rr_ratio:.2f} below minimum {limits.min_risk_reward_ratio:.2f}.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
            risk_reward_ratio=rr_ratio,
        )

    # 7. Position sizing (capped at max_position_pct of equity and available cash)
    target_notional = min(account.equity_usd * limits.max_position_pct, account.cash_usd * 0.95)
    if target_notional < min_order_notional:
        return RiskDecision(
            approved=False,
            rejection_reason=f"Calculated notional ${target_notional:.2f} below minimum ${min_order_notional:.2f}.",
            final_entry=entry,
            final_stop_loss=stop_loss,
            final_take_profit=take_profit,
            risk_reward_ratio=rr_ratio,
        )

    qty = round(target_notional / entry, 6) if asset_type == "crypto" else round(target_notional / entry, 4)

    return RiskDecision(
        approved=True,
        notional_usd=round(target_notional, 2),
        qty=qty,
        final_entry=entry,
        final_stop_loss=stop_loss,
        final_take_profit=take_profit,
        risk_reward_ratio=rr_ratio,
    )
