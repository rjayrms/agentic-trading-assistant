from typing import List, Literal, Optional
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

SUB_HOURLY_INTERVALS = {"1m", "2m", "5m", "15m", "30m"}

class StrategyParams(BaseModel):
    """Tunable strategy parameters aligned with realistic broker execution rules."""

    ema_fast: int = Field(default=20, ge=5, le=60)
    ema_slow: int = Field(default=50, ge=20, le=200)
    rsi_entry_min: float = Field(default=45.0, ge=20.0, le=65.0)
    rsi_entry_max: float = Field(default=68.0, ge=50.0, le=85.0)
    min_volume_ratio: float = Field(default=1.0, ge=0.5, le=3.5)
    atr_stop_mult: float = Field(default=1.5, ge=0.5, le=6.0)
    atr_tp_mult: float = Field(default=3.0, ge=1.0, le=12.0)
    allow_short: bool = Field(default=True, description="Enable short entries on marginable stocks")
    use_ema200_filter: bool = Field(default=True, description="Require price aligned with EMA-200 macro trend")
    rationale: str = Field(default="EMA-200 filtered trend strategy with equity short support.")

class BacktestMetrics(BaseModel):
    """Objective performance scorecard for a strategy run."""

    symbol: str
    split: Literal["train", "validation"]
    total_trades: int
    win_rate_pct: float
    net_return_pct: float
    max_drawdown_pct: float
    profit_factor: float
    sharpe_estimate: float

def _prepare_backtest_df(df: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    """Compute indicators including macro EMA-200 dynamically for candidate StrategyParams."""
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    vol = out["Volume"]

    out["ema_fast"] = close.ewm(span=params.ema_fast, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=params.ema_slow, adjust=False).mean()
    out["ema_200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    out["rsi"] = 100 - (100 / (1 + rs))

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    avg_vol = vol.rolling(window=20).mean()
    out["vol_ratio"] = (vol / avg_vol).fillna(1.0)
    return out.dropna()

def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    params: StrategyParams,
    split: Literal["train", "validation"] = "train",
    initial_capital: float = 10000.0,
    position_pct: float = 0.05,
    fee_pct: float = 0.001,  # 0.10% simulated slippage + fee per side
) -> BacktestMetrics:
    """Simulate bar-by-bar trades matching Alpaca rules (bidirectional stocks; long-only spot crypto)."""
    data = _prepare_backtest_df(df, params)

    is_crypto = symbol.endswith("-USD") or "/" in symbol
    can_short = params.allow_short and not is_crypto

    equity = initial_capital
    peak_equity = initial_capital
    max_dd = 0.0

    position_side: Optional[Literal["LONG", "SHORT"]] = None
    entry_price = 0.0
    stop_price = 0.0
    tp_price = 0.0
    qty = 0.0

    trade_returns: List[float] = []
    gross_profit = 0.0
    gross_loss = 0.0

    for _, row in data.iterrows():
        price = float(row["Close"])
        high = float(row["High"])
        low = float(row["Low"])
        atr = float(row["atr"])

        if position_side == "LONG":
            exit_price = None
            if low <= stop_price:
                exit_price = stop_price
            elif high >= tp_price:
                exit_price = tp_price

            if exit_price is not None:
                proceeds = qty * exit_price * (1.0 - fee_pct)
                cost = qty * entry_price * (1.0 + fee_pct)
                pnl = proceeds - cost
                equity += pnl
                trade_returns.append(pnl / cost)
                if pnl > 0:
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)
                position_side = None

                peak_equity = max(peak_equity, equity)
                max_dd = max(max_dd, (peak_equity - equity) / peak_equity)

        elif position_side == "SHORT":
            exit_price = None
            if high >= stop_price:
                exit_price = stop_price
            elif low <= tp_price:
                exit_price = tp_price

            if exit_price is not None:
                entry_credit = qty * entry_price * (1.0 - fee_pct)
                cover_cost = qty * exit_price * (1.0 + fee_pct)
                pnl = entry_credit - cover_cost
                notional = qty * entry_price
                equity += pnl
                trade_returns.append(pnl / notional)
                if pnl > 0:
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)
                position_side = None

                peak_equity = max(peak_equity, equity)
                max_dd = max(max_dd, (peak_equity - equity) / peak_equity)

        else:
            vol_ok = row["vol_ratio"] >= params.min_volume_ratio

            # --- LONG Entry Check (All Assets) ---
            long_macro_ok = (price > row["ema_200"] and row["ema_slow"] > row["ema_200"]) if params.use_ema200_filter else True
            long_trend_ok = price > row["ema_fast"] > row["ema_slow"]
            long_rsi_ok = params.rsi_entry_min <= row["rsi"] <= params.rsi_entry_max

            if long_macro_ok and long_trend_ok and long_rsi_ok and vol_ok:
                notional = equity * position_pct
                entry_price = price
                qty = notional / entry_price
                stop_price = entry_price - (params.atr_stop_mult * atr)
                tp_price = entry_price + (params.atr_tp_mult * atr)
                position_side = "LONG"
                continue

            # --- SHORT Entry Check (Marginable Stocks Only) ---
            if can_short:
                short_macro_ok = (price < row["ema_200"] and row["ema_slow"] < row["ema_200"]) if params.use_ema200_filter else True
                short_trend_ok = price < row["ema_fast"] < row["ema_slow"]
                short_rsi_min = 100.0 - params.rsi_entry_max
                short_rsi_max = 100.0 - params.rsi_entry_min
                short_rsi_ok = short_rsi_min <= row["rsi"] <= short_rsi_max

                if short_macro_ok and short_trend_ok and short_rsi_ok and vol_ok:
                    notional = equity * position_pct
                    entry_price = price
                    qty = notional / entry_price
                    stop_price = entry_price + (params.atr_stop_mult * atr)
                    tp_price = entry_price - (params.atr_tp_mult * atr)
                    position_side = "SHORT"

    total_trades = len(trade_returns)
    wins = sum(1 for r in trade_returns if r > 0)
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    net_ret = ((equity - initial_capital) / initial_capital) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (2.0 if gross_profit > 0 else 0.0)

    if len(trade_returns) > 1:
        s = pd.Series(trade_returns)
        sharpe = float((s.mean() / s.std()) * (len(trade_returns) ** 0.5)) if s.std() > 0 else 0.0
    else:
        sharpe = 0.0

    return BacktestMetrics(
        symbol=symbol,
        split=split,
        total_trades=total_trades,
        win_rate_pct=round(win_rate, 2),
        net_return_pct=round(net_ret, 2),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        profit_factor=round(profit_factor, 2),
        sharpe_estimate=round(sharpe, 2),
    )

def load_train_val_data(symbol: str, period: str = "1y", interval: str = "1h") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch historical bars (clamping sub-hourly intervals to yfinance's 60d max) and split 70/30."""
    effective_period = period
    if interval in SUB_HOURLY_INTERVALS and period in {"6mo", "1y", "2y", "5y", "max"}:
        effective_period = "60d"

    df = yf.Ticker(symbol).history(period=effective_period, interval=interval, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close", "High", "Low"])
    if len(df) < 220:
        raise ValueError(
            f"Insufficient bars returned for {symbol} ({effective_period} @ {interval}): got {len(df)} (need >= 220 for EMA-200)."
        )

    split_idx = int(len(df) * 0.70)
    return df.iloc[:split_idx], df.iloc[split_idx:]
