from datetime import datetime, timezone
from typing import Optional
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from src.config import AssetConfig, AssetType, DEFAULT_WATCHLIST

INTERVAL_DEFAULT_PERIODS = {
    "5m": "7d",
    "15m": "14d",
    "30m": "30d",
    "1h": "90d",
    "1d": "2y",
}

class TechnicalIndicators(BaseModel):
    rsi_14: float = Field(..., description="14-period Relative Strength Index (0-100)")
    ema_20: float = Field(..., description="20-period Exponential Moving Average")
    ema_50: float = Field(..., description="50-period Exponential Moving Average")
    ema_200: float = Field(..., description="200-period Exponential Moving Average (macro trend filter)")
    macd: float = Field(..., description="MACD line (EMA12 - EMA26)")
    macd_signal: float = Field(..., description="9-period EMA of MACD line")
    macd_hist: float = Field(..., description="MACD histogram (MACD - Signal)")
    atr_14: float = Field(..., description="14-period Average True Range (volatility)")
    atr_pct: float = Field(..., description="ATR as a percentage of current close price")
    volume_ratio: float = Field(..., description="Latest volume divided by 20-period average volume")

class MarketSnapshot(BaseModel):
    data_symbol: str
    broker_symbol: str
    asset_type: AssetType
    timeframe: str
    candle_timestamp_utc: str
    fetched_at_utc: str
    current_price: float
    prev_close: float
    pct_change_1bar: float
    high_20bar: float
    low_20bar: float
    indicators: TechnicalIndicators
    trend_summary: str

def normalize_symbols(symbol: str, asset_type: Optional[AssetType] = None) -> tuple[str, str, AssetType]:
    """Resolve user ticker into (yfinance_symbol, alpaca_broker_symbol, asset_type)."""
    clean = symbol.strip().upper()
    is_crypto = (
        asset_type == "crypto"
        or clean.endswith("-USD")
        or clean.endswith("-USDT")
        or "/" in clean
    )

    if is_crypto:
        base = clean.replace("-USD", "").replace("-USDT", "").replace("/USD", "").replace("/USDT", "")
        return f"{base}-USD", f"{base}/USD", "crypto"

    return clean, clean, "stock"

def _compute_indicators(df: pd.DataFrame) -> TechnicalIndicators:
    """Compute deterministic technical indicators including EMA-200 from an OHLCV DataFrame."""
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    ema_200 = close.ewm(span=200, adjust=False).mean()

    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi_14 = 100 - (100 / (1 + rs))

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    avg_vol_20 = volume.rolling(window=20).mean()
    latest_avg_vol = float(avg_vol_20.iloc[-1])
    vol_ratio = (float(volume.iloc[-1]) / latest_avg_vol) if latest_avg_vol > 0 else 1.0

    latest_close = float(close.iloc[-1])
    latest_atr = float(atr_14.iloc[-1])

    return TechnicalIndicators(
        rsi_14=round(float(rsi_14.iloc[-1]), 2),
        ema_20=round(float(ema_20.iloc[-1]), 4),
        ema_50=round(float(ema_50.iloc[-1]), 4),
        ema_200=round(float(ema_200.iloc[-1]), 4),
        macd=round(float(macd.iloc[-1]), 4),
        macd_signal=round(float(macd_signal.iloc[-1]), 4),
        macd_hist=round(float(macd_hist.iloc[-1]), 4),
        atr_14=round(latest_atr, 4),
        atr_pct=round((latest_atr / latest_close) * 100, 2),
        volume_ratio=round(vol_ratio, 2),
    )

def fetch_market_snapshot(
    symbol: str,
    asset_type: Optional[AssetType] = None,
    period: Optional[str] = None,
    interval: str = "1h",
) -> MarketSnapshot:
    """Fetch OHLCV bars and return a validated MarketSnapshot for autonomous evaluation."""
    data_sym, broker_sym, resolved_type = normalize_symbols(symbol, asset_type)
    resolved_period = period or INTERVAL_DEFAULT_PERIODS.get(interval, "90d")

    ticker = yf.Ticker(data_sym)
    df = ticker.history(period=resolved_period, interval=interval, auto_adjust=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close", "High", "Low"])
    if df.empty or len(df) < 205:
        raise ValueError(
            f"Insufficient market data for '{data_sym}' ({resolved_period} @ {interval}) "
            f"(got {len(df)} bars; need >= 205 for EMA-200 warmup)."
        )

    indicators = _compute_indicators(df)

    last_idx = df.index[-1]
    if getattr(last_idx, "tzinfo", None) is None:
        candle_ts = last_idx.tz_localize("UTC").isoformat()
    else:
        candle_ts = last_idx.tz_convert("UTC").isoformat()

    current_price = round(float(df["Close"].iloc[-1]), 4)
    prev_close = round(float(df["Close"].iloc[-2]), 4)
    pct_change = round(((current_price - prev_close) / prev_close) * 100, 2)
    high_20 = round(float(df["High"].tail(20).max()), 4)
    low_20 = round(float(df["Low"].tail(20).min()), 4)

    if current_price > indicators.ema_20 > indicators.ema_50 > indicators.ema_200:
        trend_summary = "Strong Bullish alignment (Price > EMA20 > EMA50 > EMA200)"
    elif current_price < indicators.ema_20 < indicators.ema_50 < indicators.ema_200:
        trend_summary = "Strong Bearish alignment (Price < EMA20 < EMA50 < EMA200)"
    elif current_price < indicators.ema_200:
        trend_summary = "Macro Bearish regime (Price below EMA200)"
    else:
        trend_summary = "Macro Bullish / Consolidating (Price above EMA200)"

    return MarketSnapshot(
        data_symbol=data_sym,
        broker_symbol=broker_sym,
        asset_type=resolved_type,
        timeframe=interval,
        candle_timestamp_utc=candle_ts,
        fetched_at_utc=datetime.now(timezone.utc).isoformat(),
        current_price=current_price,
        prev_close=prev_close,
        pct_change_1bar=pct_change,
        high_20bar=high_20,
        low_20bar=low_20,
        indicators=indicators,
        trend_summary=trend_summary,
    )

def fetch_watchlist_snapshots(
    watchlist: list[AssetConfig] = DEFAULT_WATCHLIST,
    period: Optional[str] = None,
    interval: str = "1h",
) -> list[MarketSnapshot]:
    """Fetch snapshots across the entire multi-asset watchlist without crashing on single-symbol errors."""
    snapshots: list[MarketSnapshot] = []
    for asset in watchlist:
        try:
            snap = fetch_market_snapshot(
                symbol=asset.data_symbol,
                asset_type=asset.asset_type,
                period=period,
                interval=interval,
            )
            snapshots.append(snap)
        except Exception as exc:
            print(f"[WARN] Skipping {asset.data_symbol}: {exc}")
    return snapshots
