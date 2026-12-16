from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Literal

import ollama
import requests
import yfinance as yf
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SentimentSnapshot(BaseModel):
    sentiment_score: float = Field(ge=-1.0, le=1.0, default=0.0)
    catalyst_type: Literal[
        "earnings", "macro", "regulatory", "social_hype", "market_chatter", "none"
    ] = "none"
    headline_count: int = Field(ge=0, default=0)
    summary: str = "No recent catalyst headlines."


def _fetch_alpaca_headlines(
    symbol: str,
    as_of_utc: datetime,
    api_key: str,
    secret_key: str,
    lookback_hours: int = 12,
    limit: int = 8,
) -> list[str]:
    if not api_key or not secret_key:
        return []
    try:
        client = NewsClient(api_key=api_key, secret_key=secret_key)
        clean_sym = symbol.replace("/", "")  # e.g., BTC/USD -> BTCUSD
        start_utc = as_of_utc - timedelta(hours=lookback_hours)
        req = NewsRequest(
            symbols=clean_sym,
            start=start_utc,
            end=as_of_utc,
            limit=limit,
        )
        res = client.get_news(req)
        articles = res.data.get("news", []) if hasattr(res, "data") else []
        return [
            f"[{a.created_at.strftime('%H:%M UTC')}] {a.headline}"
            for a in articles
            if getattr(a, "headline", None)
        ]
    except Exception as exc:
        logger.debug("Alpaca news fallback triggered for %s: %s", symbol, exc)
        return []


def _fetch_yfinance_headlines(
    yf_symbol: str, as_of_utc: datetime, lookback_hours: int = 12, limit: int = 6
) -> list[str]:
    try:
        cutoff_ts = (as_of_utc - timedelta(hours=lookback_hours)).timestamp()
        end_ts = as_of_utc.timestamp()
        items = yf.Ticker(yf_symbol).news or []
        headlines: list[str] = []
        for item in items:
            content = item.get("content", item)
            title = content.get("title")
            pub_date = content.get("pubDate")
            if not title:
                continue
            if pub_date:
                ts = datetime.fromisoformat(pub_date.replace("Z", "+00:00")).timestamp()
                if not (cutoff_ts <= ts <= end_ts):
                    continue
            headlines.append(title)
            if len(headlines) >= limit:
                break
        return headlines
    except Exception as exc:
        logger.debug("yfinance news fetch failed for %s: %s", yf_symbol, exc)
        return []


def _fetch_crypto_fng() -> str | None:
    try:
        resp = requests.get("https://alternative.me", timeout=4)
        data = resp.json().get("data", [])
        if data:
            return f"Crypto Fear & Greed Index: {data[0]['value']}/100 ({data[0]['value_classification']})"
    except Exception:
        return None
    return None


def evaluate_shadow_sentiment(
    broker_symbol: str,
    yf_symbol: str,
    asset_type: str,
    candle_timestamp_utc: datetime,
    model_name: str = "gemma4:12b",
    alpaca_key: str = "",
    alpaca_secret: str = "",
) -> SentimentSnapshot:
    """Collects point-in-time news/macro sentiment for shadow logging only."""
    if candle_timestamp_utc.tzinfo is None:
        candle_timestamp_utc = candle_timestamp_utc.replace(tzinfo=timezone.utc)

    headlines = _fetch_alpaca_headlines(
        broker_symbol, candle_timestamp_utc, alpaca_key, alpaca_secret
    )
    if not headlines:
        headlines = _fetch_yfinance_headlines(yf_symbol, candle_timestamp_utc)

    if asset_type == "crypto":
        fng = _fetch_crypto_fng()
        if fng:
            headlines.append(fng)

    if not headlines:
        return SentimentSnapshot(headline_count=0)

    prompt = (
        f"You are a quantitative financial sentiment parser for {broker_symbol} ({asset_type}).\n"
        "Analyze ONLY the point-in-time headlines below and return strict JSON matching:\n"
        '{"sentiment_score": float (-1.0 bearish to +1.0 bullish), '
        '"catalyst_type": "earnings"|"macro"|"regulatory"|"social_hype"|"market_chatter"|"none", '
        '"headline_count": int, "summary": "concise 1-sentence catalyst summary"}\n\n'
        "Headlines:\n" + "\n".join(f"- {h}" for h in headlines)
    )

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            format=SentimentSnapshot.model_json_schema(),
            options={"temperature": 0.0},
        )
        raw = json.loads(response["message"]["content"])
        parsed = SentimentSnapshot.model_validate(raw)
        parsed.headline_count = len(headlines)
        return parsed
    except Exception as exc:
        logger.warning("Shadow sentiment LLM parse failed for %s: %s", broker_symbol, exc)
        return SentimentSnapshot(
            headline_count=len(headlines),
            summary="Shadow sentiment parse fallback.",
        )
