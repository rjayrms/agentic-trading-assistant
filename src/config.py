from pathlib import Path
from typing import Dict, List, Literal
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LEDGER_DB_PATH = DATA_DIR / "trade_ledger.db"


class AppSettings(BaseSettings):
    """Environment-backed runtime and broker settings."""

    paper_mode: bool = True
    autonomous_enabled: bool = True
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


SETTINGS = AppSettings()

# Configurable Ollama Models (MVP: single model; Scaling: swap per role)
MODELS: Dict[str, str] = {
    "analyst": "gemma4:12b",
    "strategist": "gemma4:12b",
}
LLM_TEMPERATURE = 0.0

AssetType = Literal["stock", "crypto"]


class AssetConfig(BaseModel):
    data_symbol: str       # yfinance format (e.g., "BTC-USD", "NVDA")
    broker_symbol: str     # Alpaca format (e.g., "BTC/USD", "NVDA")
    asset_type: AssetType
    min_order_notional: float = Field(default=10.0, gt=0)


# Unified Multi-Asset Watchlist (Stocks + Crypto)
DEFAULT_WATCHLIST: List[AssetConfig] = [
    AssetConfig(data_symbol="SPY", broker_symbol="SPY", asset_type="stock"),
    AssetConfig(data_symbol="NVDA", broker_symbol="NVDA", asset_type="stock"),
    AssetConfig(data_symbol="BTC-USD", broker_symbol="BTC/USD", asset_type="crypto"),
    AssetConfig(data_symbol="ETH-USD", broker_symbol="ETH/USD", asset_type="crypto"),
    AssetConfig(data_symbol="SOL-USD", broker_symbol="SOL/USD", asset_type="crypto"),
]


class AutonomousRiskLimits(BaseModel):
    """Hard-coded circuit breakers enforced in Python before any autonomous order."""

    min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)     # Minimum LLM confidence floor
    max_position_pct: float = Field(default=0.05, gt=0, le=1.0)       # Max 5% equity per trade
    max_open_positions: int = Field(default=3, ge=1)                  # Max 3 concurrent trades
    max_daily_drawdown_pct: float = Field(default=0.02, gt=0, le=1.0) # Halt at 2% daily loss
    default_stop_loss_pct: float = Field(default=0.03, gt=0, le=1.0)  # Mandatory 3% stop-loss (stocks)
    crypto_stop_loss_pct: float = Field(default=0.05, gt=0, le=1.0)   # Wider 5% stop-loss floor (crypto)
    min_risk_reward_ratio: float = Field(default=1.5, gt=0)           # Minimum 1.5:1 R/R
    cooldown_minutes: int = Field(default=60, ge=1)                   # Prevent duplicate symbol orders


DEFAULT_RISK_LIMITS = AutonomousRiskLimits()
