"""Application configuration loaded from .env with strict safety defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Exchange settings
    exchange_name: str = "blofin"
    blofin_api_key: str = ""
    blofin_secret: str = ""
    blofin_password: str = ""

    # Safety: DRY_RUN by default
    dry_run: bool = True

    # Default Risk & Leverage Parameters
    default_total_risk_pct: float = Field(default=1.0, gt=0.0, le=10.0)
    default_sl_pct: float = Field(default=7.0, gt=0.5, le=25.0)
    default_leverage: int = Field(default=7, ge=1, le=20)
    default_basket_size: int = Field(default=5, ge=1, le=10)
    default_auto_tp_enabled: bool = False  # User preference: OFF by default
    default_tp_sl_multiplier: float = Field(default=2.0, gt=0.2, le=10.0)
    default_entry_mode: Literal["limit_chase", "market"] = "limit_chase"

    # Limit Chase Parameters
    chase_poll_sec: float = Field(default=1.5, ge=0.3, le=10.0)
    chase_timeout_sec: float = Field(default=40.0, ge=3.0, le=180.0)
    chase_max_drift_pct: float = Field(default=0.60, ge=0.05, le=3.0)
    chase_requote_threshold_pct: float = Field(default=0.03, ge=0.0, le=1.0)
    chase_stale_requote_sec: float = Field(default=4.5, ge=0.5, le=30.0)
    chase_fallback_market: bool = True  # User preference: fallback to market

    # Hard Safety Guardrails (server-side)
    max_total_risk_pct: float = Field(default=2.5, gt=0.1, le=10.0)
    max_basket_margin_usdt: float = Field(default=0.0, ge=0.0)  # 0 = disabled
    auto_flatten_on_sl_fail: bool = False  # User preference: leave open + red banner

    # Dry-run starting virtual equity
    dry_run_equity_usdt: float = Field(default=10000.0, gt=0.0)

    # Market Data & Scanner
    default_btc_feed: Literal["binance", "blofin"] = "binance"
    scanner_refresh_minutes: int = Field(default=15, ge=1, le=120)
    top_n_universe: int = Field(default=20, ge=10, le=50)
    volume_lookback_days: int = Field(default=7, ge=3, le=30)

    # Server
    host: str = "127.0.0.1"
    port: int = 8088

    @property
    def data_dir(self) -> Path:
        path = PROJECT_ROOT / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.db"

    @property
    def frontend_dir(self) -> Path:
        return PROJECT_ROOT / "frontend"

    @property
    def has_credentials(self) -> bool:
        return bool(
            self.blofin_api_key.strip()
            and self.blofin_secret.strip()
            and self.blofin_password.strip()
        )


def get_settings() -> Settings:
    return Settings()
