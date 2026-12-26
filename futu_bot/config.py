"""Typed configuration with a hard paper-trading environment lock."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class FutuConfig(BaseModel):
    api_host: str = "https://webapi.futunn.com"
    auth_method: Literal["appkey", "oauth"] = "appkey"
    sign_algorithm: Literal["Ed25519", "RSA-SHA256"] = "Ed25519"
    app_key: str = ""
    private_key_path: str = ""
    private_key_pem: str = ""
    oauth_client_id: str = ""
    oauth_access_token: str = ""
    oauth_refresh_token: str = ""
    sim_account_id: str = ""
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 10.0
    max_retries: int = 3
    max_clock_drift_seconds: float = 3.0

    @field_validator("api_host")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")


class StrategyConfig(BaseModel):
    min_dte: int = Field(default=30, ge=1)
    max_dte: int = Field(default=45, ge=1)
    exit_dte: int = Field(default=7, ge=0)
    short_put_delta: float = -0.22
    short_put_delta_min: float = -0.30
    short_put_delta_max: float = -0.15
    short_call_delta: float = 0.18
    wing_width: float = Field(default=5.0, gt=0)
    min_credit_width_ratio: float = Field(default=0.15, gt=0, lt=1)
    iron_condor_short_delta: float = 0.18
    iron_condor_min_credit_width_ratio: float = Field(default=0.20, gt=0, lt=1)
    iron_condor_max_sma_dev_pct: float = Field(default=0.03, gt=0)
    sma_period: int = Field(default=50, ge=2)
    sma_short_period: int = Field(default=20, ge=2)
    hv_window: int = Field(default=20, ge=2)
    min_iv_hv_ratio: float = Field(default=1.05, gt=0)
    take_profit_pct: float = Field(default=0.50, gt=0, lt=1)
    stop_loss_credit_mult: float = Field(default=2.0, gt=1.0)
    debit_wing_width: float = Field(default=10.0, gt=0)
    max_debit_width_ratio: float = Field(default=0.62, gt=0, lt=1)
    max_debit_iv_hv_ratio: float = Field(default=1.05, gt=0)
    debit_take_profit_pct: float = Field(default=0.50, gt=0, lt=3.0)
    debit_stop_loss_pct: float = Field(default=0.45, gt=0, lt=1.0)
    overbought_rsi: float = Field(default=70.0, gt=50.0, lt=100.0)
    oversold_rsi: float = Field(default=30.0, gt=0.0, lt=50.0)
    low_iv_hv_threshold: float = Field(default=0.90, gt=0)
    high_iv_hv_threshold: float = Field(default=1.05, gt=0)
    default_contracts: int = Field(default=1, ge=1)


class RiskConfig(BaseModel):
    max_risk_per_trade_pct: float = Field(default=0.02, gt=0, le=0.25)
    max_daily_drawdown_pct: float = Field(default=0.03, gt=0, le=0.50)
    max_open_spreads_total: int = Field(default=4, ge=1)
    max_open_spreads_per_underlying: int = Field(default=1, ge=1)
    max_bid_ask_spread_pct: float = Field(default=0.08, gt=0, lt=1)
    min_bid_price: float = Field(default=0.05, ge=0)
    min_open_interest: int = Field(default=250, ge=0)
    min_dte: int = Field(default=30, ge=1)
    max_dte: int = Field(default=45, ge=1)
    blocked_underlyings: list[str] = Field(
        default_factory=lambda: ["US..SPX", "US.SPX", "US..NDX", "US.NDX"]
    )


class ExecutionConfig(BaseModel):
    max_reprice_steps: int = Field(default=3, ge=0)
    poll_interval_seconds: float = Field(default=1.0, ge=0.0)
    poll_attempts_per_step: int = Field(default=10, ge=1)
    max_slippage_pct: float = Field(default=0.05, ge=0, lt=0.50)
    tick_size: float = Field(default=0.01, gt=0)


class SessionConfig(BaseModel):
    timezone: str = "America/New_York"
    entry_start_hm: str = "09:40"
    entry_end_hm: str = "15:50"
    exit_start_hm: str = "09:35"
    exit_end_hm: str = "15:55"


class BotSettings(BaseModel):
    """Root settings model with strict paper-only trading_env guard."""

    trading_env: Literal["MOCK", "SIMULATE"] = "MOCK"
    universe: list[str] = Field(default_factory=lambda: ["US.SPY", "US.QQQ", "US.IWM"])
    active_strategy: Literal[
        "auto",
        "bull_put_credit_spread",
        "bear_call_credit_spread",
        "iron_condor",
        "bull_call_debit_spread",
        "bear_put_debit_spread",
    ] = "bull_put_credit_spread"
    sqlite_path: str = "data/paper_ledger.db"
    storage_backend: Literal["sqlite", "firestore"] = "sqlite"
    firestore_project_id: str = ""
    firestore_database_id: str = ""
    http_port: int = Field(default=8080, ge=1, le=65535)
    poll_interval_seconds: int = Field(default=60, ge=1)
    risk_free_rate: float = 0.0425
    futu: FutuConfig = Field(default_factory=FutuConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)


def load_settings(config_path: str | Path | None = None) -> BotSettings:
    """Load settings from JSON file and apply safe environment variable overrides."""
    path_str = (
        str(config_path)
        if config_path
        else os.environ.get("BOT_CONFIG_PATH", "config/settings.json")
    )
    path = Path(path_str)
    data: dict = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

    fb_cfg_path = Path("firebase-applet-config.json")
    if fb_cfg_path.exists():
        try:
            fb_cfg = json.loads(fb_cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fb_cfg = {}
        if fb_cfg.get("projectId") and not data.get("firestore_project_id"):
            data["firestore_project_id"] = str(fb_cfg["projectId"])
        if fb_cfg.get("firestoreDatabaseId") and not data.get("firestore_database_id"):
            data["firestore_database_id"] = str(fb_cfg["firestoreDatabaseId"])
        if (
            os.environ.get("K_SERVICE")
            and data.get("firestore_project_id")
            and data.get("firestore_database_id")
            and not os.environ.get("BOT_STORAGE_BACKEND")
        ):
            data["storage_backend"] = "firestore"

    futu_data = dict(data.get("futu", {}))
    env_map_root = {
        "FUTU_TRADING_ENV": "trading_env",
        "BOT_ACTIVE_STRATEGY": "active_strategy",
        "BOT_SQLITE_PATH": "sqlite_path",
        "BOT_STORAGE_BACKEND": "storage_backend",
        "FIRESTORE_PROJECT_ID": "firestore_project_id",
        "FIRESTORE_DATABASE_ID": "firestore_database_id",
        "PORT": "http_port",
    }
    for env_key, field_name in env_map_root.items():
        val = os.environ.get(env_key)
        if val is not None and val != "":
            data[field_name] = int(val) if field_name == "http_port" else val

    env_map_futu = {
        "FUTU_API_HOST": "api_host",
        "FUTU_AUTH_METHOD": "auth_method",
        "FUTU_SIGN_ALGORITHM": "sign_algorithm",
        "FUTU_APP_KEY": "app_key",
        "FUTU_PRIVATE_KEY_PATH": "private_key_path",
        "FUTU_PRIVATE_KEY_PEM": "private_key_pem",
        "FUTU_OAUTH_CLIENT_ID": "oauth_client_id",
        "FUTU_OAUTH_ACCESS_TOKEN": "oauth_access_token",
        "FUTU_OAUTH_REFRESH_TOKEN": "oauth_refresh_token",
        "FUTU_SIM_ACCOUNT_ID": "sim_account_id",
    }
    for env_key, field_name in env_map_futu.items():
        val = os.environ.get(env_key)
        if val is not None and val != "":
            if field_name == "private_key_pem":
                val = val.replace("\\n", "\n")
            futu_data[field_name] = val

    data["futu"] = futu_data
    return BotSettings.model_validate(data)
