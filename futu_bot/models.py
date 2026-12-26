"""Core domain models shared across broker, strategy, risk, execution, and ledger."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class OptionType(StrEnum):
    CALL = "CALL"
    PUT = "PUT"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(StrEnum):
    PENDING_NEW = "PENDING_NEW"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    PARTIAL_CANCELLED = "PARTIAL_CANCELLED"

    @property
    def is_terminal(self) -> bool:
        return self in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.PARTIAL_CANCELLED,
        )


class SpreadStatus(StrEnum):
    OPENING = "OPENING"
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    UNWOUND = "UNWOUND"


def normalize_us_symbol(symbol: str) -> str:
    """Ensure US market prefix format (e.g. 'SPY' -> 'US.SPY')."""
    s = symbol.strip().upper()
    if "." not in s:
        return f"US.{s}"
    return s


def strip_market_prefix(symbol: str) -> str:
    """Remove leading market prefix (e.g. 'US.SPY260130P00575000' -> 'SPY260130P00575000')."""
    s = symbol.strip().upper()
    if s.startswith("US."):
        return s[3:]
    return s


class Bar(BaseModel):
    date: str
    time_key: int
    open: float
    high: float
    low: float
    close: float
    volume: int = 0


class QuoteSnapshot(BaseModel):
    code: str
    last_price: float
    bid_price: float = 0.0
    ask_price: float = 0.0
    bid_vol: int = 0
    ask_vol: int = 0
    volume: int = 0
    option_valid: bool = False
    option_type: OptionType | None = None
    strike_price: float = 0.0
    expiry_date: str | None = None
    dte: int = 0
    iv_pct: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    rho: float = 0.0
    open_interest: int = 0
    contract_multiplier: int = 100

    @property
    def mid_price(self) -> float:
        if self.bid_price > 0 and self.ask_price > 0:
            return (self.bid_price + self.ask_price) / 2.0
        return self.last_price

    @property
    def spread_pct(self) -> float:
        mid = self.mid_price
        if mid <= 0 or self.ask_price < self.bid_price:
            return 1.0
        return (self.ask_price - self.bid_price) / mid


class OptionContractMeta(BaseModel):
    code: str
    underlying: str
    option_type: OptionType
    strike_price: float
    expiry_date: str
    lot_size: int = 100
    expiration_cycle: str = "MONTH"


class AccountCash(BaseModel):
    account_id: str
    net_asset: float
    cash: float
    buying_power: float
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0


class Position(BaseModel):
    symbol: str
    qty: int  # Negative for short positions
    available_qty: int
    cost_price: float
    current_price: float
    market_value: float = 0.0
    unrealized_pnl: float = 0.0


class BrokerOrder(BaseModel):
    order_id: str
    symbol: str
    side: OrderSide
    order_type: str = "LIMIT"
    qty: int
    filled_qty: int = 0
    price: float
    avg_fill_price: float = 0.0
    status: OrderStatus
    create_time_us: int = 0
    update_time_us: int = 0


class OrderLeg(BaseModel):
    symbol: str
    option_type: OptionType
    strike: float
    expiry_date: str
    side: OrderSide
    qty: int
    expected_mid: float
    bid: float
    ask: float
    delta: float
    open_interest: int
    is_protective: bool = False


class TradeIntent(BaseModel):
    intent_id: str
    action: Literal["OPEN_SPREAD", "CLOSE_SPREAD"]
    strategy_name: str
    underlying: str
    expiry_date: str
    legs: list[OrderLeg]
    contracts: int = Field(ge=1)
    expected_net_credit: float  # Per share (multiply by 100 for per spread; negative = debit)
    max_loss_per_spread: float  # Dollar value per 1x spread
    total_max_loss: float  # Dollar value across all contracts
    dte: int
    reason: str
    spread_id: str | None = None


class TrackedSpread(BaseModel):
    spread_id: str
    strategy_name: str
    underlying: str
    expiry_date: str
    status: SpreadStatus
    contracts: int
    entry_credit_per_spread: float  # Dollar credit per 1x spread (e.g. 135.0)
    max_loss_per_spread: float  # Dollar max loss per 1x spread (e.g. 365.0)
    legs_json: str
    opened_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    closed_at: str | None = None
    realized_pnl: float | None = None
    exit_reason: str | None = None


class RiskDecision(BaseModel):
    approved: bool
    reasons: list[str] = Field(default_factory=list)
    adjusted_contracts: int = 0


class TrendRegime(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    SIDEWAYS = "SIDEWAYS"
    OVERBOUGHT_BOUNCE = "OVERBOUGHT_BOUNCE"
    OVERSOLD_DROP = "OVERSOLD_DROP"


class VolatilityRegime(StrEnum):
    LOW_IV = "LOW_IV"
    NORMAL_IV = "NORMAL_IV"
    HIGH_IV = "HIGH_IV"


class MarketEvent(BaseModel):
    event_date: str
    name: str
    impact: Literal["HIGH", "MEDIUM"] = "HIGH"


class MarketRegimeSnapshot(BaseModel):
    underlying: str
    as_of_date: str
    spot: float
    sma_20: float | None = None
    sma_50: float | None = None
    return_5d_pct: float = 0.0
    rsi_14: float | None = None
    iv_pct: float
    hv_20_pct: float
    iv_hv_ratio: float
    iv_rank_pct: float | None = None
    vix_level: float | None = None
    trend_regime: TrendRegime
    volatility_regime: VolatilityRegime
    upcoming_events: list[MarketEvent] = Field(default_factory=list)
    source: str = "live"


class StrategyRecommendation(BaseModel):
    underlying: str
    as_of_date: str
    recommended_strategy: Literal[
        "bull_put_credit_spread",
        "bear_call_credit_spread",
        "iron_condor",
        "bull_call_debit_spread",
        "bear_put_debit_spread",
        "stand_aside",
    ]
    alternative_strategy: str | None = None
    avoid_strategies: list[str] = Field(default_factory=list)
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = "MEDIUM"
    size_multiplier: float = Field(default=1.0, ge=0.0, le=1.0)
    target_dte_min: int = 30
    target_dte_max: int = 45
    suggested_params: dict[str, Any] = Field(default_factory=dict)
    rationale: list[str] = Field(default_factory=list)
    regime: MarketRegimeSnapshot
