"""Broker adapter interface and typed exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from futu_bot.models import (
    AccountCash,
    Bar,
    BrokerOrder,
    OptionContractMeta,
    OrderSide,
    Position,
    QuoteSnapshot,
)


class BrokerError(RuntimeError):
    """Generic broker/API failure."""


class AuthError(BrokerError):
    """Authentication or authorization failure (HTTP 401/403 or -12006/-12102/-9)."""


class RateLimitError(BrokerError):
    """Rate limit exceeded (HTTP 429 or ret_code -11)."""

    def __init__(self, message: str, retry_after_seconds: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class OrderSubmissionUncertainError(BrokerError):
    """Raised when POST /orders times out or drops after send.

    Callers MUST NOT blindly retry order submission; reconcile with
    get_today_orders() first (per Futu Q4 safety guidance).
    """


class BrokerAdapter(ABC):
    """Minimal broker contract decoupled from strategies, risk, and execution."""

    @abstractmethod
    def check_health(self) -> dict:
        """Verify connectivity (and clock drift for remote brokers)."""

    @abstractmethod
    def get_trading_days(self, start_date: str, end_date: str) -> list[str]:
        """Return US trading days (YYYY-MM-DD)."""

    @abstractmethod
    def get_snapshots(self, symbols: Sequence[str]) -> dict[str, QuoteSnapshot]:
        """Fetch real-time quote snapshots (including Greeks/IV/OI for options)."""

    @abstractmethod
    def get_daily_bars(
        self, symbol: str, count: int = 80, end_date: str | None = None
    ) -> list[Bar]:
        """Fetch ascending daily K-line bars."""

    @abstractmethod
    def get_option_expirations(self, underlying: str) -> list[tuple[str, int, str]]:
        """Return list of (expiry_date YYYY-MM-DD, dte, expiration_cycle)."""

    @abstractmethod
    def get_option_chain(
        self,
        underlying: str,
        start_expiry: str,
        end_expiry: str,
    ) -> list[OptionContractMeta]:
        """Fetch standard option contracts in expiry range."""

    @abstractmethod
    def get_option_iv_hv_summary(self, option_symbol: str) -> dict:
        """Return IV, HV, and volatility premium metadata for an option contract."""

    @abstractmethod
    def get_account_cash(self) -> AccountCash:
        """Fetch US margin paper account cash and NAV."""

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """Fetch current US margin paper positions."""

    @abstractmethod
    def get_today_orders(self) -> list[BrokerOrder]:
        """Fetch today's paper orders."""

    @abstractmethod
    def place_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        qty: int,
        limit_price: float,
    ) -> str:
        """Submit a LIMIT order to the paper account and return order_id."""

    @abstractmethod
    def modify_order(
        self,
        order_id: str,
        new_qty: int,
        new_price: float,
    ) -> str:
        """Modify an active order's qty and limit price."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> str:
        """Cancel an open order (idempotent when already cancelled)."""
