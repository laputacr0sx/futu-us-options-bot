"""Abstract pure-logic option strategy interface and shared exit helpers."""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence

from futu_bot.config import StrategyConfig
from futu_bot.models import (
    Bar,
    OptionContractMeta,
    OrderLeg,
    OrderSide,
    QuoteSnapshot,
    TrackedSpread,
    TradeIntent,
)


def compute_spread_buyback_per_spread(
    spread: TrackedSpread,
    snapshots: dict[str, QuoteSnapshot],
) -> tuple[float, int, bool]:
    """Return (buyback_debit_per_spread_dollars, min_dte, all_quotes_present)."""
    raw_legs = json.loads(spread.legs_json)
    buyback_per_share = 0.0
    min_dte = 999
    for leg in raw_legs:
        sym = leg["symbol"]
        snap = snapshots.get(sym)
        if snap is None:
            return 0.0, 0, False
        min_dte = min(min_dte, snap.dte)
        # Original SELL leg must be bought back (+); original BUY leg is sold (-).
        if leg["side"] == OrderSide.SELL.value:
            buyback_per_share += snap.mid_price
        else:
            buyback_per_share -= snap.mid_price
    return max(0.0, buyback_per_share) * 100.0, (0 if min_dte == 999 else min_dte), True


def build_credit_exit_intent(
    spread: TrackedSpread,
    snapshots: dict[str, QuoteSnapshot],
    cfg: StrategyConfig,
) -> TradeIntent | None:
    """Shared exit rulebook for credit spreads and iron condors: TP / SL / DTE."""
    buyback_dollars, min_dte, ok = compute_spread_buyback_per_spread(spread, snapshots)
    if not ok:
        return None

    tp_threshold = spread.entry_credit_per_spread * (1.0 - cfg.take_profit_pct)
    sl_threshold = spread.entry_credit_per_spread * cfg.stop_loss_credit_mult

    reason = ""
    if buyback_dollars <= tp_threshold:
        reason = (
            f"Take-profit hit: buyback ${buyback_dollars:.2f} <= "
            f"${tp_threshold:.2f} ({int(cfg.take_profit_pct * 100)}% max profit)"
        )
    elif buyback_dollars >= sl_threshold:
        reason = (
            f"Stop-loss hit: buyback ${buyback_dollars:.2f} >= "
            f"${sl_threshold:.2f} ({cfg.stop_loss_credit_mult:.1f}x credit)"
        )
    elif min_dte <= cfg.exit_dte:
        reason = f"Time exit hit: {min_dte} DTE <= exit threshold {cfg.exit_dte} DTE"
    else:
        return None

    raw_legs = json.loads(spread.legs_json)
    close_legs: list[OrderLeg] = []
    for leg in raw_legs:
        sym = leg["symbol"]
        snap = snapshots[sym]
        orig_side = OrderSide(leg["side"])
        close_side = OrderSide.BUY if orig_side == OrderSide.SELL else OrderSide.SELL
        close_legs.append(
            OrderLeg(
                symbol=sym,
                option_type=snap.option_type or leg["option_type"],
                strike=float(leg["strike"]),
                expiry_date=leg["expiry_date"],
                side=close_side,
                qty=int(leg["qty"]),
                expected_mid=round(snap.mid_price, 2),
                bid=snap.bid_price,
                ask=snap.ask_price,
                delta=snap.delta,
                open_interest=snap.open_interest,
                # On close, BUY-to-cover short legs go first to eliminate upside/assignment risk
                is_protective=(close_side == OrderSide.BUY),
            )
        )

    return TradeIntent(
        intent_id=f"close-{uuid.uuid4().hex[:10]}",
        action="CLOSE_SPREAD",
        strategy_name=spread.strategy_name,
        underlying=spread.underlying,
        expiry_date=spread.expiry_date,
        legs=close_legs,
        contracts=spread.contracts,
        expected_net_credit=-round(buyback_dollars / 100.0, 4),
        max_loss_per_spread=spread.max_loss_per_spread,
        total_max_loss=spread.max_loss_per_spread * spread.contracts,
        dte=min_dte,
        reason=reason,
        spread_id=spread.spread_id,
    )


class OptionStrategy(ABC):
    """Pure strategy interface consuming fetched market data and producing TradeIntents."""

    name: str

    @abstractmethod
    def generate_entry_intents(
        self,
        underlying: str,
        underlying_snapshot: QuoteSnapshot,
        daily_bars: Sequence[Bar],
        expirations: Sequence[tuple[str, int, str]],
        option_chain: Sequence[OptionContractMeta],
        option_snapshots: dict[str, QuoteSnapshot],
        hv_20_pct: float,
    ) -> list[TradeIntent]:
        """Return candidate OPEN_SPREAD intents for one underlying."""

    @abstractmethod
    def generate_exit_intents(
        self,
        open_spreads: Sequence[TrackedSpread],
        option_snapshots: dict[str, QuoteSnapshot],
    ) -> list[TradeIntent]:
        """Return CLOSE_SPREAD intents for spreads hitting TP/SL/DTE rules."""
