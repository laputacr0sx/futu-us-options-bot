"""Multi-leg limit-only execution manager with auto-unwind and timeout reconciliation."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from futu_bot.broker.base import (
    BrokerAdapter,
    BrokerError,
    OrderSubmissionUncertainError,
)
from futu_bot.config import ExecutionConfig
from futu_bot.models import (
    BrokerOrder,
    OrderLeg,
    OrderSide,
    OrderStatus,
    SpreadStatus,
    TrackedSpread,
    TradeIntent,
    normalize_us_symbol,
)

if TYPE_CHECKING:
    from futu_bot.storage.firestore_ledger import FirestoreLedger
    from futu_bot.storage.ledger import TradeLedger

logger = logging.getLogger(__name__)


def _round_tick(price: float, tick: float = 0.01) -> float:
    rounded = round(round(price / tick) * tick, 2)
    return max(tick, rounded)


class ExecutionManager:
    """Executes multi-leg option intents safely using limit-only mid-price orders."""

    def __init__(
        self,
        broker: BrokerAdapter,
        ledger: TradeLedger | FirestoreLedger,
        config: ExecutionConfig,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.broker = broker
        self.ledger = ledger
        self.cfg = config
        self._sleep_fn = sleep_fn

    def _step_limit_price(
        self,
        leg: OrderLeg,
        step_idx: int,
    ) -> float:
        mid = leg.expected_mid
        max_slip = max(self.cfg.tick_size, mid * self.cfg.max_slippage_pct)
        if self.cfg.max_reprice_steps <= 0:
            return _round_tick(mid, self.cfg.tick_size)

        fraction = min(1.0, step_idx / float(self.cfg.max_reprice_steps))
        offset = max_slip * fraction
        if leg.side == OrderSide.BUY:
            target = min(mid + offset, leg.ask if leg.ask > 0 else mid + offset)
            return _round_tick(target, self.cfg.tick_size)
        target = max(mid - offset, leg.bid if leg.bid > 0 else mid - offset)
        return _round_tick(target, self.cfg.tick_size)

    def _reconcile_uncertain_order(
        self,
        known_order_ids: set[str],
        leg: OrderLeg,
        limit_price: float,
    ) -> BrokerOrder | None:
        """Search today's orders after a POST timeout instead of blindly retrying."""
        try:
            today_orders = self.broker.get_today_orders()
        except BrokerError as exc:
            logger.error("Failed to fetch today's orders for reconciliation: %s", exc)
            return None

        norm_sym = normalize_us_symbol(leg.symbol)
        for o in today_orders:
            if o.order_id in known_order_ids:
                continue
            if (
                normalize_us_symbol(o.symbol) == norm_sym
                and o.side == leg.side
                and o.qty == leg.qty
                and abs(o.price - limit_price) <= 0.02
            ):
                logger.warning("Reconciled timed-out submission to existing order %s", o.order_id)
                return o
        return None

    def _execute_single_leg(
        self,
        spread_id: str,
        leg: OrderLeg,
        *,
        note_prefix: str = "",
    ) -> tuple[bool, BrokerOrder | None]:
        known_ids = {o.order_id for o in self.broker.get_today_orders()}
        init_price = self._step_limit_price(leg, 0)
        order_id: str | None = None
        matched_order: BrokerOrder | None = None

        try:
            order_id = self.broker.place_limit_order(
                symbol=leg.symbol,
                side=leg.side,
                qty=leg.qty,
                limit_price=init_price,
            )
        except OrderSubmissionUncertainError as exc:
            logger.warning(
                "Order timeout for %s %s %s: %s", leg.side.value, leg.qty, leg.symbol, exc
            )
            matched_order = self._reconcile_uncertain_order(known_ids, leg, init_price)
            if matched_order is None:
                self.ledger.record_order(
                    order_id=f"UNCERTAIN-{uuid.uuid4().hex[:8]}",
                    spread_id=spread_id,
                    symbol=leg.symbol,
                    side=leg.side.value,
                    qty=leg.qty,
                    limit_price=init_price,
                    avg_fill_price=0.0,
                    filled_qty=0,
                    status="UNKNOWN_TIMEOUT",
                    slippage_vs_mid=0.0,
                    note=f"{note_prefix}timeout_not_found_on_broker",
                )
                return False, None
            order_id = matched_order.order_id
        except BrokerError as exc:
            logger.error(
                "Order rejected for %s %s %s: %s", leg.side.value, leg.qty, leg.symbol, exc
            )
            self.ledger.record_order(
                order_id=f"REJ-{uuid.uuid4().hex[:8]}",
                spread_id=spread_id,
                symbol=leg.symbol,
                side=leg.side.value,
                qty=leg.qty,
                limit_price=init_price,
                avg_fill_price=0.0,
                filled_qty=0,
                status=OrderStatus.REJECTED.value,
                slippage_vs_mid=0.0,
                note=f"{note_prefix}{exc}",
            )
            return False, None

        # Poll & bounded re-pricing loop
        last_price = init_price
        latest_order: BrokerOrder | None = matched_order

        for step in range(self.cfg.max_reprice_steps + 1):
            for _ in range(self.cfg.poll_attempts_per_step):
                orders_by_id = {o.order_id: o for o in self.broker.get_today_orders()}
                latest_order = orders_by_id.get(order_id)
                if latest_order is not None and latest_order.status.is_terminal:
                    break
                if self.cfg.poll_interval_seconds > 0:
                    self._sleep_fn(self.cfg.poll_interval_seconds)

            if latest_order is not None and latest_order.status == OrderStatus.FILLED:
                break
            if latest_order is not None and latest_order.status.is_terminal:
                break

            if step < self.cfg.max_reprice_steps:
                new_price = self._step_limit_price(leg, step + 1)
                if (
                    abs(new_price - last_price) >= self.cfg.tick_size
                    or self.cfg.max_reprice_steps > 0
                ):
                    try:
                        self.broker.modify_order(order_id, leg.qty, new_price)
                        last_price = new_price
                    except BrokerError as exc:
                        logger.warning("modify_order failed for %s: %s", order_id, exc)
                        break

        # If still open after all re-price steps, cancel it cleanly
        if latest_order is None or not latest_order.status.is_terminal:
            try:
                self.broker.cancel_order(order_id)
            except BrokerError as exc:
                logger.warning("cancel_order failed for %s: %s", order_id, exc)
            orders_by_id = {o.order_id: o for o in self.broker.get_today_orders()}
            latest_order = orders_by_id.get(order_id, latest_order)

        filled = latest_order is not None and latest_order.status == OrderStatus.FILLED
        avg_fill = latest_order.avg_fill_price if latest_order is not None else 0.0
        slippage = (
            (
                (avg_fill - leg.expected_mid)
                if leg.side == OrderSide.BUY
                else (leg.expected_mid - avg_fill)
            )
            if filled
            else 0.0
        )

        self.ledger.record_order(
            order_id=order_id,
            spread_id=spread_id,
            symbol=leg.symbol,
            side=leg.side.value,
            qty=leg.qty,
            limit_price=last_price,
            avg_fill_price=avg_fill,
            filled_qty=latest_order.filled_qty if latest_order else 0,
            status=latest_order.status.value if latest_order else OrderStatus.CANCELLED.value,
            slippage_vs_mid=round(slippage, 4),
            note=note_prefix.strip(),
        )
        return filled, latest_order

    def _unwind_filled_legs(
        self,
        spread_id: str,
        filled_legs: list[tuple[OrderLeg, BrokerOrder]],
    ) -> None:
        """Emergency unwind of filled protective long legs when a subsequent short leg fails."""
        logger.warning("Unwinding %d filled leg(s) for spread %s", len(filled_legs), spread_id)
        for leg, filled_order in reversed(filled_legs):
            unwind_side = OrderSide.SELL if leg.side == OrderSide.BUY else OrderSide.BUY
            # Use bid/ask aggressively enough to get out cleanly while still limit-only
            snap_map = self.broker.get_snapshots([leg.symbol])
            snap = snap_map.get(normalize_us_symbol(leg.symbol))
            unwind_px = (
                snap.bid_price
                if (snap and unwind_side == OrderSide.SELL and snap.bid_price > 0)
                else snap.ask_price
                if (snap and unwind_side == OrderSide.BUY and snap.ask_price > 0)
                else filled_order.avg_fill_price
            )
            unwind_leg = OrderLeg(
                symbol=leg.symbol,
                option_type=leg.option_type,
                strike=leg.strike,
                expiry_date=leg.expiry_date,
                side=unwind_side,
                qty=filled_order.filled_qty or leg.qty,
                expected_mid=_round_tick(unwind_px, self.cfg.tick_size),
                bid=snap.bid_price if snap else unwind_px,
                ask=snap.ask_price if snap else unwind_px,
                delta=leg.delta,
                open_interest=leg.open_interest,
                is_protective=False,
            )
            ok, _ = self._execute_single_leg(spread_id, unwind_leg, note_prefix="AUTO_UNWIND: ")
            if not ok:
                logger.critical("AUTO_UNWIND FAILED for %s on spread %s", leg.symbol, spread_id)

    def execute_intent(self, intent: TradeIntent) -> TrackedSpread | None:
        """Execute an approved OPEN_SPREAD or CLOSE_SPREAD intent safely."""
        if intent.action == "OPEN_SPREAD":
            return self._execute_open(intent)
        return self._execute_close(intent)

    def _execute_open(self, intent: TradeIntent) -> TrackedSpread:
        spread_id = intent.spread_id or f"sp-{uuid.uuid4().hex[:10]}"
        # Protective BUY legs ALWAYS first to guarantee zero naked short exposure.
        ordered_legs = sorted(
            intent.legs,
            key=lambda leg: 0 if leg.is_protective or leg.side == OrderSide.BUY else 1,
        )

        spread = TrackedSpread(
            spread_id=spread_id,
            strategy_name=intent.strategy_name,
            underlying=normalize_us_symbol(intent.underlying),
            expiry_date=intent.expiry_date,
            status=SpreadStatus.OPENING,
            contracts=intent.contracts,
            entry_credit_per_spread=round(intent.expected_net_credit * 100.0, 2),
            max_loss_per_spread=intent.max_loss_per_spread,
            legs_json=json.dumps([leg.model_dump(mode="json") for leg in ordered_legs]),
        )
        self.ledger.save_spread(spread)

        filled_legs: list[tuple[OrderLeg, BrokerOrder]] = []
        for leg in ordered_legs:
            ok, order = self._execute_single_leg(spread_id, leg, note_prefix="OPEN ")
            if not ok or order is None:
                if filled_legs:
                    self._unwind_filled_legs(spread_id, filled_legs)
                self.ledger.update_spread_status(
                    spread_id,
                    SpreadStatus.UNWOUND,
                    closed_at=datetime.now(UTC).isoformat(),
                    realized_pnl=0.0,
                    exit_reason=f"Leg {leg.symbol} failed to fill; unwound filled protective legs.",
                )
                spread.status = SpreadStatus.UNWOUND
                return spread
            filled_legs.append((leg, order))

        # Compute exact net entry credit from actual fill prices
        entry_records = []
        net_cash_total = 0.0
        for leg, order in filled_legs:
            rec = leg.model_dump(mode="json")
            rec["entry_fill_price"] = order.avg_fill_price
            entry_records.append(rec)
            # SELL brings cash (+), BUY pays cash (-)
            sign = 1.0 if leg.side == OrderSide.SELL else -1.0
            net_cash_total += sign * order.avg_fill_price * order.filled_qty * 100.0

        actual_credit_per_spread = round(net_cash_total / max(1, intent.contracts), 2)
        legs_json = json.dumps(entry_records)
        self.ledger.update_spread_status(
            spread_id,
            SpreadStatus.OPEN,
            legs_json=legs_json,
            entry_credit_per_spread=actual_credit_per_spread,
        )
        spread.status = SpreadStatus.OPEN
        spread.legs_json = legs_json
        spread.entry_credit_per_spread = actual_credit_per_spread
        return spread

    def _execute_close(self, intent: TradeIntent) -> TrackedSpread | None:
        if not intent.spread_id:
            raise ValueError("CLOSE_SPREAD intent requires spread_id")

        spread_id = intent.spread_id
        # On close, BUY-to-cover short legs ALWAYS go first before selling protective wings.
        ordered_legs = sorted(
            intent.legs,
            key=lambda leg: 0 if leg.side == OrderSide.BUY else 1,
        )

        self.ledger.update_spread_status(spread_id, SpreadStatus.CLOSING)

        open_spreads = {s.spread_id: s for s in self.ledger.list_spreads(limit=200)}
        tracked = open_spreads.get(spread_id)
        entry_credit_total = (
            tracked.entry_credit_per_spread * tracked.contracts if tracked is not None else 0.0
        )

        close_cash_total = 0.0
        all_ok = True
        for leg in ordered_legs:
            ok, order = self._execute_single_leg(spread_id, leg, note_prefix="CLOSE ")
            if not ok or order is None:
                all_ok = False
                continue
            sign = 1.0 if leg.side == OrderSide.SELL else -1.0
            close_cash_total += sign * order.avg_fill_price * order.filled_qty * 100.0

        if not all_ok:
            # Leave status OPEN so next cycle retries remaining close leg(s)
            self.ledger.update_spread_status(spread_id, SpreadStatus.OPEN)
            return tracked

        realized_pnl = round(entry_credit_total + close_cash_total, 2)
        closed_at = datetime.now(UTC).isoformat()
        self.ledger.update_spread_status(
            spread_id,
            SpreadStatus.CLOSED,
            closed_at=closed_at,
            realized_pnl=realized_pnl,
            exit_reason=intent.reason,
        )
        if tracked is not None:
            tracked.status = SpreadStatus.CLOSED
            tracked.closed_at = closed_at
            tracked.realized_pnl = realized_pnl
            tracked.exit_reason = intent.reason
        return tracked

    def reconcile_positions(self) -> list[dict]:
        """Compare OPEN spreads in SQLite against live broker positions."""
        open_spreads = self.ledger.get_open_spreads()
        expected: dict[str, int] = defaultdict(int)
        for sp in open_spreads:
            for leg in json.loads(sp.legs_json):
                sym = normalize_us_symbol(leg["symbol"])
                signed_qty = (
                    int(leg["qty"]) if leg["side"] == OrderSide.BUY.value else -int(leg["qty"])
                )
                expected[sym] += signed_qty

        actual: dict[str, int] = defaultdict(int)
        for pos in self.broker.get_positions():
            actual[normalize_us_symbol(pos.symbol)] += int(pos.qty)

        mismatches = [
            {
                "symbol": sym,
                "expected_qty": expected[sym],
                "actual_qty": actual[sym],
            }
            for sym in sorted(set(expected.keys()) | set(actual.keys()))
            if expected[sym] != actual[sym]
        ]
        if mismatches:
            logger.warning("Startup reconciliation mismatches detected: %s", mismatches)
        return mismatches
