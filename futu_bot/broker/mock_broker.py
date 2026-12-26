"""Offline Black-Scholes-powered paper broker for testing and interactive demos."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from futu_bot.broker.base import BrokerAdapter, BrokerError, OrderSubmissionUncertainError
from futu_bot.models import (
    AccountCash,
    Bar,
    BrokerOrder,
    OptionContractMeta,
    OptionType,
    OrderSide,
    OrderStatus,
    Position,
    QuoteSnapshot,
    normalize_us_symbol,
)
from futu_bot.pricing.black_scholes import bs_price_and_greeks, compute_realized_hv


def format_occ_symbol(
    underlying: str, expiry_date: str, option_type: OptionType, strike: float
) -> str:
    """Format OCC-style Futu US option code, e.g. US.SPY260130P00575000."""
    ticker = normalize_us_symbol(underlying).split(".", 1)[1]
    d = date.fromisoformat(expiry_date)
    yymmdd = d.strftime("%y%m%d")
    cp = "C" if option_type == OptionType.CALL else "P"
    strike_int = round(strike * 1000)
    return f"US.{ticker}{yymmdd}{cp}{strike_int:08d}"


@dataclass
class _MockUnderlying:
    symbol: str
    spot: float
    base_iv_pct: float
    bars: list[Bar]
    strike_step: float = 5.0


@dataclass
class _MockOptionDef:
    code: str
    underlying: str
    option_type: OptionType
    strike: float
    expiry_date: str
    dte: int
    open_interest: int
    spread_pct: float = 0.03


FillMode = Literal["instant_at_mid", "require_reprice_steps", "reject_second_leg"]


class MockBroker(BrokerAdapter):
    """Deterministic offline US ETF + options simulator driven by Black-Scholes."""

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        rate: float = 0.0425,
        fill_mode: FillMode = "instant_at_mid",
        required_reprice_steps: int = 2,
        spread_pct_override: float | None = None,
        base_date: date | None = None,
        order_id_prefix: str = "MOCK",
    ) -> None:
        self.rate = rate
        self.fill_mode: FillMode = fill_mode
        self.required_reprice_steps = required_reprice_steps
        self.spread_pct_override = spread_pct_override
        self.current_date = base_date or date(2026, 12, 28)
        self.order_id_prefix = order_id_prefix

        self._cash = initial_cash
        self._realized_pnl = 0.0
        self._order_seq = 1000
        self._orders: dict[str, BrokerOrder] = {}
        self._order_reprice_counts: dict[str, int] = {}
        self._positions: dict[str, Position] = {}
        self._options: dict[str, _MockOptionDef] = {}
        self._underlyings: dict[str, _MockUnderlying] = {}
        self._place_count = 0
        self._timeout_once_on_symbol: str | None = None
        self._timeout_order_created: str | None = None

        self._expirations_dte = [7, 14, 30, 37, 45, 60]
        self._init_default_market()

    def _build_uptrend_bars(
        self, target_spot: float, n: int = 65, daily_vol: float = 0.0075
    ) -> list[Bar]:
        """Generate smooth deterministic uptrend bars so spot > SMA(50) and HV20 ~12%."""
        bars: list[Bar] = []
        # Deterministic zig-zag around mild upward drift
        drift = 0.0012
        price = target_spot / math.exp(drift * (n - 1))
        for i in range(n):
            wave = daily_vol * (1.0 if i % 2 == 0 else -1.0)
            close = target_spot if i == n - 1 else price * math.exp(drift + wave)
            d = self.current_date - timedelta(days=int((n - 1 - i) * 1.4))
            ts_ms = int(time.mktime(d.timetuple()) * 1000)
            bars.append(
                Bar(
                    date=d.isoformat(),
                    time_key=ts_ms,
                    open=round(price, 2),
                    high=round(max(price, close) * 1.003, 2),
                    low=round(min(price, close) * 0.997, 2),
                    close=round(close, 2),
                    volume=50_000_000,
                )
            )
            price = close
        return bars

    def _init_default_market(self) -> None:
        specs = [
            ("US.SPY", 590.0, 18.0, 5.0),
            ("US.QQQ", 510.0, 22.0, 5.0),
            ("US.IWM", 225.0, 23.0, 5.0),
        ]
        for sym, spot, iv_pct, step in specs:
            bars = self._build_uptrend_bars(spot)
            self._underlyings[sym] = _MockUnderlying(
                symbol=sym,
                spot=spot,
                base_iv_pct=iv_pct,
                bars=bars,
                strike_step=step,
            )
            self._rebuild_chain_for(sym)

    def _rebuild_chain_for(self, underlying: str) -> None:
        u = self._underlyings[underlying]
        spot = u.spot
        step = u.strike_step
        center = round(spot / step) * step
        strikes = [center + k * step for k in range(-14, 15) if center + k * step > 10.0]

        for dte in self._expirations_dte:
            exp_date = (self.current_date + timedelta(days=dte)).isoformat()
            for opt_type in (OptionType.PUT, OptionType.CALL):
                for strike in strikes:
                    code = format_occ_symbol(underlying, exp_date, opt_type, strike)
                    dist_pct = abs(strike - spot) / spot
                    oi = int(max(400, 12000 - dist_pct * 80000))
                    self._options[code] = _MockOptionDef(
                        code=code,
                        underlying=underlying,
                        option_type=opt_type,
                        strike=float(strike),
                        expiry_date=exp_date,
                        dte=dte,
                        open_interest=oi,
                        spread_pct=self.spread_pct_override
                        if self.spread_pct_override is not None
                        else 0.03,
                    )

    def inject_timeout_once(self, symbol: str, create_order_on_server: bool = True) -> None:
        """Simulate a network timeout during POST /orders (testing Q4 reconciliation)."""
        self._timeout_once_on_symbol = normalize_us_symbol(symbol)
        self._timeout_order_created = "yes" if create_order_on_server else "no"

    def set_spot_and_bars(self, underlying: str, new_spot: float, flat_mode: bool = False) -> None:
        norm = normalize_us_symbol(underlying)
        u = self._underlyings[norm]
        u.spot = round(new_spot, 2)
        if flat_mode:
            bars = []
            for i in range(65):
                wave = 0.004 * (1.0 if i % 2 == 0 else -1.0)
                c = round(new_spot * (1.0 + wave if i < 64 else 1.0), 2)
                d = self.current_date - timedelta(days=int((64 - i) * 1.4))
                bars.append(
                    Bar(
                        date=d.isoformat(),
                        time_key=i,
                        open=c,
                        high=c * 1.002,
                        low=c * 0.998,
                        close=c,
                        volume=40_000_000,
                    )
                )
            u.bars = bars
        else:
            u.bars = self._build_uptrend_bars(new_spot)

    def set_iv_pct(self, underlying: str, iv_pct: float) -> None:
        self._underlyings[normalize_us_symbol(underlying)].base_iv_pct = max(5.0, iv_pct)

    def advance_market(
        self,
        days: int = 0,
        spot_change_pct: float = 0.0,
        iv_shift_pts: float = 0.0,
    ) -> None:
        """Move simulated time forward, adjust underlying spot & IV, and reprice positions."""
        self.current_date += timedelta(days=days)
        for u in self._underlyings.values():
            if spot_change_pct != 0.0:
                u.spot = round(u.spot * (1.0 + spot_change_pct), 2)
            if iv_shift_pts != 0.0:
                u.base_iv_pct = max(5.0, u.base_iv_pct + iv_shift_pts)
            d_str = self.current_date.isoformat()
            ts_ms = int(time.mktime(self.current_date.timetuple()) * 1000)
            u.bars.append(
                Bar(
                    date=d_str,
                    time_key=ts_ms,
                    open=u.spot,
                    high=round(u.spot * 1.003, 2),
                    low=round(u.spot * 0.997, 2),
                    close=u.spot,
                    volume=50_000_000,
                )
            )
        for opt in self._options.values():
            opt.dte = max(0, (date.fromisoformat(opt.expiry_date) - self.current_date).days)
        self._reprice_positions()

    def _option_iv_pct(self, opt: _MockOptionDef) -> float:
        u = self._underlyings[opt.underlying]
        # Realistic equity/ETF downside put skew
        otm_put = max(0.0, (u.spot - opt.strike) / u.spot)
        return max(5.0, u.base_iv_pct + 55.0 * otm_put)

    def _price_option_snapshot(self, opt: _MockOptionDef) -> QuoteSnapshot:
        u = self._underlyings[opt.underlying]
        iv_pct = self._option_iv_pct(opt)
        t_years = max(0.0, opt.dte / 365.0)
        greeks = bs_price_and_greeks(
            spot=u.spot,
            strike=opt.strike,
            t_years=t_years,
            rate=self.rate,
            sigma=iv_pct / 100.0,
            option_type=opt.option_type,
        )
        mid = max(0.01, round(greeks.price, 2))
        spread_pct = (
            self.spread_pct_override if self.spread_pct_override is not None else opt.spread_pct
        )
        half = max(0.01, round((mid * spread_pct) / 2.0, 2))
        bid = max(0.01, round(mid - half, 2))
        ask = max(bid + 0.01, round(mid + half, 2))
        return QuoteSnapshot(
            code=opt.code,
            last_price=mid,
            bid_price=bid,
            ask_price=ask,
            bid_vol=120,
            ask_vol=120,
            volume=max(100, opt.open_interest // 5),
            option_valid=True,
            option_type=opt.option_type,
            strike_price=opt.strike,
            expiry_date=opt.expiry_date,
            dte=opt.dte,
            iv_pct=round(iv_pct, 2),
            delta=round(greeks.delta, 4),
            gamma=round(greeks.gamma, 5),
            theta=round(greeks.theta_daily, 4),
            vega=round(greeks.vega_pct, 4),
            rho=round(greeks.rho_pct, 4),
            open_interest=opt.open_interest,
            contract_multiplier=100,
        )

    def _reprice_positions(self) -> None:
        for sym, pos in list(self._positions.items()):
            if sym in self._options:
                cur = self._price_option_snapshot(self._options[sym]).mid_price
                mult = 100.0
            elif sym in self._underlyings:
                cur = self._underlyings[sym].spot
                mult = 1.0
            else:
                continue
            pos.current_price = cur
            pos.market_value = round(pos.qty * cur * mult, 2)
            pos.unrealized_pnl = round((cur - pos.cost_price) * pos.qty * mult, 2)

    def _apply_fill(self, order: BrokerOrder, fill_price: float) -> None:
        order.filled_qty = order.qty
        order.avg_fill_price = round(fill_price, 2)
        order.status = OrderStatus.FILLED
        order.update_time_us = int(time.time() * 1_000_000)

        mult = 100.0 if order.symbol in self._options else 1.0
        signed_qty = order.qty if order.side == OrderSide.BUY else -order.qty
        # BUY reduces cash; SELL increases cash
        self._cash -= signed_qty * fill_price * mult

        existing = self._positions.get(order.symbol)
        if existing is None:
            self._positions[order.symbol] = Position(
                symbol=order.symbol,
                qty=signed_qty,
                available_qty=signed_qty,
                cost_price=round(fill_price, 2),
                current_price=round(fill_price, 2),
                market_value=round(signed_qty * fill_price * mult, 2),
                unrealized_pnl=0.0,
            )
        else:
            old_qty = existing.qty
            new_qty = old_qty + signed_qty
            if (old_qty > 0 and signed_qty < 0) or (old_qty < 0 and signed_qty > 0):
                closed = min(abs(old_qty), abs(signed_qty))
                direction = 1.0 if old_qty > 0 else -1.0
                self._realized_pnl += direction * (fill_price - existing.cost_price) * closed * mult
            if new_qty == 0:
                del self._positions[order.symbol]
            else:
                if (old_qty > 0 and new_qty > 0 and signed_qty > 0) or (
                    old_qty < 0 and new_qty < 0 and signed_qty < 0
                ):
                    total_cost = existing.cost_price * abs(old_qty) + fill_price * abs(signed_qty)
                    existing.cost_price = round(total_cost / abs(new_qty), 2)
                elif (old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0):
                    existing.cost_price = round(fill_price, 2)
                existing.qty = new_qty
                existing.available_qty = new_qty
        self._reprice_positions()

    def check_health(self) -> dict:
        return {
            "status": "ok",
            "broker": "mock_black_scholes",
            "sim_account_id": "MOCK-US-100",
            "current_date": self.current_date.isoformat(),
        }

    def get_trading_days(self, start_date: str, end_date: str) -> list[str]:
        cur = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        days: list[str] = []
        while cur <= end:
            if cur.weekday() < 5:
                days.append(cur.isoformat())
            cur += timedelta(days=1)
        return days

    def get_snapshots(self, symbols: Sequence[str]) -> dict[str, QuoteSnapshot]:
        out: dict[str, QuoteSnapshot] = {}
        for raw in symbols:
            sym = normalize_us_symbol(raw)
            if sym in self._underlyings:
                u = self._underlyings[sym]
                out[sym] = QuoteSnapshot(
                    code=sym,
                    last_price=u.spot,
                    bid_price=round(u.spot - 0.01, 2),
                    ask_price=round(u.spot + 0.01, 2),
                    bid_vol=1000,
                    ask_vol=1000,
                    volume=50_000_000,
                    option_valid=False,
                    contract_multiplier=1,
                )
            elif sym in self._options:
                out[sym] = self._price_option_snapshot(self._options[sym])
        return out

    def get_daily_bars(
        self, symbol: str, count: int = 80, end_date: str | None = None
    ) -> list[Bar]:
        u = self._underlyings.get(normalize_us_symbol(symbol))
        if u is None:
            return []
        bars = [b for b in u.bars if b.date <= end_date] if end_date else u.bars
        return list(bars[-count:])

    def get_option_expirations(self, underlying: str) -> list[tuple[str, int, str]]:
        norm = normalize_us_symbol(underlying)
        exps: dict[str, int] = {}
        for opt in self._options.values():
            if opt.underlying == norm:
                exps[opt.expiry_date] = opt.dte
        return [(d, dte, "MONTH") for d, dte in sorted(exps.items())]

    def get_option_chain(
        self,
        underlying: str,
        start_expiry: str,
        end_expiry: str,
    ) -> list[OptionContractMeta]:
        norm = normalize_us_symbol(underlying)
        out = [
            OptionContractMeta(
                code=opt.code,
                underlying=opt.underlying,
                option_type=opt.option_type,
                strike_price=opt.strike,
                expiry_date=opt.expiry_date,
                lot_size=100,
                expiration_cycle="MONTH",
            )
            for opt in self._options.values()
            if opt.underlying == norm and start_expiry <= opt.expiry_date <= end_expiry
        ]
        return sorted(out, key=lambda c: (c.expiry_date, c.option_type.value, c.strike_price))

    def get_option_iv_hv_summary(self, option_symbol: str) -> dict:
        norm = normalize_us_symbol(option_symbol)
        opt = self._options.get(norm)
        if opt is None:
            return {}
        iv = self._option_iv_pct(opt)
        closes = [b.close for b in self._underlyings[opt.underlying].bars]
        hv = compute_realized_hv(closes, window=20)
        return {
            "average_impvol": round(iv, 2),
            "item_list": [
                {
                    "timestamp": int(time.time() * 1000),
                    "implied_volatility": round(iv, 2),
                    "history_volatility": round(hv, 2),
                    "volatility_premium": round(iv - hv, 2),
                }
            ],
        }

    def get_account_cash(self) -> AccountCash:
        self._reprice_positions()
        mv = sum(p.market_value for p in self._positions.values())
        unreal = sum(p.unrealized_pnl for p in self._positions.values())
        net_asset = self._cash + mv
        return AccountCash(
            account_id="MOCK-US-100",
            net_asset=round(net_asset, 2),
            cash=round(self._cash, 2),
            buying_power=round(max(0.0, self._cash), 2),
            market_value=round(mv, 2),
            unrealized_pnl=round(unreal, 2),
            realized_pnl=round(self._realized_pnl, 2),
        )

    def get_positions(self) -> list[Position]:
        self._reprice_positions()
        return [p.model_copy() for p in self._positions.values()]

    def get_today_orders(self) -> list[BrokerOrder]:
        return [o.model_copy() for o in self._orders.values()]

    def place_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        qty: int,
        limit_price: float,
    ) -> str:
        norm = normalize_us_symbol(symbol)
        self._place_count += 1
        self._order_seq += 1
        oid = f"{self.order_id_prefix}-{self._order_seq}"
        now_us = int(time.time() * 1_000_000)

        order = BrokerOrder(
            order_id=oid,
            symbol=norm,
            side=side,
            order_type="LIMIT",
            qty=int(qty),
            filled_qty=0,
            price=round(limit_price, 2),
            avg_fill_price=0.0,
            status=OrderStatus.SUBMITTED,
            create_time_us=now_us,
            update_time_us=now_us,
        )

        # Optional timeout injection for Q4 safety test
        if self._timeout_once_on_symbol == norm:
            should_create = self._timeout_order_created == "yes"
            self._timeout_once_on_symbol = None
            self._timeout_order_created = None
            if should_create:
                self._orders[oid] = order
                self._apply_fill(order, round(limit_price, 2))
            raise OrderSubmissionUncertainError("Simulated network timeout on POST /orders")

        if (
            self.fill_mode == "reject_second_leg"
            and side == OrderSide.SELL
            and self._place_count == 2
        ):
            order.status = OrderStatus.REJECTED
            self._orders[oid] = order
            raise BrokerError(f"Simulated rejection on short leg {norm}")

        self._orders[oid] = order
        self._order_reprice_counts[oid] = 0

        if self.fill_mode == "instant_at_mid" or self.fill_mode == "reject_second_leg":
            self._apply_fill(order, round(limit_price, 2))
        # In require_reprice_steps mode, order stays SUBMITTED until modified enough times.
        return oid

    def modify_order(
        self,
        order_id: str,
        new_qty: int,
        new_price: float,
    ) -> str:
        order = self._orders.get(order_id)
        if order is None:
            raise BrokerError(f"Order {order_id} not found")
        if order.status.is_terminal:
            raise BrokerError(f"Order {order_id} is already terminal ({order.status})")
        order.qty = int(new_qty)
        order.price = round(new_price, 2)
        order.update_time_us = int(time.time() * 1_000_000)

        steps = self._order_reprice_counts.get(order_id, 0) + 1
        self._order_reprice_counts[order_id] = steps
        if self.fill_mode == "require_reprice_steps" and steps >= self.required_reprice_steps:
            self._apply_fill(order, order.price)
        return order_id

    def cancel_order(self, order_id: str) -> str:
        order = self._orders.get(order_id)
        if order is None:
            raise BrokerError(f"Order {order_id} not found")
        if order.status == OrderStatus.CANCELLED:
            return order_id  # Idempotent per Futu spec
        if order.status.is_terminal:
            raise BrokerError(f"Order {order_id} cannot be cancelled (status={order.status})")
        order.status = OrderStatus.CANCELLED
        order.update_time_us = int(time.time() * 1_000_000)
        return order_id
