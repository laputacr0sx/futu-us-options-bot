"""Defined-risk vertical debit spreads (Bull Call & Bear Put) for low/normal IV regimes."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence

from futu_bot.config import StrategyConfig
from futu_bot.models import (
    Bar,
    OptionContractMeta,
    OptionType,
    OrderLeg,
    OrderSide,
    QuoteSnapshot,
    TrackedSpread,
    TradeIntent,
)
from futu_bot.pricing.black_scholes import compute_rsi, compute_sma
from futu_bot.strategy.base import OptionStrategy


def compute_debit_spread_value_per_spread(
    spread: TrackedSpread,
    snapshots: dict[str, QuoteSnapshot],
) -> tuple[float, int, bool]:
    """Return (liquidation_value_per_spread_dollars, min_dte, all_quotes_present)."""
    raw_legs = json.loads(spread.legs_json)
    value_per_share = 0.0
    min_dte = 999
    for leg in raw_legs:
        sym = leg["symbol"]
        snap = snapshots.get(sym)
        if snap is None:
            return 0.0, 0, False
        min_dte = min(min_dte, snap.dte)
        # Original BUY leg is sold to close (+); original SELL leg is bought back (-).
        if leg["side"] == OrderSide.BUY.value:
            value_per_share += snap.mid_price
        else:
            value_per_share -= snap.mid_price
    return max(0.0, value_per_share) * 100.0, (0 if min_dte == 999 else min_dte), True


def build_debit_exit_intent(
    spread: TrackedSpread,
    snapshots: dict[str, QuoteSnapshot],
    cfg: StrategyConfig,
) -> TradeIntent | None:
    """Exit rulebook for vertical debit spreads: TP %, SL %, or <= exit_dte time exit."""
    value_dollars, min_dte, ok = compute_debit_spread_value_per_spread(spread, snapshots)
    if not ok:
        return None

    entry_debit = abs(spread.entry_credit_per_spread)
    if entry_debit <= 0.0:
        return None

    raw_legs = json.loads(spread.legs_json)
    strikes = [float(leg["strike"]) for leg in raw_legs]
    width_dollars = (
        (max(strikes) - min(strikes)) * 100.0 if len(strikes) >= 2 else entry_debit * 2.0
    )

    tp_target = min(entry_debit * (1.0 + cfg.debit_take_profit_pct), width_dollars * 0.85)
    sl_target = entry_debit * (1.0 - cfg.debit_stop_loss_pct)

    reason = ""
    if value_dollars >= tp_target:
        reason = (
            f"Debit take-profit hit: value ${value_dollars:.2f} >= "
            f"${tp_target:.2f} (entry debit ${entry_debit:.2f})"
        )
    elif value_dollars <= sl_target:
        reason = (
            f"Debit stop-loss hit: value ${value_dollars:.2f} <= "
            f"${sl_target:.2f} (-{int(cfg.debit_stop_loss_pct * 100)}% of debit)"
        )
    elif min_dte <= cfg.exit_dte:
        reason = f"Time exit hit: {min_dte} DTE <= exit threshold {cfg.exit_dte} DTE"
    else:
        return None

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
        expected_net_credit=round(value_dollars / 100.0, 4),
        max_loss_per_spread=spread.max_loss_per_spread,
        total_max_loss=spread.max_loss_per_spread * spread.contracts,
        dte=min_dte,
        reason=reason,
        spread_id=spread.spread_id,
    )


def _pick_expiry(
    expirations: Sequence[tuple[str, int, str]], cfg: StrategyConfig
) -> tuple[str, int] | None:
    eligible = [
        (exp_date, dte)
        for exp_date, dte, _cycle in expirations
        if cfg.min_dte <= dte <= cfg.max_dte
    ]
    if not eligible:
        return None
    target = (cfg.min_dte + cfg.max_dte) / 2.0
    return min(eligible, key=lambda item: abs(item[1] - target))


class BullCallDebitSpreadStrategy(OptionStrategy):
    """Defined-risk Bull Call Debit Spread for low/normal IV uptrends:
    - Entry: spot > SMA(50) (or SMA(20) if fewer bars), IV/HV <= max_debit_iv_hv_ratio,
             30-45 DTE, long call ~ +0.55 Delta in [0.45, 0.65],
             short call debit_wing_width higher (fallback >= $5),
             0 < debit/width <= max_debit_width_ratio.
    - Exit: debit TP %, debit SL %, or <= exit_dte time exit.
    """

    name = "bull_call_debit_spread"

    def __init__(self, config: StrategyConfig) -> None:
        self.cfg = config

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
        if len(daily_bars) < self.cfg.sma_short_period:
            return []

        closes = [b.close for b in daily_bars]
        period = (
            self.cfg.sma_period if len(closes) >= self.cfg.sma_period else self.cfg.sma_short_period
        )
        sma = compute_sma(closes, period=period)
        spot = underlying_snapshot.last_price
        if spot <= sma:
            return []

        chosen = _pick_expiry(expirations, self.cfg)
        if chosen is None:
            return []
        expiry_date, dte = chosen

        calls = [
            c
            for c in option_chain
            if c.expiry_date == expiry_date
            and c.option_type == OptionType.CALL
            and c.code in option_snapshots
        ]
        if not calls:
            return []

        candidates = [
            (c, option_snapshots[c.code])
            for c in calls
            if 0.45 <= option_snapshots[c.code].delta <= 0.65
        ]
        if not candidates:
            return []

        long_meta, long_snap = min(candidates, key=lambda pair: abs(pair[1].delta - 0.55))

        if hv_20_pct > 0 and (long_snap.iv_pct / hv_20_pct) > self.cfg.max_debit_iv_hv_ratio:
            return []

        target_short_strike = long_meta.strike_price + self.cfg.debit_wing_width
        higher_calls = [c for c in calls if c.strike_price >= long_meta.strike_price + 5.0]
        if not higher_calls:
            return []

        short_meta = min(higher_calls, key=lambda c: abs(c.strike_price - target_short_strike))
        width = short_meta.strike_price - long_meta.strike_price
        if width < 5.0:
            return []

        short_snap = option_snapshots[short_meta.code]
        net_debit = long_snap.mid_price - short_snap.mid_price
        if net_debit <= 0.0:
            return []
        if (net_debit / width) > self.cfg.max_debit_width_ratio:
            return []

        max_loss_per_spread = net_debit * 100.0
        contracts = self.cfg.default_contracts

        legs = [
            OrderLeg(
                symbol=long_meta.code,
                option_type=OptionType.CALL,
                strike=long_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.BUY,
                qty=contracts,
                expected_mid=round(long_snap.mid_price, 2),
                bid=long_snap.bid_price,
                ask=long_snap.ask_price,
                delta=long_snap.delta,
                open_interest=long_snap.open_interest,
                is_protective=True,
            ),
            OrderLeg(
                symbol=short_meta.code,
                option_type=OptionType.CALL,
                strike=short_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.SELL,
                qty=contracts,
                expected_mid=round(short_snap.mid_price, 2),
                bid=short_snap.bid_price,
                ask=short_snap.ask_price,
                delta=short_snap.delta,
                open_interest=short_snap.open_interest,
                is_protective=False,
            ),
        ]

        return [
            TradeIntent(
                intent_id=f"open-bcd-{uuid.uuid4().hex[:10]}",
                action="OPEN_SPREAD",
                strategy_name=self.name,
                underlying=underlying,
                expiry_date=expiry_date,
                legs=legs,
                contracts=contracts,
                expected_net_credit=-round(net_debit, 4),
                max_loss_per_spread=round(max_loss_per_spread, 2),
                total_max_loss=round(max_loss_per_spread * contracts, 2),
                dte=dte,
                reason=(
                    f"Bull Call Debit entry: {underlying} ${spot:.2f} > SMA{period} ${sma:.2f}, "
                    f"IV {long_snap.iv_pct:.1f}% / HV {hv_20_pct:.1f}%, "
                    f"debit ${net_debit:.2f} on ${width:.0f} width"
                ),
            )
        ]

    def generate_exit_intents(
        self,
        open_spreads: Sequence[TrackedSpread],
        option_snapshots: dict[str, QuoteSnapshot],
    ) -> list[TradeIntent]:
        intents: list[TradeIntent] = []
        for spread in open_spreads:
            if spread.strategy_name != self.name:
                continue
            intent = build_debit_exit_intent(spread, option_snapshots, self.cfg)
            if intent is not None:
                intents.append(intent)
        return intents


class BearPutDebitSpreadStrategy(OptionStrategy):
    """Defined-risk Bear Put Debit Spread for low/normal IV downtrends or overbought hedges:
    - Entry: (spot < SMA(50) or RSI(14) >= overbought_rsi),
             IV/HV <= max_debit_iv_hv_ratio, 30-45 DTE,
             long put ~ -0.55 Delta in [-0.65, -0.45],
             short put debit_wing_width lower (fallback >= $5),
             0 < debit/width <= max_debit_width_ratio.
    - Exit: debit TP %, debit SL %, or <= exit_dte time exit.
    """

    name = "bear_put_debit_spread"

    def __init__(self, config: StrategyConfig) -> None:
        self.cfg = config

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
        if len(daily_bars) < self.cfg.sma_short_period:
            return []

        closes = [b.close for b in daily_bars]
        period = (
            self.cfg.sma_period if len(closes) >= self.cfg.sma_period else self.cfg.sma_short_period
        )
        sma = compute_sma(closes, period=period)
        rsi_14 = compute_rsi(closes, period=14) if len(closes) >= 15 else None
        spot = underlying_snapshot.last_price

        is_bearish = spot < sma
        is_overbought = rsi_14 is not None and rsi_14 >= self.cfg.overbought_rsi
        if not (is_bearish or is_overbought):
            return []

        chosen = _pick_expiry(expirations, self.cfg)
        if chosen is None:
            return []
        expiry_date, dte = chosen

        puts = [
            c
            for c in option_chain
            if c.expiry_date == expiry_date
            and c.option_type == OptionType.PUT
            and c.code in option_snapshots
        ]
        if not puts:
            return []

        candidates = [
            (c, option_snapshots[c.code])
            for c in puts
            if -0.65 <= option_snapshots[c.code].delta <= -0.45
        ]
        if not candidates:
            return []

        long_meta, long_snap = min(candidates, key=lambda pair: abs(pair[1].delta - (-0.55)))

        if hv_20_pct > 0 and (long_snap.iv_pct / hv_20_pct) > self.cfg.max_debit_iv_hv_ratio:
            return []

        target_short_strike = long_meta.strike_price - self.cfg.debit_wing_width
        lower_puts = [c for c in puts if c.strike_price <= long_meta.strike_price - 5.0]
        if not lower_puts:
            return []

        short_meta = min(lower_puts, key=lambda c: abs(c.strike_price - target_short_strike))
        width = long_meta.strike_price - short_meta.strike_price
        if width < 5.0:
            return []

        short_snap = option_snapshots[short_meta.code]
        net_debit = long_snap.mid_price - short_snap.mid_price
        if net_debit <= 0.0:
            return []
        if (net_debit / width) > self.cfg.max_debit_width_ratio:
            return []

        max_loss_per_spread = net_debit * 100.0
        contracts = self.cfg.default_contracts
        rsi_note = f", RSI14 {rsi_14:.1f}" if rsi_14 is not None else ""

        legs = [
            OrderLeg(
                symbol=long_meta.code,
                option_type=OptionType.PUT,
                strike=long_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.BUY,
                qty=contracts,
                expected_mid=round(long_snap.mid_price, 2),
                bid=long_snap.bid_price,
                ask=long_snap.ask_price,
                delta=long_snap.delta,
                open_interest=long_snap.open_interest,
                is_protective=True,
            ),
            OrderLeg(
                symbol=short_meta.code,
                option_type=OptionType.PUT,
                strike=short_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.SELL,
                qty=contracts,
                expected_mid=round(short_snap.mid_price, 2),
                bid=short_snap.bid_price,
                ask=short_snap.ask_price,
                delta=short_snap.delta,
                open_interest=short_snap.open_interest,
                is_protective=False,
            ),
        ]

        return [
            TradeIntent(
                intent_id=f"open-bpd-{uuid.uuid4().hex[:10]}",
                action="OPEN_SPREAD",
                strategy_name=self.name,
                underlying=underlying,
                expiry_date=expiry_date,
                legs=legs,
                contracts=contracts,
                expected_net_credit=-round(net_debit, 4),
                max_loss_per_spread=round(max_loss_per_spread, 2),
                total_max_loss=round(max_loss_per_spread * contracts, 2),
                dte=dte,
                reason=(
                    f"Bear Put Debit entry: {underlying} ${spot:.2f} vs "
                    f"SMA{period} ${sma:.2f}{rsi_note}, "
                    f"IV {long_snap.iv_pct:.1f}% / HV {hv_20_pct:.1f}%, "
                    f"debit ${net_debit:.2f} on ${width:.0f} width"
                ),
            )
        ]

    def generate_exit_intents(
        self,
        open_spreads: Sequence[TrackedSpread],
        option_snapshots: dict[str, QuoteSnapshot],
    ) -> list[TradeIntent]:
        intents: list[TradeIntent] = []
        for spread in open_spreads:
            if spread.strategy_name != self.name:
                continue
            intent = build_debit_exit_intent(spread, option_snapshots, self.cfg)
            if intent is not None:
                intents.append(intent)
        return intents
