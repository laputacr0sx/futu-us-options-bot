"""Systematic Bull Put Credit Spread strategy for liquid US ETFs."""

from __future__ import annotations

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
from futu_bot.pricing.black_scholes import compute_sma
from futu_bot.strategy.base import OptionStrategy, build_credit_exit_intent


class BullPutCreditSpreadStrategy(OptionStrategy):
    """Defined-risk Bull Put Credit Spread:
    - Entry: spot > SMA(50), IV/HV >= min_iv_hv_ratio, 30-45 DTE,
             short put ~ -0.22 Delta, long put wing_width lower,
             credit/width >= min_credit_width_ratio.
    - Exit: 50% max profit TP, 2x credit SL, or <= 7 DTE time exit.
    """

    name = "bull_put_credit_spread"

    def __init__(self, config: StrategyConfig) -> None:
        self.cfg = config

    def _pick_expiry(self, expirations: Sequence[tuple[str, int, str]]) -> tuple[str, int] | None:
        eligible = [
            (exp_date, dte)
            for exp_date, dte, _cycle in expirations
            if self.cfg.min_dte <= dte <= self.cfg.max_dte
        ]
        if not eligible:
            return None
        # Prefer expiry closest to midpoint of [min_dte, max_dte]
        target = (self.cfg.min_dte + self.cfg.max_dte) / 2.0
        return min(eligible, key=lambda item: abs(item[1] - target))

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
        if len(daily_bars) < self.cfg.sma_period:
            return []

        closes = [b.close for b in daily_bars]
        sma = compute_sma(closes, period=self.cfg.sma_period)
        spot = underlying_snapshot.last_price
        if spot <= sma:
            return []

        chosen = self._pick_expiry(expirations)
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

        # Pick short put closest to target delta within allowed delta band
        candidates = [
            (c, option_snapshots[c.code])
            for c in puts
            if self.cfg.short_put_delta_min
            <= option_snapshots[c.code].delta
            <= self.cfg.short_put_delta_max
        ]
        if not candidates:
            return []

        short_meta, short_snap = min(
            candidates, key=lambda pair: abs(pair[1].delta - self.cfg.short_put_delta)
        )

        # Volatility regime gate: IV must exceed realized HV by configured ratio
        if hv_20_pct > 0 and (short_snap.iv_pct / hv_20_pct) < self.cfg.min_iv_hv_ratio:
            return []

        # Find protective long put `wing_width` below short strike
        target_long_strike = short_meta.strike_price - self.cfg.wing_width
        long_candidates = [c for c in puts if c.strike_price < short_meta.strike_price]
        if not long_candidates:
            return []

        long_meta = min(
            long_candidates,
            key=lambda c: abs(c.strike_price - target_long_strike),
        )
        width = short_meta.strike_price - long_meta.strike_price
        if width <= 0 or abs(width - self.cfg.wing_width) > max(1.0, self.cfg.wing_width * 0.25):
            return []

        long_snap = option_snapshots[long_meta.code]
        net_credit_per_share = short_snap.mid_price - long_snap.mid_price
        if net_credit_per_share <= 0:
            return []
        if (net_credit_per_share / width) < self.cfg.min_credit_width_ratio:
            return []

        max_loss_per_spread = (width - net_credit_per_share) * 100.0
        contracts = self.cfg.default_contracts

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
                intent_id=f"open-bp-{uuid.uuid4().hex[:10]}",
                action="OPEN_SPREAD",
                strategy_name=self.name,
                underlying=underlying,
                expiry_date=expiry_date,
                legs=legs,
                contracts=contracts,
                expected_net_credit=round(net_credit_per_share, 4),
                max_loss_per_spread=round(max_loss_per_spread, 2),
                total_max_loss=round(max_loss_per_spread * contracts, 2),
                dte=dte,
                reason=(
                    f"Bull Put entry: {underlying} ${spot:.2f} > "
                    f"SMA{self.cfg.sma_period} ${sma:.2f}, "
                    f"IV {short_snap.iv_pct:.1f}% / HV {hv_20_pct:.1f}%, "
                    f"credit ${net_credit_per_share:.2f} on ${width:.0f} width"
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
            intent = build_credit_exit_intent(spread, option_snapshots, self.cfg)
            if intent is not None:
                intents.append(intent)
        return intents


class BearCallCreditSpreadStrategy(OptionStrategy):
    """Defined-risk Bear Call Credit Spread:
    - Entry: spot < SMA(50), IV/HV >= min_iv_hv_ratio, 30-45 DTE,
             short call ~ +0.22 Delta, long call wing_width higher,
             credit/width >= min_credit_width_ratio.
    - Exit: 50% max profit TP, 2x credit SL, or <= 7 DTE time exit.
    """

    name = "bear_call_credit_spread"

    def __init__(self, config: StrategyConfig) -> None:
        self.cfg = config

    def _pick_expiry(self, expirations: Sequence[tuple[str, int, str]]) -> tuple[str, int] | None:
        eligible = [
            (exp_date, dte)
            for exp_date, dte, _cycle in expirations
            if self.cfg.min_dte <= dte <= self.cfg.max_dte
        ]
        if not eligible:
            return None
        target = (self.cfg.min_dte + self.cfg.max_dte) / 2.0
        return min(eligible, key=lambda item: abs(item[1] - target))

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
        if len(daily_bars) < self.cfg.sma_period:
            return []

        closes = [b.close for b in daily_bars]
        sma = compute_sma(closes, period=self.cfg.sma_period)
        spot = underlying_snapshot.last_price
        if spot >= sma:
            return []

        chosen = self._pick_expiry(expirations)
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

        target_delta = abs(self.cfg.short_put_delta)
        delta_min = abs(self.cfg.short_put_delta_max)
        delta_max = abs(self.cfg.short_put_delta_min)

        candidates = [
            (c, option_snapshots[c.code])
            for c in calls
            if delta_min <= option_snapshots[c.code].delta <= delta_max
        ]
        if not candidates:
            return []

        short_meta, short_snap = min(candidates, key=lambda pair: abs(pair[1].delta - target_delta))

        if hv_20_pct > 0 and (short_snap.iv_pct / hv_20_pct) < self.cfg.min_iv_hv_ratio:
            return []

        target_long_strike = short_meta.strike_price + self.cfg.wing_width
        long_candidates = [c for c in calls if c.strike_price > short_meta.strike_price]
        if not long_candidates:
            return []

        long_meta = min(
            long_candidates,
            key=lambda c: abs(c.strike_price - target_long_strike),
        )
        width = long_meta.strike_price - short_meta.strike_price
        if width <= 0 or abs(width - self.cfg.wing_width) > max(1.0, self.cfg.wing_width * 0.25):
            return []

        long_snap = option_snapshots[long_meta.code]
        net_credit_per_share = short_snap.mid_price - long_snap.mid_price
        if net_credit_per_share <= 0:
            return []
        if (net_credit_per_share / width) < self.cfg.min_credit_width_ratio:
            return []

        max_loss_per_spread = (width - net_credit_per_share) * 100.0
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
                intent_id=f"open-bc-{uuid.uuid4().hex[:10]}",
                action="OPEN_SPREAD",
                strategy_name=self.name,
                underlying=underlying,
                expiry_date=expiry_date,
                legs=legs,
                contracts=contracts,
                expected_net_credit=round(net_credit_per_share, 4),
                max_loss_per_spread=round(max_loss_per_spread, 2),
                total_max_loss=round(max_loss_per_spread * contracts, 2),
                dte=dte,
                reason=(
                    f"Bear Call entry: {underlying} ${spot:.2f} < "
                    f"SMA{self.cfg.sma_period} ${sma:.2f}, "
                    f"IV {short_snap.iv_pct:.1f}% / HV {hv_20_pct:.1f}%, "
                    f"credit ${net_credit_per_share:.2f} on ${width:.0f} width"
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
            intent = build_credit_exit_intent(spread, option_snapshots, self.cfg)
            if intent is not None:
                intents.append(intent)
        return intents
