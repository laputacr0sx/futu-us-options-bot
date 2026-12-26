"""Systematic 4-leg Iron Condor strategy for range-bound, high-IV US ETFs."""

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


class IronCondorStrategy(OptionStrategy):
    """Defined-risk Iron Condor:
    - Entry: |spot - SMA(20)| / SMA(20) <= 3%, IV/HV >= min_iv_hv_ratio,
             30-45 DTE, short ~-0.18Δ put + wing and short ~+0.18Δ call + wing,
             combined credit >= 20% of single-wing width.
    - Exit: 50% max profit TP, 2x credit SL, or <= 7 DTE.
    """

    name = "iron_condor"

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
        if len(daily_bars) < self.cfg.sma_short_period:
            return []

        closes = [b.close for b in daily_bars]
        sma20 = compute_sma(closes, period=self.cfg.sma_short_period)
        spot = underlying_snapshot.last_price
        if sma20 <= 0 or abs(spot - sma20) / sma20 > self.cfg.iron_condor_max_sma_dev_pct:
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
        calls = [
            c
            for c in option_chain
            if c.expiry_date == expiry_date
            and c.option_type == OptionType.CALL
            and c.code in option_snapshots
        ]
        if not puts or not calls:
            return []

        target_d = abs(self.cfg.iron_condor_short_delta)
        put_cands = [
            (c, option_snapshots[c.code])
            for c in puts
            if -0.28 <= option_snapshots[c.code].delta <= -0.10
        ]
        call_cands = [
            (c, option_snapshots[c.code])
            for c in calls
            if 0.10 <= option_snapshots[c.code].delta <= 0.28
        ]
        if not put_cands or not call_cands:
            return []

        sp_meta, sp_snap = min(put_cands, key=lambda pair: abs(pair[1].delta + target_d))
        sc_meta, sc_snap = min(call_cands, key=lambda pair: abs(pair[1].delta - target_d))

        avg_iv = (sp_snap.iv_pct + sc_snap.iv_pct) / 2.0
        if hv_20_pct > 0 and (avg_iv / hv_20_pct) < self.cfg.min_iv_hv_ratio:
            return []

        lp_pool = [c for c in puts if c.strike_price < sp_meta.strike_price]
        lc_pool = [c for c in calls if c.strike_price > sc_meta.strike_price]
        if not lp_pool or not lc_pool:
            return []

        lp_meta = min(
            lp_pool,
            key=lambda c: abs(c.strike_price - (sp_meta.strike_price - self.cfg.wing_width)),
        )
        lc_meta = min(
            lc_pool,
            key=lambda c: abs(c.strike_price - (sc_meta.strike_price + self.cfg.wing_width)),
        )
        lp_snap = option_snapshots[lp_meta.code]
        lc_snap = option_snapshots[lc_meta.code]

        put_width = sp_meta.strike_price - lp_meta.strike_price
        call_width = lc_meta.strike_price - sc_meta.strike_price
        max_width = max(put_width, call_width)
        if put_width <= 0 or call_width <= 0:
            return []

        net_credit = (sp_snap.mid_price - lp_snap.mid_price) + (
            sc_snap.mid_price - lc_snap.mid_price
        )
        if (
            net_credit <= 0
            or (net_credit / max_width) < self.cfg.iron_condor_min_credit_width_ratio
        ):
            return []

        max_loss_per_spread = (max_width - net_credit) * 100.0
        contracts = self.cfg.default_contracts

        legs = [
            OrderLeg(
                symbol=lp_meta.code,
                option_type=OptionType.PUT,
                strike=lp_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.BUY,
                qty=contracts,
                expected_mid=round(lp_snap.mid_price, 2),
                bid=lp_snap.bid_price,
                ask=lp_snap.ask_price,
                delta=lp_snap.delta,
                open_interest=lp_snap.open_interest,
                is_protective=True,
            ),
            OrderLeg(
                symbol=lc_meta.code,
                option_type=OptionType.CALL,
                strike=lc_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.BUY,
                qty=contracts,
                expected_mid=round(lc_snap.mid_price, 2),
                bid=lc_snap.bid_price,
                ask=lc_snap.ask_price,
                delta=lc_snap.delta,
                open_interest=lc_snap.open_interest,
                is_protective=True,
            ),
            OrderLeg(
                symbol=sp_meta.code,
                option_type=OptionType.PUT,
                strike=sp_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.SELL,
                qty=contracts,
                expected_mid=round(sp_snap.mid_price, 2),
                bid=sp_snap.bid_price,
                ask=sp_snap.ask_price,
                delta=sp_snap.delta,
                open_interest=sp_snap.open_interest,
                is_protective=False,
            ),
            OrderLeg(
                symbol=sc_meta.code,
                option_type=OptionType.CALL,
                strike=sc_meta.strike_price,
                expiry_date=expiry_date,
                side=OrderSide.SELL,
                qty=contracts,
                expected_mid=round(sc_snap.mid_price, 2),
                bid=sc_snap.bid_price,
                ask=sc_snap.ask_price,
                delta=sc_snap.delta,
                open_interest=sc_snap.open_interest,
                is_protective=False,
            ),
        ]

        return [
            TradeIntent(
                intent_id=f"open-ic-{uuid.uuid4().hex[:10]}",
                action="OPEN_SPREAD",
                strategy_name=self.name,
                underlying=underlying,
                expiry_date=expiry_date,
                legs=legs,
                contracts=contracts,
                expected_net_credit=round(net_credit, 4),
                max_loss_per_spread=round(max_loss_per_spread, 2),
                total_max_loss=round(max_loss_per_spread * contracts, 2),
                dte=dte,
                reason=(
                    f"Iron Condor entry: {underlying} ${spot:.2f} near SMA20 ${sma20:.2f}, "
                    f"avg IV {avg_iv:.1f}% / HV {hv_20_pct:.1f}%, credit ${net_credit:.2f}"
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
