"""Rule-based market regime analyzer and US option strategy recommender."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

from futu_bot.config import StrategyConfig
from futu_bot.models import (
    Bar,
    MarketEvent,
    MarketRegimeSnapshot,
    OptionContractMeta,
    QuoteSnapshot,
    StrategyRecommendation,
    TrendRegime,
    VolatilityRegime,
    normalize_us_symbol,
)
from futu_bot.pricing.black_scholes import (
    compute_realized_hv,
    compute_return_pct,
    compute_rsi,
    compute_sma,
)

# Scheduled FOMC rate decision dates (statement days)
FOMC_DECISION_DATES: tuple[str, ...] = (
    "2026-12-09",
    "2027-01-27",
    "2027-03-17",
    "2027-04-28",
    "2027-06-09",
    "2027-07-28",
    "2027-09-15",
    "2027-10-27",
    "2027-12-08",
)


def dec2026_us_market_snapshots() -> list[dict[str, Any]]:
    """Verified late-December 2026 US ETF market snapshots (as of Dec 24, 2026 close).

    Sources: Dec 24, 2026 NYSE close (SPX 7,430.93 +0.71%, +6.55% off Dec 16 low,
    reclaimed 50- and 200-DMA, RSI~75; VIX 14.82; SPY IV30 12.4% / rank 15% vs
    20d HV 19.4%; QQQ IV30 17.8% / rank 11% vs ~24% recent HV). Exact SMA levels
    are left as None where not directly cited; trend_override reflects verified
    technical posture.
    """
    return [
        {
            "underlying": "US.SPY",
            "as_of_date": "2026-12-24",
            "spot": 740.23,
            "sma_20": None,
            "sma_50": None,
            "return_5d_pct": 6.55,
            "rsi_14": 75.1,
            "iv_pct": 12.4,
            "hv_20_pct": 19.4,
            "iv_rank_pct": 15.0,
            "vix_level": 14.82,
            "trend_override": TrendRegime.OVERBOUGHT_BOUNCE,
            "upcoming_events": [
                MarketEvent(
                    event_date="2027-01-27",
                    name="FOMC Rate Decision (markets pricing ~25 bps hike risk)",
                    impact="HIGH",
                )
            ],
            "source": "dec2026_verified_snapshot",
        },
        {
            "underlying": "US.QQQ",
            "as_of_date": "2026-12-24",
            "spot": 680.84,
            "sma_20": None,
            "sma_50": None,
            "return_5d_pct": 1.2,
            "rsi_14": None,
            "iv_pct": 17.8,
            "hv_20_pct": 24.0,
            "iv_rank_pct": 11.0,
            "vix_level": 14.82,
            "trend_override": TrendRegime.BULLISH,
            "upcoming_events": [
                MarketEvent(
                    event_date="2027-01-27",
                    name="FOMC Rate Decision (markets pricing ~25 bps hike risk)",
                    impact="HIGH",
                )
            ],
            "source": "dec2026_verified_snapshot",
        },
        {
            "underlying": "US.IWM",
            "as_of_date": "2026-12-24",
            "spot": 268.07,
            "sma_20": None,
            "sma_50": None,
            "return_5d_pct": 0.5,
            "rsi_14": None,
            "iv_pct": 19.0,
            "hv_20_pct": 23.0,
            "iv_rank_pct": 20.0,
            "vix_level": 14.82,
            "trend_override": TrendRegime.SIDEWAYS,
            "upcoming_events": [
                MarketEvent(
                    event_date="2027-01-27",
                    name="FOMC Rate Decision (markets pricing ~25 bps hike risk)",
                    impact="HIGH",
                )
            ],
            "source": "dec2026_verified_snapshot",
        },
    ]


class MarketRecommender:
    """Classifies volatility & trend regimes and recommends defined-risk option strategies."""

    def __init__(self, config: StrategyConfig) -> None:
        self.cfg = config

    def classify_volatility(
        self,
        iv_pct: float,
        hv_20_pct: float,
        iv_rank_pct: float | None = None,
        vix_level: float | None = None,
    ) -> VolatilityRegime:
        ratio = (iv_pct / hv_20_pct) if hv_20_pct > 0.0 else 1.0
        if ratio < self.cfg.low_iv_hv_threshold or (iv_rank_pct is not None and iv_rank_pct < 25.0):
            return VolatilityRegime.LOW_IV
        if ratio >= self.cfg.high_iv_hv_threshold or (
            iv_rank_pct is not None and iv_rank_pct >= 50.0
        ):
            return VolatilityRegime.HIGH_IV
        if vix_level is not None and vix_level < 15.0:
            return VolatilityRegime.LOW_IV
        if vix_level is not None and vix_level >= 25.0:
            return VolatilityRegime.HIGH_IV
        return VolatilityRegime.NORMAL_IV

    def classify_trend(
        self,
        spot: float,
        sma_20: float | None,
        sma_50: float | None,
        rsi_14: float | None = None,
    ) -> TrendRegime:
        if rsi_14 is not None and rsi_14 >= self.cfg.overbought_rsi:
            return TrendRegime.OVERBOUGHT_BOUNCE
        if rsi_14 is not None and rsi_14 <= self.cfg.oversold_rsi:
            return TrendRegime.OVERSOLD_DROP

        ref_sma = sma_50 if (sma_50 is not None and sma_50 > 0.0) else sma_20
        if ref_sma is None or ref_sma <= 0.0:
            return TrendRegime.SIDEWAYS

        dev = (spot - ref_sma) / ref_sma
        if abs(dev) <= 0.015:
            return TrendRegime.SIDEWAYS
        if dev > 0.015:
            return TrendRegime.BULLISH
        return TrendRegime.BEARISH

    def collect_upcoming_events(
        self,
        as_of_date: str,
        extra_events: Sequence[MarketEvent] | None = None,
        window_days: int = 45,
    ) -> list[MarketEvent]:
        try:
            ref = date.fromisoformat(as_of_date)
        except ValueError:
            return list(extra_events or [])

        found: list[MarketEvent] = []
        seen_keys: set[tuple[str, str]] = set()

        for ev in extra_events or []:
            try:
                ev_date = date.fromisoformat(ev.event_date)
            except ValueError:
                continue
            delta = (ev_date - ref).days
            if 0 <= delta <= window_days:
                key = (ev.event_date, ev.name)
                if key not in seen_keys:
                    seen_keys.add(key)
                    found.append(ev)

        existing_dates = {e.event_date for e in found}
        for ds in FOMC_DECISION_DATES:
            ev_date = date.fromisoformat(ds)
            delta = (ev_date - ref).days
            if 0 <= delta <= window_days and ds not in existing_dates:
                ev = MarketEvent(
                    event_date=ds,
                    name="FOMC Rate Decision",
                    impact="HIGH",
                )
                seen_keys.add((ds, ev.name))
                found.append(ev)

        found.sort(key=lambda e: e.event_date)
        return found

    def build_snapshot(
        self,
        *,
        underlying: str,
        as_of_date: str,
        spot: float,
        iv_pct: float,
        hv_20_pct: float,
        sma_20: float | None = None,
        sma_50: float | None = None,
        return_5d_pct: float = 0.0,
        rsi_14: float | None = None,
        iv_rank_pct: float | None = None,
        vix_level: float | None = None,
        upcoming_events: Sequence[MarketEvent] | None = None,
        trend_override: TrendRegime | None = None,
        source: str = "live",
    ) -> MarketRegimeSnapshot:
        iv_hv_ratio = round(iv_pct / hv_20_pct, 3) if hv_20_pct > 0.0 else 1.0
        vol_regime = self.classify_volatility(iv_pct, hv_20_pct, iv_rank_pct, vix_level)
        trend_regime = (
            trend_override
            if trend_override is not None
            else self.classify_trend(spot, sma_20, sma_50, rsi_14)
        )
        events = self.collect_upcoming_events(
            as_of_date, extra_events=upcoming_events, window_days=45
        )
        return MarketRegimeSnapshot(
            underlying=normalize_us_symbol(underlying),
            as_of_date=as_of_date,
            spot=round(spot, 2),
            sma_20=round(sma_20, 2) if sma_20 is not None else None,
            sma_50=round(sma_50, 2) if sma_50 is not None else None,
            return_5d_pct=round(return_5d_pct, 2),
            rsi_14=round(rsi_14, 2) if rsi_14 is not None else None,
            iv_pct=round(iv_pct, 2),
            hv_20_pct=round(hv_20_pct, 2),
            iv_hv_ratio=iv_hv_ratio,
            iv_rank_pct=round(iv_rank_pct, 1) if iv_rank_pct is not None else None,
            vix_level=round(vix_level, 2) if vix_level is not None else None,
            trend_regime=trend_regime,
            volatility_regime=vol_regime,
            upcoming_events=events,
            source=source,
        )

    def recommend_from_snapshot(self, snapshot: MarketRegimeSnapshot) -> StrategyRecommendation:
        vol = snapshot.volatility_regime
        trend = snapshot.trend_regime
        rationale: list[str] = [
            (
                f"{snapshot.underlying} @ ${snapshot.spot:.2f} | IV {snapshot.iv_pct:.1f}% vs "
                f"HV20 {snapshot.hv_20_pct:.1f}% (IV/HV={snapshot.iv_hv_ratio:.2f}) -> {vol.value}"
            ),
            f"Trend classification: {trend.value}"
            + (f" (RSI14={snapshot.rsi_14:.1f})" if snapshot.rsi_14 is not None else ""),
        ]
        if snapshot.vix_level is not None:
            rationale.append(f"Market volatility index (VIX): {snapshot.vix_level:.2f}")
        if snapshot.iv_rank_pct is not None:
            rationale.append(f"IV rank/percentile: {snapshot.iv_rank_pct:.1f}%")

        recommended: str = "stand_aside"
        alternative: str | None = None
        avoid: list[str] = []
        confidence: str = "MEDIUM"
        size_multiplier = 1.0

        credit_strategies = [
            "bull_put_credit_spread",
            "bear_call_credit_spread",
            "iron_condor",
        ]
        debit_strategies = [
            "bull_call_debit_spread",
            "bear_put_debit_spread",
        ]

        if vol == VolatilityRegime.HIGH_IV:
            avoid = list(debit_strategies)
            if trend == TrendRegime.BULLISH:
                recommended = "bull_put_credit_spread"
                alternative = "iron_condor"
                confidence = "HIGH"
                rationale.append("Rich IV favors selling OTM put spreads below uptrend support.")
            elif trend == TrendRegime.BEARISH:
                recommended = "bear_call_credit_spread"
                alternative = "iron_condor"
                confidence = "HIGH"
                rationale.append("Rich IV in a downtrend favors selling OTM call credit spreads.")
            elif trend == TrendRegime.OVERBOUGHT_BOUNCE:
                recommended = "bear_call_credit_spread"
                alternative = "iron_condor"
                confidence = "MEDIUM"
                size_multiplier = 0.75
                rationale.append(
                    "Rich IV with overbought momentum favors defined-risk bear call credit spreads."
                )
            elif trend == TrendRegime.SIDEWAYS:
                recommended = "iron_condor"
                alternative = "bull_put_credit_spread"
                confidence = "HIGH"
                rationale.append("Rich IV in a range-bound tape favors neutral Iron Condors.")
            else:  # OVERSOLD_DROP
                recommended = "bull_put_credit_spread"
                alternative = "stand_aside"
                confidence = "LOW"
                size_multiplier = 0.5
                rationale.append(
                    "Caution: oversold drop can rebound sharply or extend; "
                    "wait for stabilization and reduce size."
                )

        elif vol == VolatilityRegime.LOW_IV:
            avoid = list(credit_strategies)
            if trend == TrendRegime.BULLISH:
                recommended = "bull_call_debit_spread"
                alternative = "stand_aside"
                confidence = "HIGH"
                rationale.append(
                    "Low IV makes options relatively cheap; favor defined-risk "
                    "bull call debit spreads over selling thin credits."
                )
            elif trend == TrendRegime.OVERBOUGHT_BOUNCE:
                recommended = "bull_call_debit_spread"
                alternative = "bear_put_debit_spread"
                confidence = "MEDIUM"
                size_multiplier = 0.5
                rationale.append(
                    "Low IV favors buying debit spreads rather than selling cheap premium. "
                    "Because RSI is overbought, cut size for pullback risk and consider "
                    "a bear put debit spread as a cheap hedge."
                )
            elif trend == TrendRegime.BEARISH:
                recommended = "bear_put_debit_spread"
                alternative = "stand_aside"
                confidence = "HIGH"
                rationale.append(
                    "Low IV in a downtrend favors defined-risk bear put debit spreads "
                    "with positive vega."
                )
            elif trend == TrendRegime.SIDEWAYS:
                recommended = "stand_aside"
                alternative = "bull_call_debit_spread"
                confidence = "MEDIUM"
                size_multiplier = 0.0
                rationale.append(
                    "Low IV with sideways price action offers poor reward for both sellers "
                    "and directional buyers; stand aside until breakout."
                )
            else:  # OVERSOLD_DROP
                recommended = "stand_aside"
                alternative = "bull_call_debit_spread"
                confidence = "LOW"
                size_multiplier = 0.0
                rationale.append(
                    "Low IV with oversold drop carries reversal whipsaw risk; "
                    "wait for trend confirmation."
                )

        else:  # NORMAL_IV
            if trend == TrendRegime.BULLISH:
                recommended = "bull_call_debit_spread"
                alternative = "bull_put_credit_spread"
                confidence = "MEDIUM"
                rationale.append(
                    "Balanced IV/HV in an uptrend supports bull call debit spreads "
                    "with bull put spreads as an alternative."
                )
            elif trend == TrendRegime.OVERBOUGHT_BOUNCE:
                recommended = "bull_call_debit_spread"
                alternative = "bull_put_credit_spread"
                confidence = "LOW"
                size_multiplier = 0.5
                rationale.append(
                    "Balanced IV with overbought readings: reduce sizing "
                    "and avoid chasing wide credit risk."
                )
            elif trend == TrendRegime.BEARISH:
                recommended = "bear_put_debit_spread"
                alternative = "bear_call_credit_spread"
                confidence = "MEDIUM"
                rationale.append(
                    "Balanced IV/HV in a downtrend supports bear put debit spreads "
                    "with bear call spreads as an alternative."
                )
            elif trend == TrendRegime.SIDEWAYS:
                recommended = "stand_aside"
                alternative = "iron_condor"
                confidence = "LOW"
                size_multiplier = 0.0
                rationale.append(
                    "Neutral IV and sideways trend lack strong edge; "
                    "stand aside or wait for IV expansion."
                )
            else:  # OVERSOLD_DROP
                recommended = "stand_aside"
                alternative = "bull_put_credit_spread"
                confidence = "LOW"
                size_multiplier = 0.0
                rationale.append(
                    "Balanced IV with oversold drop warrants patience until stabilization."
                )

        suggested_params: dict[str, Any] = {
            "iv_hv_ratio": snapshot.iv_hv_ratio,
            "target_dte_min": self.cfg.min_dte,
            "target_dte_max": self.cfg.max_dte,
            "event_in_window": False,
        }
        if recommended in ("bull_call_debit_spread", "bear_put_debit_spread"):
            suggested_params.update(
                {
                    "wing_width": self.cfg.debit_wing_width,
                    "long_delta": 0.55 if recommended == "bull_call_debit_spread" else -0.55,
                    "max_debit_width_ratio": self.cfg.max_debit_width_ratio,
                    "take_profit_pct": self.cfg.debit_take_profit_pct,
                    "stop_loss_pct": self.cfg.debit_stop_loss_pct,
                }
            )
        elif recommended in credit_strategies:
            suggested_params.update(
                {
                    "wing_width": self.cfg.wing_width,
                    "short_delta": (
                        self.cfg.short_put_delta
                        if recommended == "bull_put_credit_spread"
                        else abs(self.cfg.short_put_delta)
                        if recommended == "bear_call_credit_spread"
                        else self.cfg.iron_condor_short_delta
                    ),
                    "min_credit_width_ratio": (
                        self.cfg.iron_condor_min_credit_width_ratio
                        if recommended == "iron_condor"
                        else self.cfg.min_credit_width_ratio
                    ),
                    "take_profit_pct": self.cfg.take_profit_pct,
                    "stop_loss_credit_mult": self.cfg.stop_loss_credit_mult,
                }
            )

        high_events = [e for e in snapshot.upcoming_events if e.impact == "HIGH"]
        if high_events:
            suggested_params["event_in_window"] = True
            suggested_params["events"] = [f"{e.event_date}: {e.name}" for e in high_events]
            ev_desc = f"{high_events[0].event_date} {high_events[0].name}"
            if recommended in credit_strategies:
                size_multiplier = min(size_multiplier, 0.5)
                rationale.append(
                    f"High-impact event inside 30-45 DTE window ({ev_desc}): "
                    "capped credit spread size multiplier at 0.5x."
                )
            else:
                rationale.append(
                    f"High-impact event inside 30-45 DTE window ({ev_desc}): "
                    "defined-risk debit spreads benefit from capped loss "
                    "and potential IV expansion into the event."
                )

        return StrategyRecommendation(
            underlying=snapshot.underlying,
            as_of_date=snapshot.as_of_date,
            recommended_strategy=recommended,  # type: ignore[arg-type]
            alternative_strategy=alternative,
            avoid_strategies=avoid,
            confidence=confidence,  # type: ignore[arg-type]
            size_multiplier=size_multiplier,
            target_dte_min=self.cfg.min_dte,
            target_dte_max=self.cfg.max_dte,
            suggested_params=suggested_params,
            rationale=rationale,
            regime=snapshot,
        )

    def recommend_from_broker(
        self,
        *,
        underlying: str,
        as_of_date: str,
        underlying_snapshot: QuoteSnapshot,
        daily_bars: Sequence[Bar],
        expirations: Sequence[tuple[str, int, str]],
        option_chain: Sequence[OptionContractMeta],
        option_snapshots: dict[str, QuoteSnapshot],
        hv_20_pct: float | None = None,
        vix_level: float | None = None,
        iv_rank_pct: float | None = None,
        upcoming_events: Sequence[MarketEvent] | None = None,
        source: str = "live",
    ) -> StrategyRecommendation:
        closes = [b.close for b in daily_bars]
        spot = underlying_snapshot.last_price

        sma_20 = (
            compute_sma(closes, self.cfg.sma_short_period)
            if len(closes) >= self.cfg.sma_short_period
            else None
        )
        sma_50 = (
            compute_sma(closes, self.cfg.sma_period) if len(closes) >= self.cfg.sma_period else None
        )
        rsi_14 = compute_rsi(closes, 14) if len(closes) >= 15 else None
        ret_5d = compute_return_pct(closes, 5) if len(closes) >= 6 else 0.0

        if hv_20_pct is None:
            hv_20_pct = (
                compute_realized_hv(closes, window=self.cfg.hv_window)
                if len(closes) >= self.cfg.hv_window + 1
                else 0.0
            )

        # Estimate ATM IV30 from the option nearest midpoint DTE and spot strike
        eligible_exps = [
            (exp_date, dte)
            for exp_date, dte, _cycle in expirations
            if self.cfg.min_dte <= dte <= self.cfg.max_dte
        ]
        iv_pct = hv_20_pct
        if eligible_exps and option_chain and option_snapshots:
            target_dte = (self.cfg.min_dte + self.cfg.max_dte) / 2.0
            chosen_exp, _ = min(eligible_exps, key=lambda item: abs(item[1] - target_dte))
            snaps_for_exp = [
                option_snapshots[c.code]
                for c in option_chain
                if c.expiry_date == chosen_exp
                and c.code in option_snapshots
                and option_snapshots[c.code].iv_pct > 0
            ]
            if snaps_for_exp:
                atm_snaps = sorted(snaps_for_exp, key=lambda s: abs(s.strike_price - spot))[:2]
                iv_pct = sum(s.iv_pct for s in atm_snaps) / float(len(atm_snaps))

        snap = self.build_snapshot(
            underlying=underlying,
            as_of_date=as_of_date,
            spot=spot,
            sma_20=sma_20,
            sma_50=sma_50,
            return_5d_pct=ret_5d,
            rsi_14=rsi_14,
            iv_pct=iv_pct,
            hv_20_pct=hv_20_pct,
            iv_rank_pct=iv_rank_pct,
            vix_level=vix_level,
            upcoming_events=upcoming_events,
            source=source,
        )
        return self.recommend_from_snapshot(snap)
