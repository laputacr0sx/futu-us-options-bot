"""Main trading bot engine coordinating clock, broker, strategy, risk, execution, and ledger."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from futu_bot.analysis.recommender import MarketRecommender
from futu_bot.broker.base import BrokerAdapter
from futu_bot.broker.futu_webapi import FutuWebAPIBroker
from futu_bot.broker.mock_broker import MockBroker
from futu_bot.config import BotSettings
from futu_bot.execution.order_manager import ExecutionManager
from futu_bot.models import (
    QuoteSnapshot,
    StrategyRecommendation,
    normalize_us_symbol,
)
from futu_bot.pricing.black_scholes import compute_realized_hv
from futu_bot.risk.risk_gate import RiskGate
from futu_bot.session.us_clock import USMarketClock
from futu_bot.storage.firestore_ledger import FirestoreLedger
from futu_bot.strategy.base import OptionStrategy
from futu_bot.strategy.credit_spread import (
    BearCallCreditSpreadStrategy,
    BullPutCreditSpreadStrategy,
)
from futu_bot.strategy.debit_spread import (
    BearPutDebitSpreadStrategy,
    BullCallDebitSpreadStrategy,
)
from futu_bot.strategy.iron_condor import IronCondorStrategy

if TYPE_CHECKING:
    from futu_bot.storage.ledger import TradeLedger

    LedgerBackend = TradeLedger | FirestoreLedger
else:
    LedgerBackend = Any

logger = logging.getLogger(__name__)


def build_broker(settings: BotSettings) -> BrokerAdapter:
    if settings.trading_env == "MOCK":
        return MockBroker(rate=settings.risk_free_rate)
    return FutuWebAPIBroker(config=settings.futu)


def build_ledger(settings: BotSettings) -> LedgerBackend:
    if settings.storage_backend == "firestore":
        if not settings.firestore_project_id or not settings.firestore_database_id:
            raise ValueError(
                "firestore_project_id and firestore_database_id are required "
                "when storage_backend='firestore'."
            )
        return FirestoreLedger(
            project_id=settings.firestore_project_id,
            database_id=settings.firestore_database_id,
        )
    from futu_bot.storage.ledger import TradeLedger

    return TradeLedger(settings.sqlite_path)


def build_strategies(settings: BotSettings) -> dict[str, OptionStrategy]:
    cfg = settings.strategy
    return {
        "bull_put_credit_spread": BullPutCreditSpreadStrategy(cfg),
        "bear_call_credit_spread": BearCallCreditSpreadStrategy(cfg),
        "iron_condor": IronCondorStrategy(cfg),
        "bull_call_debit_spread": BullCallDebitSpreadStrategy(cfg),
        "bear_put_debit_spread": BearPutDebitSpreadStrategy(cfg),
    }


def build_strategy(settings: BotSettings) -> OptionStrategy:
    registry = build_strategies(settings)
    if settings.active_strategy == "auto":
        return registry["bull_put_credit_spread"]
    return registry.get(settings.active_strategy, registry["bull_put_credit_spread"])


class TradingBotEngine:
    """Orchestrates startup reconciliation and single scan/manage cycles."""

    def __init__(
        self,
        settings: BotSettings,
        broker: BrokerAdapter | None = None,
        strategy: OptionStrategy | None = None,
        ledger: LedgerBackend | None = None,
        clock: USMarketClock | None = None,
    ) -> None:
        self.settings = settings
        self.broker = broker or build_broker(settings)
        self.strategies = build_strategies(settings)
        self.strategy = strategy or build_strategy(settings)
        if strategy is not None:
            self.strategies[strategy.name] = strategy
        self.recommender = MarketRecommender(settings.strategy)
        self.ledger: LedgerBackend = ledger or build_ledger(settings)
        self.clock = clock or USMarketClock(
            tz_name=settings.session.timezone,
            entry_start_hm=settings.session.entry_start_hm,
            entry_end_hm=settings.session.entry_end_hm,
            exit_start_hm=settings.session.exit_start_hm,
            exit_end_hm=settings.session.exit_end_hm,
        )
        self.risk_gate = RiskGate(settings.trading_env, settings.risk)
        self.executor = ExecutionManager(self.broker, self.ledger, settings.execution)

        self.started_at = datetime.now(UTC).isoformat()
        self.last_cycle_at: str | None = None
        self.last_error: str | None = None
        self.last_reconcile_mismatches: list[dict] = []
        self.last_recommendations: list[StrategyRecommendation] = []

    def startup_reconcile(self) -> dict[str, Any]:
        health = self.broker.check_health()
        mismatches = self.executor.reconcile_positions()
        self.last_reconcile_mismatches = mismatches
        return {
            "broker_health": health,
            "mismatches": mismatches,
        }

    def _current_trading_date_str(self, dt: datetime | None = None) -> str:
        if isinstance(self.broker, MockBroker):
            return self.broker.current_date.isoformat()
        now_et = self.clock._to_local(dt)
        return now_et.date().isoformat()

    def analyze_market(
        self,
        symbols: list[str] | None = None,
        vix_level: float | None = None,
        dt: datetime | None = None,
    ) -> list[StrategyRecommendation]:
        """Fetch live/mock bars and option snapshots and generate strategy recommendations."""
        targets = symbols or self.settings.universe
        trading_date = self._current_trading_date_str(dt)
        results: list[StrategyRecommendation] = []

        for raw_sym in targets:
            sym = normalize_us_symbol(raw_sym)
            u_snaps = self.broker.get_snapshots([sym])
            u_snap = u_snaps.get(sym)
            if u_snap is None or u_snap.last_price <= 0:
                continue

            bars = self.broker.get_daily_bars(
                sym,
                count=max(self.settings.strategy.sma_period, self.settings.strategy.hv_window) + 15,
            )
            if len(bars) < self.settings.strategy.hv_window + 1:
                continue
            hv_20 = compute_realized_hv(
                [b.close for b in bars], window=self.settings.strategy.hv_window
            )

            exps = self.broker.get_option_expirations(sym)
            in_range_exps = [
                e
                for e in exps
                if self.settings.strategy.min_dte <= e[1] <= self.settings.strategy.max_dte
            ]
            near_chain = []
            opt_snaps: dict[str, QuoteSnapshot] = {}
            if in_range_exps:
                start_exp = min(e[0] for e in in_range_exps)
                end_exp = max(e[0] for e in in_range_exps)
                chain = self.broker.get_option_chain(sym, start_exp, end_exp)
                spot = u_snap.last_price
                near_chain = [c for c in chain if spot * 0.85 <= c.strike_price <= spot * 1.15]
                if near_chain:
                    opt_snaps = self.broker.get_snapshots([c.code for c in near_chain])

            rec = self.recommender.recommend_from_broker(
                underlying=sym,
                as_of_date=trading_date,
                underlying_snapshot=u_snap,
                daily_bars=bars,
                expirations=exps,
                option_chain=near_chain,
                option_snapshots=opt_snaps,
                hv_20_pct=hv_20,
                vix_level=vix_level,
                source="mock_broker" if isinstance(self.broker, MockBroker) else "futu_webapi",
            )
            self.ledger.record_recommendation(rec)
            results.append(rec)

        if results:
            self.last_recommendations = results
        return results

    def run_cycle(
        self,
        *,
        ignore_clock: bool = False,
        dt: datetime | None = None,
        allow_entry: bool = True,
    ) -> dict[str, Any]:
        """Run one exit-management + entry-scan cycle."""
        self.last_cycle_at = datetime.now(UTC).isoformat()
        effective_strategy = (
            "auto" if self.settings.active_strategy == "auto" else self.strategy.name
        )
        summary: dict[str, Any] = {
            "timestamp": self.last_cycle_at,
            "trading_env": self.settings.trading_env,
            "strategy": effective_strategy,
            "recommendations": [],
            "exits_executed": [],
            "entries_executed": [],
            "risk_rejections": [],
            "skipped_reason": None,
        }

        can_exit = ignore_clock or self.clock.is_in_exit_window(dt)
        can_enter = allow_entry and (ignore_clock or self.clock.is_in_entry_window(dt))
        if not can_exit and not can_enter:
            summary["skipped_reason"] = "Outside US regular market trading window"
            return summary

        cash = self.broker.get_account_cash()
        trading_date = self._current_trading_date_str(dt)
        daily_start_nav = self.ledger.get_daily_start_nav(trading_date)
        if daily_start_nav is None:
            daily_start_nav = cash.net_asset

        self.ledger.record_equity_snapshot(
            trading_date=trading_date,
            net_asset=cash.net_asset,
            cash=cash.cash,
            market_value=cash.market_value,
            unrealized_pnl=cash.unrealized_pnl,
            realized_pnl=cash.realized_pnl,
        )

        # 1. Manage existing open spreads (always dispatch by each spread's own strategy)
        open_spreads = self.ledger.get_open_spreads()
        if can_exit and open_spreads:
            leg_symbols: set[str] = set()
            for sp in open_spreads:
                for leg in json.loads(sp.legs_json):
                    leg_symbols.add(normalize_us_symbol(leg["symbol"]))
            leg_snaps = self.broker.get_snapshots(sorted(leg_symbols))
            exit_intents = []
            for sp in open_spreads:
                strat = self.strategies.get(sp.strategy_name, self.strategy)
                exit_intents.extend(strat.generate_exit_intents([sp], leg_snaps))
            for intent in exit_intents:
                decision = self.risk_gate.evaluate(
                    intent, cash, open_spreads, leg_snaps, daily_start_nav
                )
                self.ledger.record_risk_event(
                    intent_id=intent.intent_id,
                    underlying=intent.underlying,
                    action=intent.action,
                    approved=decision.approved,
                    reasons=decision.reasons,
                )
                if not decision.approved:
                    summary["risk_rejections"].append(
                        {"intent_id": intent.intent_id, "reasons": decision.reasons}
                    )
                    continue
                closed = self.executor.execute_intent(intent)
                if closed is not None:
                    summary["exits_executed"].append(
                        {
                            "spread_id": closed.spread_id,
                            "underlying": closed.underlying,
                            "strategy": closed.strategy_name,
                            "status": closed.status.value,
                            "realized_pnl": closed.realized_pnl,
                            "reason": closed.exit_reason,
                        }
                    )

        # Refresh state after exits
        cash = self.broker.get_account_cash()
        open_spreads = self.ledger.get_open_spreads()

        # 2. Scan universe for regime recommendations and defined-risk entries
        if can_enter and len(open_spreads) < self.settings.risk.max_open_spreads_total:
            open_underlyings = {normalize_us_symbol(s.underlying) for s in open_spreads}
            latest_recs: list[StrategyRecommendation] = []
            for raw_sym in self.settings.universe:
                sym = normalize_us_symbol(raw_sym)
                if (
                    self.settings.risk.max_open_spreads_per_underlying <= 1
                    and sym in open_underlyings
                ):
                    continue
                if len(open_spreads) >= self.settings.risk.max_open_spreads_total:
                    break

                u_snaps = self.broker.get_snapshots([sym])
                u_snap = u_snaps.get(sym)
                if u_snap is None or u_snap.last_price <= 0:
                    continue

                bars = self.broker.get_daily_bars(
                    sym,
                    count=max(self.settings.strategy.sma_period, self.settings.strategy.hv_window)
                    + 15,
                )
                if len(bars) < self.settings.strategy.hv_window + 1:
                    continue
                hv_20 = compute_realized_hv(
                    [b.close for b in bars], window=self.settings.strategy.hv_window
                )

                exps = self.broker.get_option_expirations(sym)
                in_range_exps = [
                    e
                    for e in exps
                    if self.settings.strategy.min_dte <= e[1] <= self.settings.strategy.max_dte
                ]
                if not in_range_exps:
                    continue
                start_exp = min(e[0] for e in in_range_exps)
                end_exp = max(e[0] for e in in_range_exps)

                chain = self.broker.get_option_chain(sym, start_exp, end_exp)
                # Narrow snapshot fetch to strikes within +-15% of spot to conserve quota
                spot = u_snap.last_price
                near_chain = [c for c in chain if spot * 0.85 <= c.strike_price <= spot * 1.15]
                if not near_chain:
                    continue
                opt_snaps = self.broker.get_snapshots([c.code for c in near_chain])

                rec = self.recommender.recommend_from_broker(
                    underlying=sym,
                    as_of_date=trading_date,
                    underlying_snapshot=u_snap,
                    daily_bars=bars,
                    expirations=exps,
                    option_chain=near_chain,
                    option_snapshots=opt_snaps,
                    hv_20_pct=hv_20,
                    source="mock_broker" if isinstance(self.broker, MockBroker) else "futu_webapi",
                )
                self.ledger.record_recommendation(rec)
                latest_recs.append(rec)
                summary["recommendations"].append(
                    {
                        "underlying": rec.underlying,
                        "recommended_strategy": rec.recommended_strategy,
                        "trend_regime": rec.regime.trend_regime.value,
                        "volatility_regime": rec.regime.volatility_regime.value,
                        "iv_hv_ratio": rec.regime.iv_hv_ratio,
                        "confidence": rec.confidence,
                    }
                )

                if self.settings.active_strategy == "auto":
                    if rec.recommended_strategy == "stand_aside":
                        continue
                    active_strat = self.strategies[rec.recommended_strategy]
                else:
                    active_strat = self.strategy

                intents = active_strat.generate_entry_intents(
                    underlying=sym,
                    underlying_snapshot=u_snap,
                    daily_bars=bars,
                    expirations=exps,
                    option_chain=near_chain,
                    option_snapshots=opt_snaps,
                    hv_20_pct=hv_20,
                )

                for intent in intents:
                    decision = self.risk_gate.evaluate(
                        intent, cash, open_spreads, opt_snaps, daily_start_nav
                    )
                    self.ledger.record_risk_event(
                        intent_id=intent.intent_id,
                        underlying=intent.underlying,
                        action=intent.action,
                        approved=decision.approved,
                        reasons=decision.reasons,
                    )
                    if not decision.approved:
                        summary["risk_rejections"].append(
                            {"intent_id": intent.intent_id, "reasons": decision.reasons}
                        )
                        continue
                    opened = self.executor.execute_intent(intent)
                    if opened is not None:
                        summary["entries_executed"].append(
                            {
                                "spread_id": opened.spread_id,
                                "underlying": opened.underlying,
                                "strategy": opened.strategy_name,
                                "expiry_date": opened.expiry_date,
                                "status": opened.status.value,
                                "entry_credit": opened.entry_credit_per_spread,
                                "max_loss": opened.max_loss_per_spread * opened.contracts,
                            }
                        )
                        if opened.status.value == "OPEN":
                            open_spreads.append(opened)
                            open_underlyings.add(sym)
                            cash = self.broker.get_account_cash()

            if latest_recs:
                self.last_recommendations = latest_recs

        return summary

    def get_status(self) -> dict[str, Any]:
        ledger_summary = self.ledger.get_summary()
        return {
            "status": "ok",
            "trading_env": self.settings.trading_env,
            "active_strategy": (
                "auto" if self.settings.active_strategy == "auto" else self.strategy.name
            ),
            "universe": self.settings.universe,
            "started_at": self.started_at,
            "last_cycle_at": self.last_cycle_at,
            "last_error": self.last_error,
            "reconcile_mismatches": self.last_reconcile_mismatches,
            "latest_recommendations": [
                r.model_dump(mode="json") for r in self.last_recommendations
            ],
            "ledger": ledger_summary,
        }
