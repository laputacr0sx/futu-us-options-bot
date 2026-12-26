"""Tests for RSI/returns, MarketRecommender, debit/Bear Call spreads, auto-routing, API, CLI."""

from __future__ import annotations

import asyncio
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path

from fastapi.routing import APIRoute

from futu_bot.analysis.recommender import MarketRecommender, dec2026_us_market_snapshots
from futu_bot.broker.mock_broker import MockBroker
from futu_bot.cli import main as cli_main
from futu_bot.config import BotSettings, StrategyConfig
from futu_bot.engine import TradingBotEngine
from futu_bot.execution.order_manager import ExecutionManager
from futu_bot.models import Bar, OrderSide, SpreadStatus, TrendRegime, VolatilityRegime
from futu_bot.pricing.black_scholes import compute_realized_hv, compute_return_pct, compute_rsi
from futu_bot.risk.risk_gate import RiskGate
from futu_bot.server import create_app
from futu_bot.storage.ledger import TradeLedger
from futu_bot.strategy.credit_spread import BearCallCreditSpreadStrategy
from futu_bot.strategy.debit_spread import (
    BearPutDebitSpreadStrategy,
    BullCallDebitSpreadStrategy,
)


def _set_downtrend_bars(
    broker: MockBroker,
    symbol: str,
    spot: float,
    iv_pct: float,
    n: int = 65,
    wave: float = 0.003,
) -> None:
    """Configure deterministic downtrend bars so spot < SMA(50) and IV/HV is controlled."""
    u = broker._underlyings[symbol]
    drift = -0.0020
    price = spot / math.exp(drift * (n - 1))
    bars: list[Bar] = []
    for i in range(n):
        w = wave * (1.0 if i % 2 == 0 else -1.0)
        close = spot if i == n - 1 else price * math.exp(drift + w)
        d = broker.current_date - timedelta(days=int((n - 1 - i) * 1.4))
        bars.append(
            Bar(
                date=d.isoformat(),
                time_key=i,
                open=round(price, 2),
                high=round(max(price, close) * 1.002, 2),
                low=round(min(price, close) * 0.998, 2),
                close=round(close, 2),
                volume=50_000_000,
            )
        )
        price = close
    u.spot = round(spot, 2)
    u.base_iv_pct = iv_pct
    u.bars = bars
    broker._rebuild_chain_for(symbol)


def _set_low_hv_uptrend_bars(
    broker: MockBroker, symbol: str, spot: float, iv_pct: float, n: int = 65
) -> None:
    """Configure deterministic smooth uptrend bars with low HV (~7%) and spot > SMA(50)."""
    u = broker._underlyings[symbol]
    drift = 0.0016
    price = spot / math.exp(drift * (n - 1))
    bars: list[Bar] = []
    for i in range(n):
        wave = 0.002 * (1.0 if i % 2 == 0 else -1.0)
        close = spot if i == n - 1 else price * math.exp(drift + wave)
        d = broker.current_date - timedelta(days=int((n - 1 - i) * 1.4))
        bars.append(
            Bar(
                date=d.isoformat(),
                time_key=i,
                open=round(price, 2),
                high=round(max(price, close) * 1.002, 2),
                low=round(min(price, close) * 0.998, 2),
                close=round(close, 2),
                volume=50_000_000,
            )
        )
        price = close
    u.spot = round(spot, 2)
    u.base_iv_pct = iv_pct
    u.bars = bars
    broker._rebuild_chain_for(symbol)


class TestIndicators(unittest.TestCase):
    def test_rsi_and_return_accuracy_and_guards(self) -> None:
        up = [100.0 + i for i in range(20)]
        self.assertEqual(compute_rsi(up, 14), 100.0)
        self.assertAlmostEqual(compute_return_pct(up, 5), ((119.0 / 114.0) - 1.0) * 100.0, places=6)

        flat = [50.0] * 20
        self.assertEqual(compute_rsi(flat, 14), 50.0)
        self.assertEqual(compute_return_pct(flat, 5), 0.0)

        down = [200.0 - i * 2.0 for i in range(20)]
        self.assertAlmostEqual(compute_rsi(down, 14), 0.0, places=6)
        self.assertLess(compute_return_pct(down, 5), 0.0)

        # Classic alternating series sits near 50
        alt = [100.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(30)]
        rsi_alt = compute_rsi(alt, 14)
        self.assertGreater(rsi_alt, 40.0)
        self.assertLess(rsi_alt, 60.0)

        with self.assertRaises(ValueError):
            compute_rsi([1.0] * 14, 14)
        with self.assertRaises(ValueError):
            compute_return_pct([1.0] * 5, 5)
        with self.assertRaises(ValueError):
            compute_return_pct([1.0] * 5, 0)


class TestMarketRecommender(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = StrategyConfig()
        self.recommender = MarketRecommender(self.cfg)

    def test_decision_matrix_all_regimes(self) -> None:
        cases = [
            # (iv, hv, iv_rank, spot, sma50, rsi14, exp_vol, exp_trend, exp_strat, exp_alt)
            (
                28.0,
                18.0,
                65.0,
                600.0,
                580.0,
                55.0,
                VolatilityRegime.HIGH_IV,
                TrendRegime.BULLISH,
                "bull_put_credit_spread",
                "iron_condor",
            ),
            (
                28.0,
                18.0,
                65.0,
                560.0,
                580.0,
                42.0,
                VolatilityRegime.HIGH_IV,
                TrendRegime.BEARISH,
                "bear_call_credit_spread",
                "iron_condor",
            ),
            (
                28.0,
                18.0,
                65.0,
                600.0,
                580.0,
                74.0,
                VolatilityRegime.HIGH_IV,
                TrendRegime.OVERBOUGHT_BOUNCE,
                "bear_call_credit_spread",
                "iron_condor",
            ),
            (
                28.0,
                18.0,
                65.0,
                581.0,
                580.0,
                50.0,
                VolatilityRegime.HIGH_IV,
                TrendRegime.SIDEWAYS,
                "iron_condor",
                "bull_put_credit_spread",
            ),
            (
                28.0,
                18.0,
                65.0,
                540.0,
                580.0,
                24.0,
                VolatilityRegime.HIGH_IV,
                TrendRegime.OVERSOLD_DROP,
                "bull_put_credit_spread",
                "stand_aside",
            ),
            (
                12.0,
                18.0,
                15.0,
                600.0,
                580.0,
                58.0,
                VolatilityRegime.LOW_IV,
                TrendRegime.BULLISH,
                "bull_call_debit_spread",
                "stand_aside",
            ),
            (
                12.0,
                18.0,
                15.0,
                600.0,
                580.0,
                75.0,
                VolatilityRegime.LOW_IV,
                TrendRegime.OVERBOUGHT_BOUNCE,
                "bull_call_debit_spread",
                "bear_put_debit_spread",
            ),
            (
                12.0,
                18.0,
                15.0,
                560.0,
                580.0,
                40.0,
                VolatilityRegime.LOW_IV,
                TrendRegime.BEARISH,
                "bear_put_debit_spread",
                "stand_aside",
            ),
            (
                12.0,
                18.0,
                15.0,
                580.5,
                580.0,
                50.0,
                VolatilityRegime.LOW_IV,
                TrendRegime.SIDEWAYS,
                "stand_aside",
                "bull_call_debit_spread",
            ),
            (
                12.0,
                18.0,
                15.0,
                540.0,
                580.0,
                22.0,
                VolatilityRegime.LOW_IV,
                TrendRegime.OVERSOLD_DROP,
                "stand_aside",
                "bull_call_debit_spread",
            ),
            (
                18.0,
                18.5,
                35.0,
                600.0,
                580.0,
                58.0,
                VolatilityRegime.NORMAL_IV,
                TrendRegime.BULLISH,
                "bull_call_debit_spread",
                "bull_put_credit_spread",
            ),
            (
                18.0,
                18.5,
                35.0,
                560.0,
                580.0,
                42.0,
                VolatilityRegime.NORMAL_IV,
                TrendRegime.BEARISH,
                "bear_put_debit_spread",
                "bear_call_credit_spread",
            ),
            (
                18.0,
                18.5,
                35.0,
                580.0,
                580.0,
                50.0,
                VolatilityRegime.NORMAL_IV,
                TrendRegime.SIDEWAYS,
                "stand_aside",
                "iron_condor",
            ),
        ]
        for iv, hv, rank, spot, sma50, rsi14, exp_vol, exp_trend, exp_strat, exp_alt in cases:
            snap = self.recommender.build_snapshot(
                underlying="US.SPY",
                as_of_date="2026-10-01",
                spot=spot,
                sma_20=sma50,
                sma_50=sma50,
                rsi_14=rsi14,
                iv_pct=iv,
                hv_20_pct=hv,
                iv_rank_pct=rank,
            )
            rec = self.recommender.recommend_from_snapshot(snap)
            self.assertEqual(snap.volatility_regime, exp_vol)
            self.assertEqual(snap.trend_regime, exp_trend)
            self.assertEqual(rec.recommended_strategy, exp_strat)
            self.assertEqual(rec.alternative_strategy, exp_alt)
            if exp_vol == VolatilityRegime.LOW_IV:
                self.assertIn("bull_put_credit_spread", rec.avoid_strategies)
                self.assertIn("bear_call_credit_spread", rec.avoid_strategies)
                self.assertIn("iron_condor", rec.avoid_strategies)
            if exp_vol == VolatilityRegime.HIGH_IV:
                self.assertIn("bull_call_debit_spread", rec.avoid_strategies)
                self.assertIn("bear_put_debit_spread", rec.avoid_strategies)

    def test_dec2026_spy_snapshot_and_fomc_event_flag(self) -> None:
        rows = dec2026_us_market_snapshots()
        spy_row = next(r for r in rows if r["underlying"] == "US.SPY")
        snap = self.recommender.build_snapshot(**spy_row)
        rec = self.recommender.recommend_from_snapshot(snap)

        self.assertEqual(rec.recommended_strategy, "bull_call_debit_spread")
        self.assertEqual(rec.alternative_strategy, "bear_put_debit_spread")
        self.assertIn("bull_put_credit_spread", rec.avoid_strategies)
        self.assertIn("bear_call_credit_spread", rec.avoid_strategies)
        self.assertIn("iron_condor", rec.avoid_strategies)
        self.assertTrue(rec.suggested_params.get("event_in_window"))
        self.assertTrue(any(e.event_date == "2027-01-27" for e in snap.upcoming_events))
        self.assertLessEqual(rec.size_multiplier, 0.5)

        # High-IV credit spread inside FOMC window also caps size multiplier to 0.5
        hi_snap = self.recommender.build_snapshot(
            underlying="US.SPY",
            as_of_date="2026-12-24",
            spot=740.23,
            sma_50=710.0,
            iv_pct=28.0,
            hv_20_pct=18.0,
            iv_rank_pct=65.0,
        )
        hi_rec = self.recommender.recommend_from_snapshot(hi_snap)
        self.assertEqual(hi_rec.recommended_strategy, "bull_put_credit_spread")
        self.assertEqual(hi_rec.size_multiplier, 0.5)
        self.assertTrue(hi_rec.suggested_params.get("event_in_window"))


class TestDebitAndBearCallStrategies(unittest.TestCase):
    def _fetch_chain(self, broker: MockBroker, sym: str = "US.SPY"):
        u_snap = broker.get_snapshots([sym])[sym]
        bars = broker.get_daily_bars(sym, count=65)
        hv = compute_realized_hv([b.close for b in bars], window=20)
        exps = broker.get_option_expirations(sym)
        in_range = [e for e in exps if 30 <= e[1] <= 45]
        chain = broker.get_option_chain(
            sym, min(e[0] for e in in_range), max(e[0] for e in in_range)
        )
        snaps = broker.get_snapshots([c.code for c in chain])
        return u_snap, bars, exps, chain, snaps, hv

    def test_bull_call_debit_spread_tp_and_sl(self) -> None:
        settings = BotSettings(trading_env="MOCK")
        settings.execution.poll_interval_seconds = 0.0
        settings.execution.poll_attempts_per_step = 1
        strat = BullCallDebitSpreadStrategy(settings.strategy)
        risk = RiskGate("MOCK", settings.risk)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Take-profit path
            broker_tp = MockBroker(order_id_prefix="BCD-TP")
            broker_tp.set_iv_pct("US.SPY", 9.5)
            u_snap, bars, exps, chain, snaps, hv = self._fetch_chain(broker_tp)
            intents = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, chain, snaps, hv)
            self.assertEqual(len(intents), 1)
            intent = intents[0]
            self.assertLess(intent.expected_net_credit, 0.0)
            cash = broker_tp.get_account_cash()
            self.assertTrue(risk.evaluate(intent, cash, [], snaps, cash.net_asset).approved)

            ledger = TradeLedger(Path(tmpdir) / "bcd.db")
            executor = ExecutionManager(broker_tp, ledger, settings.execution)
            opened = executor.execute_intent(intent)
            self.assertEqual(opened.status, SpreadStatus.OPEN)
            self.assertLess(opened.entry_credit_per_spread, 0.0)

            # Protective BUY leg must be submitted first
            first_order = broker_tp.get_today_orders()[0]
            self.assertEqual(first_order.side, OrderSide.BUY)

            broker_tp.advance_market(days=12, spot_change_pct=0.055, iv_shift_pts=1.0)
            leg_snaps = broker_tp.get_snapshots(
                [leg["symbol"] for leg in json.loads(opened.legs_json)]
            )
            exits = strat.generate_exit_intents([opened], leg_snaps)
            self.assertEqual(len(exits), 1)
            closed_tp = executor.execute_intent(exits[0])
            self.assertEqual(closed_tp.status, SpreadStatus.CLOSED)
            self.assertGreater(closed_tp.realized_pnl, 0.0)

            # Stop-loss path
            broker_sl = MockBroker(order_id_prefix="BCD-SL")
            broker_sl.set_iv_pct("US.SPY", 9.5)
            u_snap, bars, exps, chain, snaps, hv = self._fetch_chain(broker_sl)
            intent_sl = strat.generate_entry_intents(
                "US.SPY", u_snap, bars, exps, chain, snaps, hv
            )[0]
            executor_sl = ExecutionManager(broker_sl, ledger, settings.execution)
            opened_sl = executor_sl.execute_intent(intent_sl)
            broker_sl.advance_market(days=5, spot_change_pct=-0.055, iv_shift_pts=-2.0)
            leg_snaps_sl = broker_sl.get_snapshots(
                [leg["symbol"] for leg in json.loads(opened_sl.legs_json)]
            )
            exits_sl = strat.generate_exit_intents([opened_sl], leg_snaps_sl)
            self.assertEqual(len(exits_sl), 1)
            closed_sl = executor_sl.execute_intent(exits_sl[0])
            self.assertEqual(closed_sl.status, SpreadStatus.CLOSED)
            self.assertLess(closed_sl.realized_pnl, 0.0)
            self.assertLessEqual(abs(closed_sl.realized_pnl), opened_sl.max_loss_per_spread + 1.0)
            ledger.close()

    def test_bear_put_debit_spread_entry_and_profit(self) -> None:
        settings = BotSettings(trading_env="MOCK")
        settings.execution.poll_interval_seconds = 0.0
        settings.execution.poll_attempts_per_step = 1
        broker = MockBroker(order_id_prefix="BPD")
        _set_downtrend_bars(broker, "US.SPY", spot=570.0, iv_pct=13.0, wave=0.012)
        u_snap, bars, exps, chain, snaps, hv = self._fetch_chain(broker)

        strat = BearPutDebitSpreadStrategy(settings.strategy)
        intents = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, chain, snaps, hv)
        self.assertEqual(len(intents), 1)
        intent = intents[0]
        self.assertLess(intent.expected_net_credit, 0.0)
        cash = broker.get_account_cash()
        self.assertTrue(
            RiskGate("MOCK", settings.risk)
            .evaluate(intent, cash, [], snaps, cash.net_asset)
            .approved
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = TradeLedger(Path(tmpdir) / "bpd.db")
            executor = ExecutionManager(broker, ledger, settings.execution)
            opened = executor.execute_intent(intent)
            self.assertEqual(opened.status, SpreadStatus.OPEN)

            broker.advance_market(days=10, spot_change_pct=-0.055, iv_shift_pts=2.0)
            leg_snaps = broker.get_snapshots(
                [leg["symbol"] for leg in json.loads(opened.legs_json)]
            )
            exits = strat.generate_exit_intents([opened], leg_snaps)
            self.assertEqual(len(exits), 1)
            closed = executor.execute_intent(exits[0])
            self.assertGreater(closed.realized_pnl, 0.0)
            ledger.close()

    def test_bear_call_credit_spread_high_iv_bearish(self) -> None:
        settings = BotSettings(trading_env="MOCK")
        settings.execution.poll_interval_seconds = 0.0
        settings.execution.poll_attempts_per_step = 1
        broker = MockBroker(order_id_prefix="BCC")
        _set_downtrend_bars(broker, "US.SPY", spot=570.0, iv_pct=22.0)
        u_snap, bars, exps, chain, snaps, hv = self._fetch_chain(broker)

        strat = BearCallCreditSpreadStrategy(settings.strategy)
        intents = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, chain, snaps, hv)
        self.assertEqual(len(intents), 1)
        intent = intents[0]
        self.assertGreater(intent.expected_net_credit, 0.0)
        cash = broker.get_account_cash()
        self.assertTrue(
            RiskGate("MOCK", settings.risk)
            .evaluate(intent, cash, [], snaps, cash.net_asset)
            .approved
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = TradeLedger(Path(tmpdir) / "bcc.db")
            executor = ExecutionManager(broker, ledger, settings.execution)
            opened = executor.execute_intent(intent)
            self.assertEqual(opened.status, SpreadStatus.OPEN)
            self.assertGreater(opened.entry_credit_per_spread, 0.0)

            broker.advance_market(days=18, spot_change_pct=-0.015, iv_shift_pts=-3.0)
            leg_snaps = broker.get_snapshots(
                [leg["symbol"] for leg in json.loads(opened.legs_json)]
            )
            exits = strat.generate_exit_intents([opened], leg_snaps)
            self.assertEqual(len(exits), 1)
            closed = executor.execute_intent(exits[0])
            self.assertGreater(closed.realized_pnl, 0.0)
            ledger.close()


class TestAutoEngineApiCli(unittest.TestCase):
    def test_engine_auto_mode_and_cross_regime_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "auto.db")
            settings = BotSettings(
                trading_env="MOCK",
                universe=["US.SPY"],
                active_strategy="auto",
                sqlite_path=db_path,
            )
            settings.execution.poll_interval_seconds = 0.0
            settings.execution.poll_attempts_per_step = 1

            broker = MockBroker(order_id_prefix="AUTO")
            broker.set_iv_pct("US.SPY", 9.0)
            engine = TradingBotEngine(settings=settings, broker=broker)

            c1 = engine.run_cycle(ignore_clock=True)
            self.assertEqual(c1["strategy"], "auto")
            self.assertEqual(len(c1["recommendations"]), 1)
            self.assertEqual(
                c1["recommendations"][0]["recommended_strategy"], "bull_call_debit_spread"
            )
            self.assertEqual(len(c1["entries_executed"]), 1)
            self.assertEqual(c1["entries_executed"][0]["strategy"], "bull_call_debit_spread")
            self.assertGreaterEqual(engine.ledger.get_summary()["recommendations_logged"], 1)

            # Shift IV high AND rally sharply; open debit spread must still exit using debit rules
            broker.advance_market(days=12, spot_change_pct=0.06, iv_shift_pts=14.0)
            c2 = engine.run_cycle(ignore_clock=True, allow_entry=False)
            self.assertEqual(len(c2["exits_executed"]), 1)
            self.assertEqual(c2["exits_executed"][0]["strategy"], "bull_call_debit_spread")
            self.assertGreater(c2["exits_executed"][0]["realized_pnl"], 0.0)
            self.assertIn("Debit take-profit hit", c2["exits_executed"][0]["reason"])

            # Verify FastAPI /recommendations route (cached and refresh) without httpx
            app = create_app(engine)
            routes = {r.path: r.endpoint for r in app.routes if isinstance(r, APIRoute)}
            self.assertIn("/recommendations", routes)
            cached = asyncio.run(routes["/recommendations"](limit=10, refresh=False))
            self.assertFalse(cached["refreshed"])
            self.assertGreaterEqual(cached["count"], 1)

            refreshed = asyncio.run(routes["/recommendations"](limit=10, refresh=True))
            self.assertTrue(refreshed["refreshed"])
            self.assertEqual(refreshed["count"], 1)
            engine.ledger.close()

    def test_cli_recommend_dec2026_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["recommend", "--preset", "dec2026", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(len(payload), 3)
        spy = next(item for item in payload if item["underlying"] == "US.SPY")
        self.assertEqual(spy["recommended_strategy"], "bull_call_debit_spread")
        self.assertEqual(spy["alternative_strategy"], "bear_put_debit_spread")
        self.assertIn("bull_put_credit_spread", spy["avoid_strategies"])
        self.assertTrue(spy["suggested_params"]["event_in_window"])


if __name__ == "__main__":
    unittest.main()
