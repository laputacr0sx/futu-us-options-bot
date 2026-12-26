"""Tests for Bull Put Credit Spread, Iron Condor, and ExecutionManager safety flows."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from futu_bot.broker.mock_broker import MockBroker
from futu_bot.config import ExecutionConfig, StrategyConfig
from futu_bot.execution.order_manager import ExecutionManager
from futu_bot.models import OrderSide, SpreadStatus
from futu_bot.pricing.black_scholes import compute_realized_hv
from futu_bot.storage.ledger import TradeLedger
from futu_bot.strategy.credit_spread import BullPutCreditSpreadStrategy
from futu_bot.strategy.iron_condor import IronCondorStrategy


class TestStrategyAndExecution(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.ledger = TradeLedger(self.db_path)
        self.exec_cfg = ExecutionConfig(
            max_reprice_steps=3,
            poll_interval_seconds=0.0,
            poll_attempts_per_step=1,
            max_slippage_pct=0.05,
        )

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def _get_entry_inputs(self, broker: MockBroker, sym: str = "US.SPY"):
        u_snap = broker.get_snapshots([sym])[sym]
        bars = broker.get_daily_bars(sym, count=65)
        hv = compute_realized_hv([b.close for b in bars], window=20)
        exps = broker.get_option_expirations(sym)
        chain = broker.get_option_chain(sym, exps[0][0], exps[-1][0])
        near = [
            c
            for c in chain
            if u_snap.last_price * 0.85 <= c.strike_price <= u_snap.last_price * 1.15
        ]
        snaps = broker.get_snapshots([c.code for c in near])
        return u_snap, bars, exps, near, snaps, hv

    def test_bull_put_entry_and_exits(self) -> None:
        broker = MockBroker(initial_cash=100_000.0)
        strat = BullPutCreditSpreadStrategy(StrategyConfig())
        u_snap, bars, exps, near, snaps, hv = self._get_entry_inputs(broker, "US.SPY")

        intents = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, near, snaps, hv)
        self.assertEqual(len(intents), 1)
        intent = intents[0]
        self.assertEqual(len(intent.legs), 2)
        self.assertTrue(intent.legs[0].is_protective)
        self.assertEqual(intent.legs[0].side, OrderSide.BUY)
        self.assertEqual(intent.legs[1].side, OrderSide.SELL)
        self.assertGreater(intent.expected_net_credit, 0.0)
        self.assertTrue(30 <= intent.dte <= 45)

        mgr = ExecutionManager(broker, self.ledger, self.exec_cfg, sleep_fn=lambda _s: None)
        opened = mgr.execute_intent(intent)
        self.assertIsNotNone(opened)
        assert opened is not None
        self.assertEqual(opened.status, SpreadStatus.OPEN)
        # Verify protective long leg was placed BEFORE short leg
        orders = broker.get_today_orders()
        self.assertEqual(orders[0].side, OrderSide.BUY)
        self.assertEqual(orders[1].side, OrderSide.SELL)
        # Verify clean startup reconciliation
        self.assertEqual(mgr.reconcile_positions(), [])

        # Test time exit (<= 7 DTE)
        broker.advance_market(days=31, spot_change_pct=0.0, iv_shift_pts=0.0)
        leg_syms = [leg["symbol"] for leg in json.loads(opened.legs_json)]
        exits = strat.generate_exit_intents([opened], broker.get_snapshots(leg_syms))
        self.assertEqual(len(exits), 1)
        # On close, BUY-to-cover short leg is ordered first
        close_res = mgr.execute_intent(exits[0])
        assert close_res is not None
        self.assertEqual(close_res.status, SpreadStatus.CLOSED)
        close_orders = broker.get_today_orders()[2:]
        self.assertEqual(close_orders[0].side, OrderSide.BUY)
        self.assertEqual(close_orders[1].side, OrderSide.SELL)

    def test_iron_condor_4_leg_entry_and_exit(self) -> None:
        broker = MockBroker(initial_cash=100_000.0)
        broker.set_spot_and_bars("US.QQQ", 510.0, flat_mode=True)
        broker.set_iv_pct("US.QQQ", 26.0)
        strat = IronCondorStrategy(StrategyConfig(iron_condor_min_credit_width_ratio=0.20))
        u_snap, bars, exps, near, snaps, hv = self._get_entry_inputs(broker, "US.QQQ")

        intents = strat.generate_entry_intents("US.QQQ", u_snap, bars, exps, near, snaps, hv)
        self.assertEqual(len(intents), 1)
        self.assertEqual(len(intents[0].legs), 4)
        buys = [leg for leg in intents[0].legs if leg.side == OrderSide.BUY]
        sells = [leg for leg in intents[0].legs if leg.side == OrderSide.SELL]
        self.assertEqual(len(buys), 2)
        self.assertEqual(len(sells), 2)

        mgr = ExecutionManager(broker, self.ledger, self.exec_cfg, sleep_fn=lambda _s: None)
        opened = mgr.execute_intent(intents[0])
        assert opened is not None
        self.assertEqual(opened.status, SpreadStatus.OPEN)
        # First 2 orders MUST be protective BUYs
        orders = broker.get_today_orders()
        self.assertEqual(
            [o.side for o in orders], [OrderSide.BUY, OrderSide.BUY, OrderSide.SELL, OrderSide.SELL]
        )

    def test_auto_unwind_when_short_leg_rejected(self) -> None:
        broker = MockBroker(initial_cash=100_000.0, fill_mode="reject_second_leg")
        strat = BullPutCreditSpreadStrategy(StrategyConfig())
        u_snap, bars, exps, near, snaps, hv = self._get_entry_inputs(broker, "US.SPY")
        intent = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, near, snaps, hv)[0]

        mgr = ExecutionManager(broker, self.ledger, self.exec_cfg, sleep_fn=lambda _s: None)
        res = mgr.execute_intent(intent)
        assert res is not None
        self.assertEqual(res.status, SpreadStatus.UNWOUND)
        # Protective long leg should have been unwound -> zero open positions
        self.assertEqual(broker.get_positions(), [])

    def test_repricing_loop_fills_after_modify(self) -> None:
        broker = MockBroker(
            initial_cash=100_000.0, fill_mode="require_reprice_steps", required_reprice_steps=2
        )
        strat = BullPutCreditSpreadStrategy(StrategyConfig())
        u_snap, bars, exps, near, snaps, hv = self._get_entry_inputs(broker, "US.SPY")
        intent = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, near, snaps, hv)[0]

        mgr = ExecutionManager(broker, self.ledger, self.exec_cfg, sleep_fn=lambda _s: None)
        res = mgr.execute_intent(intent)
        assert res is not None
        self.assertEqual(res.status, SpreadStatus.OPEN)
        self.assertEqual(len(mgr.reconcile_positions()), 0)

    def test_timeout_reconciliation_recovers_existing_order_without_double_submit(self) -> None:
        broker = MockBroker(initial_cash=100_000.0, fill_mode="instant_at_mid")
        strat = BullPutCreditSpreadStrategy(StrategyConfig())
        u_snap, bars, exps, near, snaps, hv = self._get_entry_inputs(broker, "US.SPY")
        intent = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, near, snaps, hv)[0]

        # Simulate timeout on the protective BUY leg where the server DID create & fill the order
        buy_sym = intent.legs[0].symbol
        broker.inject_timeout_once(buy_sym, create_order_on_server=True)

        mgr = ExecutionManager(broker, self.ledger, self.exec_cfg, sleep_fn=lambda _s: None)
        res = mgr.execute_intent(intent)
        assert res is not None
        self.assertEqual(res.status, SpreadStatus.OPEN)
        # Exactly 2 broker orders created (no duplicate submission on timeout!)
        self.assertEqual(len(broker.get_today_orders()), 2)

    def test_reconcile_detects_mismatch(self) -> None:
        broker = MockBroker(initial_cash=100_000.0)
        strat = BullPutCreditSpreadStrategy(StrategyConfig())
        u_snap, bars, exps, near, snaps, hv = self._get_entry_inputs(broker, "US.SPY")
        intent = strat.generate_entry_intents("US.SPY", u_snap, bars, exps, near, snaps, hv)[0]
        mgr = ExecutionManager(broker, self.ledger, self.exec_cfg, sleep_fn=lambda _s: None)
        mgr.execute_intent(intent)

        # Simulate external drift in broker positions
        broker._positions.clear()
        mismatches = mgr.reconcile_positions()
        self.assertEqual(len(mismatches), 2)


if __name__ == "__main__":
    unittest.main()
