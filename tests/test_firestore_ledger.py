"""Unit tests for FirestoreLedger backend and FastAPI root route."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any

from fastapi.routing import APIRoute

from futu_bot.analysis.recommender import MarketRecommender, dec2026_us_market_snapshots
from futu_bot.broker.mock_broker import MockBroker
from futu_bot.config import BotSettings, StrategyConfig
from futu_bot.engine import TradingBotEngine
from futu_bot.models import SpreadStatus, TrackedSpread
from futu_bot.server import create_app
from futu_bot.storage.firestore_ledger import FirestoreLedger


class _FakeDocSnap:
    def __init__(self, doc_id: str, data: dict[str, Any]) -> None:
        self.id = doc_id
        self._data = dict(data)

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)


class _FakeDocRef:
    def __init__(self, store: dict[str, dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self._doc_id = doc_id

    def set(self, payload: dict[str, Any], *, merge: bool = False) -> None:
        if merge and self._doc_id in self._store:
            self._store[self._doc_id].update(payload)
        else:
            self._store[self._doc_id] = dict(payload)


class _FakeQuery:
    def __init__(self, store: dict[str, dict[str, Any]], field: str, op: str, value: Any) -> None:
        self._store = store
        self._field = field
        self._op = op
        self._value = value

    def stream(self) -> list[_FakeDocSnap]:
        if self._op != "==":
            raise ValueError(f"Unsupported fake op: {self._op}")
        return [
            _FakeDocSnap(k, v) for k, v in self._store.items() if v.get(self._field) == self._value
        ]


class _FakeCollection:
    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._store, doc_id)

    def where(self, field: str, op: str, value: Any) -> _FakeQuery:
        return _FakeQuery(self._store, field, op, value)

    def stream(self) -> list[_FakeDocSnap]:
        return [_FakeDocSnap(k, v) for k, v in self._store.items()]


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection(self, name: str) -> _FakeCollection:
        store = self.collections.setdefault(name, {})
        return _FakeCollection(store)

    def close(self) -> None:
        return None


class TestFirestoreLedger(unittest.TestCase):
    def test_full_ledger_crud_and_summary(self) -> None:
        fake_client = _FakeFirestoreClient()
        ledger = FirestoreLedger(
            project_id="test-proj",
            database_id="futu-options-bot-db",
            client=fake_client,
        )

        sp = TrackedSpread(
            spread_id="sp-fs-001",
            strategy_name="bull_call_debit_spread",
            underlying="US.SPY",
            expiry_date="2027-02-03",
            status=SpreadStatus.OPEN,
            contracts=1,
            entry_credit_per_spread=-430.0,
            max_loss_per_spread=430.0,
            legs_json="[]",
        )
        ledger.save_spread(sp)
        self.assertEqual(len(ledger.get_open_spreads()), 1)

        ledger.update_spread_status(
            "sp-fs-001",
            SpreadStatus.CLOSED,
            closed_at="2027-01-10T15:00:00+00:00",
            realized_pnl=215.0,
            exit_reason="Debit take-profit hit",
        )
        self.assertEqual(len(ledger.get_open_spreads()), 0)
        self.assertEqual(ledger.list_spreads(limit=10)[0].realized_pnl, 215.0)

        ledger.record_order(
            order_id="ORD-1",
            spread_id="sp-fs-001",
            symbol="US.SPY270203C00590000",
            side="BUY",
            qty=1,
            limit_price=8.5,
            avg_fill_price=8.5,
            filled_qty=1,
            status="FILLED",
            slippage_vs_mid=0.0,
        )
        self.assertEqual(len(ledger.list_recent_orders(limit=10)), 1)

        ledger.record_equity_snapshot(
            trading_date="2026-12-28",
            net_asset=100_000.0,
            cash=100_000.0,
            market_value=0.0,
            unrealized_pnl=0.0,
            realized_pnl=0.0,
        )
        self.assertEqual(ledger.get_daily_start_nav("2026-12-28"), 100_000.0)

        ledger.record_risk_event(
            intent_id="int-1",
            underlying="US..SPX",
            action="OPEN_SPREAD",
            approved=False,
            reasons=["Blocked index"],
        )
        self.assertEqual(len(ledger.list_risk_events(limit=10)), 1)

        recommender = MarketRecommender(StrategyConfig())
        snap = recommender.build_snapshot(**dec2026_us_market_snapshots()[0])
        rec = recommender.recommend_from_snapshot(snap)
        ledger.record_recommendation(rec)
        self.assertEqual(len(ledger.list_recommendations(limit=10)), 1)

        summary = ledger.get_summary()
        self.assertEqual(summary["storage_backend"], "firestore")
        self.assertEqual(summary["database_id"], "futu-options-bot-db")
        self.assertEqual(summary["spreads_by_status"]["CLOSED"], 1)
        self.assertEqual(summary["total_realized_pnl"], 215.0)
        self.assertEqual(summary["orders_logged"], 1)
        self.assertEqual(summary["risk_rejections"], 1)
        self.assertEqual(summary["recommendations_logged"], 1)

        # Verify TradingBotEngine + FastAPI root route work cleanly with FirestoreLedger
        settings = BotSettings(
            trading_env="MOCK",
            universe=["US.SPY"],
            active_strategy="auto",
        )
        settings.execution.poll_interval_seconds = 0.0
        settings.execution.poll_attempts_per_step = 1
        engine = TradingBotEngine(settings=settings, broker=MockBroker(), ledger=ledger)
        app = create_app(engine)
        routes = {r.path: r.endpoint for r in app.routes if isinstance(r, APIRoute)}
        self.assertIn("/", routes)
        root_payload = asyncio.run(routes["/"]())
        self.assertEqual(root_payload["status"], "ok")
        self.assertIn("/recommendations", root_payload["endpoints"])


if __name__ == "__main__":
    unittest.main()
