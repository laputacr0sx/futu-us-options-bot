"""End-to-end tests for offline demo workflow and FastAPI observability routes (no httpx)."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from fastapi.routing import APIRoute

from futu_bot.cli import run_demo
from futu_bot.config import BotSettings
from futu_bot.engine import TradingBotEngine
from futu_bot.server import create_app


class TestDemoAndHealth(unittest.TestCase):
    def test_full_demo_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "demo.db")
            result = run_demo(db_path=db_path)

            self.assertEqual(len(result["scenario1_open"]["entries_executed"]), 1)
            self.assertEqual(len(result["scenario1_exit"]["exits_executed"]), 1)
            tp_pnl = result["scenario1_exit"]["exits_executed"][0]["realized_pnl"]
            self.assertGreater(tp_pnl, 0.0)

            self.assertEqual(len(result["scenario2_open"]["entries_executed"]), 1)
            self.assertEqual(len(result["scenario2_exit"]["exits_executed"]), 1)
            sl_pnl = result["scenario2_exit"]["exits_executed"][0]["realized_pnl"]
            self.assertLess(sl_pnl, 0.0)

            self.assertEqual(len(result["scenario4_open"]["entries_executed"]), 1)
            self.assertEqual(
                result["scenario4_open"]["entries_executed"][0]["strategy"],
                "bull_call_debit_spread",
            )
            self.assertEqual(len(result["scenario4_exit"]["exits_executed"]), 1)
            bcd_pnl = result["scenario4_exit"]["exits_executed"][0]["realized_pnl"]
            self.assertGreater(bcd_pnl, 0.0)

            self.assertFalse(result["risk_rejection"]["approved"])
            self.assertEqual(result["ledger_summary"]["spreads_by_status"].get("CLOSED"), 3)
            self.assertEqual(result["ledger_summary"]["orders_logged"], 12)
            self.assertGreaterEqual(result["ledger_summary"]["risk_rejections"], 1)

    def test_fastapi_routes_without_httpx(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "srv.db")
            settings = BotSettings(trading_env="MOCK", sqlite_path=db_path)
            engine = TradingBotEngine(settings=settings)
            app = create_app(engine)

            routes = {r.path: r.endpoint for r in app.routes if isinstance(r, APIRoute)}
            self.assertIn("/healthz", routes)
            self.assertIn("/status", routes)
            self.assertIn("/spreads", routes)
            self.assertIn("/orders", routes)
            self.assertIn("/risk-events", routes)

            hz = asyncio.run(routes["/healthz"]())
            self.assertEqual(hz["status"], "ok")
            self.assertEqual(hz["trading_env"], "MOCK")

            st = asyncio.run(routes["/status"]())
            self.assertEqual(st["status"], "ok")
            self.assertIn("ledger", st)

            sp = asyncio.run(routes["/spreads"](limit=10))
            self.assertEqual(sp["count"], 0)

            od = asyncio.run(routes["/orders"](limit=10))
            self.assertEqual(od["count"], 0)

            re = asyncio.run(routes["/risk-events"](limit=10))
            self.assertEqual(re["count"], 0)
            engine.ledger.close()


if __name__ == "__main__":
    unittest.main()
