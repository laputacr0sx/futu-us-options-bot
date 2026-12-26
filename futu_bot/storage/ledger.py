"""SQLite WAL-mode TradeLedger tracking spreads, orders, NAV snapshots, and risk rejections."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from futu_bot.models import SpreadStatus, StrategyRecommendation, TrackedSpread


class TradeLedger:
    """Thread-safe SQLite trade journal designed for single-container cloud bots."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spreads (
                    spread_id TEXT PRIMARY KEY,
                    strategy_name TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    expiry_date TEXT NOT NULL,
                    status TEXT NOT NULL,
                    contracts INTEGER NOT NULL,
                    entry_credit_per_spread REAL NOT NULL,
                    max_loss_per_spread REAL NOT NULL,
                    legs_json TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    realized_pnl REAL,
                    exit_reason TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    spread_id TEXT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    avg_fill_price REAL NOT NULL,
                    filled_qty INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    slippage_vs_mid REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    note TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    net_asset REAL NOT NULL,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    intent_id TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    action TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    reasons_json TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    recommended_strategy TEXT NOT NULL,
                    trend_regime TEXT NOT NULL,
                    volatility_regime TEXT NOT NULL,
                    iv_pct REAL NOT NULL,
                    hv_20_pct REAL NOT NULL,
                    iv_hv_ratio REAL NOT NULL,
                    confidence TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def save_spread(self, spread: TrackedSpread) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO spreads (
                    spread_id, strategy_name, underlying, expiry_date, status,
                    contracts, entry_credit_per_spread, max_loss_per_spread,
                    legs_json, opened_at, closed_at, realized_pnl, exit_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spread.spread_id,
                    spread.strategy_name,
                    spread.underlying,
                    spread.expiry_date,
                    spread.status.value,
                    spread.contracts,
                    spread.entry_credit_per_spread,
                    spread.max_loss_per_spread,
                    spread.legs_json,
                    spread.opened_at,
                    spread.closed_at,
                    spread.realized_pnl,
                    spread.exit_reason,
                ),
            )

    def update_spread_status(
        self,
        spread_id: str,
        status: SpreadStatus,
        *,
        legs_json: str | None = None,
        entry_credit_per_spread: float | None = None,
        closed_at: str | None = None,
        realized_pnl: float | None = None,
        exit_reason: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE spreads
                SET status = ?,
                    legs_json = COALESCE(?, legs_json),
                    entry_credit_per_spread = COALESCE(?, entry_credit_per_spread),
                    closed_at = COALESCE(?, closed_at),
                    realized_pnl = COALESCE(?, realized_pnl),
                    exit_reason = COALESCE(?, exit_reason)
                WHERE spread_id = ?
                """,
                (
                    status.value,
                    legs_json,
                    entry_credit_per_spread,
                    closed_at,
                    realized_pnl,
                    exit_reason,
                    spread_id,
                ),
            )

    def get_open_spreads(self) -> list[TrackedSpread]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM spreads WHERE status = ? ORDER BY opened_at ASC",
                (SpreadStatus.OPEN.value,),
            ).fetchall()
        return [self._row_to_spread(r) for r in rows]

    def list_spreads(self, limit: int = 50) -> list[TrackedSpread]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM spreads ORDER BY opened_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_spread(r) for r in rows]

    @staticmethod
    def _row_to_spread(r: sqlite3.Row) -> TrackedSpread:
        return TrackedSpread(
            spread_id=r["spread_id"],
            strategy_name=r["strategy_name"],
            underlying=r["underlying"],
            expiry_date=r["expiry_date"],
            status=SpreadStatus(r["status"]),
            contracts=r["contracts"],
            entry_credit_per_spread=r["entry_credit_per_spread"],
            max_loss_per_spread=r["max_loss_per_spread"],
            legs_json=r["legs_json"],
            opened_at=r["opened_at"],
            closed_at=r["closed_at"],
            realized_pnl=r["realized_pnl"],
            exit_reason=r["exit_reason"],
        )

    def record_order(
        self,
        *,
        order_id: str,
        spread_id: str | None,
        symbol: str,
        side: str,
        qty: int,
        limit_price: float,
        avg_fill_price: float,
        filled_qty: int,
        status: str,
        slippage_vs_mid: float,
        note: str = "",
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO orders (
                    order_id, spread_id, symbol, side, qty, limit_price,
                    avg_fill_price, filled_qty, status, slippage_vs_mid,
                    created_at, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    spread_id,
                    symbol,
                    side,
                    qty,
                    limit_price,
                    avg_fill_price,
                    filled_qty,
                    status,
                    slippage_vs_mid,
                    now,
                    note,
                ),
            )

    def list_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_equity_snapshot(
        self,
        *,
        trading_date: str,
        net_asset: float,
        cash: float,
        market_value: float,
        unrealized_pnl: float,
        realized_pnl: float,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO equity_snapshots (
                    recorded_at, trading_date, net_asset, cash,
                    market_value, unrealized_pnl, realized_pnl
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now, trading_date, net_asset, cash, market_value, unrealized_pnl, realized_pnl),
            )

    def get_daily_start_nav(self, trading_date: str) -> float | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT net_asset FROM equity_snapshots
                WHERE trading_date = ?
                ORDER BY id ASC LIMIT 1
                """,
                (trading_date,),
            ).fetchone()
        return float(row["net_asset"]) if row is not None else None

    def record_risk_event(
        self,
        *,
        intent_id: str,
        underlying: str,
        action: str,
        approved: bool,
        reasons: list[str],
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO risk_events (
                    recorded_at, intent_id, underlying, action, approved, reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, intent_id, underlying, action, 1 if approved else 0, json.dumps(reasons)),
            )

    def list_risk_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM risk_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["approved"] = bool(item["approved"])
            item["reasons"] = json.loads(item.pop("reasons_json"))
            out.append(item)
        return out

    def record_recommendation(self, rec: StrategyRecommendation) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO recommendations (
                    recorded_at, underlying, as_of_date, recommended_strategy,
                    trend_regime, volatility_regime, iv_pct, hv_20_pct,
                    iv_hv_ratio, confidence, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    rec.underlying,
                    rec.as_of_date,
                    rec.recommended_strategy,
                    rec.regime.trend_regime.value,
                    rec.regime.volatility_regime.value,
                    rec.regime.iv_pct,
                    rec.regime.hv_20_pct,
                    rec.regime.iv_hv_ratio,
                    rec.confidence,
                    rec.model_dump_json(),
                ),
            )

    def list_recommendations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recommendations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = json.loads(r["payload_json"])
            item["id"] = r["id"]
            item["recorded_at"] = r["recorded_at"]
            out.append(item)
        return out

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            counts = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt, COALESCE(SUM(realized_pnl), 0.0) AS pnl "
                "FROM spreads GROUP BY status"
            ).fetchall()
            order_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM orders").fetchone()["cnt"]
            risk_reject_cnt = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM risk_events WHERE approved = 0"
            ).fetchone()["cnt"]
            rec_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM recommendations").fetchone()[
                "cnt"
            ]
            latest_eq = self._conn.execute(
                "SELECT * FROM equity_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()

        by_status = {r["status"]: r["cnt"] for r in counts}
        total_realized = sum(float(r["pnl"]) for r in counts)
        return {
            "spreads_by_status": by_status,
            "total_realized_pnl": round(total_realized, 2),
            "orders_logged": int(order_cnt),
            "risk_rejections": int(risk_reject_cnt),
            "recommendations_logged": int(rec_cnt),
            "latest_equity": dict(latest_eq) if latest_eq is not None else None,
        }
