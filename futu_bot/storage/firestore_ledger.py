"""Firestore Enterprise TradeLedger backend for serverless Cloud Run deployments."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from futu_bot.models import SpreadStatus, StrategyRecommendation, TrackedSpread


class FirestoreLedger:
    """TradeLedger-compatible persistence backed by a named Firestore Enterprise database.

    Uses the server-side ``google-cloud-firestore`` SDK (Application Default Credentials
    on Cloud Run). All 5 collections are server-owned and locked against direct client
    writes in ``firestore.rules``.
    """

    COL_SPREADS = "spreads"
    COL_ORDERS = "orders"
    COL_EQUITY = "equity_snapshots"
    COL_RISK = "risk_events"
    COL_RECOMMENDATIONS = "recommendations"

    def __init__(
        self,
        project_id: str,
        database_id: str,
        client: Any | None = None,
    ) -> None:
        self.project_id = project_id
        self.database_id = database_id
        if client is not None:
            self._client = client
        else:
            from google.cloud import firestore

            self._client = firestore.Client(project=project_id, database=database_id)

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    @staticmethod
    def _doc_to_spread(data: dict[str, Any]) -> TrackedSpread:
        return TrackedSpread(
            spread_id=str(data["spread_id"]),
            strategy_name=str(data["strategy_name"]),
            underlying=str(data["underlying"]),
            expiry_date=str(data["expiry_date"]),
            status=SpreadStatus(str(data["status"])),
            contracts=int(data["contracts"]),
            entry_credit_per_spread=float(data["entry_credit_per_spread"]),
            max_loss_per_spread=float(data["max_loss_per_spread"]),
            legs_json=str(data["legs_json"]),
            opened_at=str(data["opened_at"]),
            closed_at=data.get("closed_at"),
            realized_pnl=(
                float(data["realized_pnl"]) if data.get("realized_pnl") is not None else None
            ),
            exit_reason=data.get("exit_reason"),
        )

    def save_spread(self, spread: TrackedSpread) -> None:
        payload = {
            "spread_id": spread.spread_id,
            "strategy_name": spread.strategy_name,
            "underlying": spread.underlying,
            "expiry_date": spread.expiry_date,
            "status": spread.status.value,
            "contracts": spread.contracts,
            "entry_credit_per_spread": spread.entry_credit_per_spread,
            "max_loss_per_spread": spread.max_loss_per_spread,
            "legs_json": spread.legs_json,
            "opened_at": spread.opened_at,
            "closed_at": spread.closed_at,
            "realized_pnl": spread.realized_pnl,
            "exit_reason": spread.exit_reason,
        }
        self._client.collection(self.COL_SPREADS).document(spread.spread_id).set(payload)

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
        updates: dict[str, Any] = {"status": status.value}
        if legs_json is not None:
            updates["legs_json"] = legs_json
        if entry_credit_per_spread is not None:
            updates["entry_credit_per_spread"] = entry_credit_per_spread
        if closed_at is not None:
            updates["closed_at"] = closed_at
        if realized_pnl is not None:
            updates["realized_pnl"] = realized_pnl
        if exit_reason is not None:
            updates["exit_reason"] = exit_reason
        self._client.collection(self.COL_SPREADS).document(spread_id).set(updates, merge=True)

    def get_open_spreads(self) -> list[TrackedSpread]:
        docs = (
            self._client.collection(self.COL_SPREADS)
            .where("status", "==", SpreadStatus.OPEN.value)
            .stream()
        )
        spreads = [self._doc_to_spread(doc.to_dict()) for doc in docs]
        spreads.sort(key=lambda sp: sp.opened_at)
        return spreads

    def list_spreads(self, limit: int = 50) -> list[TrackedSpread]:
        docs = self._client.collection(self.COL_SPREADS).stream()
        spreads = [self._doc_to_spread(doc.to_dict()) for doc in docs]
        spreads.sort(key=lambda sp: sp.opened_at, reverse=True)
        return spreads[:limit]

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
        payload = {
            "order_id": order_id,
            "spread_id": spread_id,
            "symbol": symbol,
            "side": side,
            "qty": int(qty),
            "limit_price": float(limit_price),
            "avg_fill_price": float(avg_fill_price),
            "filled_qty": int(filled_qty),
            "status": status,
            "slippage_vs_mid": float(slippage_vs_mid),
            "created_at": now,
            "note": note,
        }
        self._client.collection(self.COL_ORDERS).document(order_id).set(payload)

    def list_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        docs = self._client.collection(self.COL_ORDERS).stream()
        items = [doc.to_dict() for doc in docs]
        items.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
        return items[:limit]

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
        doc_id = f"{trading_date}-{uuid.uuid4().hex[:10]}"
        payload = {
            "id": doc_id,
            "recorded_at": now,
            "trading_date": trading_date,
            "net_asset": float(net_asset),
            "cash": float(cash),
            "market_value": float(market_value),
            "unrealized_pnl": float(unrealized_pnl),
            "realized_pnl": float(realized_pnl),
        }
        self._client.collection(self.COL_EQUITY).document(doc_id).set(payload)

    def get_daily_start_nav(self, trading_date: str) -> float | None:
        docs = (
            self._client.collection(self.COL_EQUITY)
            .where("trading_date", "==", trading_date)
            .stream()
        )
        rows = [doc.to_dict() for doc in docs]
        if not rows:
            return None
        rows.sort(key=lambda item: str(item.get("recorded_at", "")))
        return float(rows[0]["net_asset"])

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
        doc_id = f"risk-{uuid.uuid4().hex[:12]}"
        payload = {
            "id": doc_id,
            "recorded_at": now,
            "intent_id": intent_id,
            "underlying": underlying,
            "action": action,
            "approved": bool(approved),
            "reasons": list(reasons),
        }
        self._client.collection(self.COL_RISK).document(doc_id).set(payload)

    def list_risk_events(self, limit: int = 50) -> list[dict[str, Any]]:
        docs = self._client.collection(self.COL_RISK).stream()
        items = [doc.to_dict() for doc in docs]
        items.sort(key=lambda item: str(item.get("recorded_at", "")), reverse=True)
        return items[:limit]

    def record_recommendation(self, rec: StrategyRecommendation) -> None:
        now = datetime.now(UTC).isoformat()
        doc_id = f"rec-{uuid.uuid4().hex[:12]}"
        payload = {
            "id": doc_id,
            "recorded_at": now,
            "underlying": rec.underlying,
            "as_of_date": rec.as_of_date,
            "recommended_strategy": rec.recommended_strategy,
            "trend_regime": rec.regime.trend_regime.value,
            "volatility_regime": rec.regime.volatility_regime.value,
            "iv_pct": rec.regime.iv_pct,
            "hv_20_pct": rec.regime.hv_20_pct,
            "iv_hv_ratio": rec.regime.iv_hv_ratio,
            "confidence": rec.confidence,
            "payload_json": rec.model_dump_json(),
        }
        self._client.collection(self.COL_RECOMMENDATIONS).document(doc_id).set(payload)

    def list_recommendations(self, limit: int = 50) -> list[dict[str, Any]]:
        docs = self._client.collection(self.COL_RECOMMENDATIONS).stream()
        rows = [doc.to_dict() for doc in docs]
        rows.sort(key=lambda item: str(item.get("recorded_at", "")), reverse=True)
        out: list[dict[str, Any]] = []
        for row in rows[:limit]:
            item = json.loads(str(row["payload_json"]))
            item["id"] = row.get("id")
            item["recorded_at"] = row.get("recorded_at")
            out.append(item)
        return out

    def get_summary(self) -> dict[str, Any]:
        spreads = [doc.to_dict() for doc in self._client.collection(self.COL_SPREADS).stream()]
        by_status: dict[str, int] = {}
        total_realized = 0.0
        for sp in spreads:
            st = str(sp.get("status", "UNKNOWN"))
            by_status[st] = by_status.get(st, 0) + 1
            if sp.get("realized_pnl") is not None:
                total_realized += float(sp["realized_pnl"])

        orders_cnt = sum(1 for _ in self._client.collection(self.COL_ORDERS).stream())
        risk_reject_cnt = sum(
            1
            for doc in self._client.collection(self.COL_RISK).stream()
            if not bool(doc.to_dict().get("approved", True))
        )
        rec_cnt = sum(1 for _ in self._client.collection(self.COL_RECOMMENDATIONS).stream())

        eq_rows = [doc.to_dict() for doc in self._client.collection(self.COL_EQUITY).stream()]
        eq_rows.sort(key=lambda item: str(item.get("recorded_at", "")), reverse=True)
        latest_eq = eq_rows[0] if eq_rows else None

        return {
            "storage_backend": "firestore",
            "database_id": self.database_id,
            "spreads_by_status": by_status,
            "total_realized_pnl": round(total_realized, 2),
            "orders_logged": orders_cnt,
            "risk_rejections": risk_reject_cnt,
            "recommendations_logged": rec_cnt,
            "latest_equity": latest_eq,
        }
