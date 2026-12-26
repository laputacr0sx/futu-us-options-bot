"""FastAPI health and observability server for cloud container deployments."""

from __future__ import annotations

from fastapi import FastAPI, Query

from futu_bot.engine import TradingBotEngine


def create_app(engine: TradingBotEngine) -> FastAPI:
    app = FastAPI(
        title="Futu US Options Paper-Trading Bot",
        version="0.2.0",
        docs_url="/docs",
    )

    @app.get("/")
    async def root() -> dict:
        return {
            "service": "Futu US Options Paper-Trading Bot",
            "status": "ok",
            "trading_env": engine.settings.trading_env,
            "active_strategy": engine.settings.active_strategy,
            "universe": engine.settings.universe,
            "endpoints": [
                "/healthz",
                "/status",
                "/recommendations",
                "/recommendations?refresh=true",
                "/spreads",
                "/orders",
                "/risk-events",
                "/docs",
            ],
        }

    @app.get("/healthz")
    async def healthz() -> dict:
        return {
            "status": "ok",
            "trading_env": engine.settings.trading_env,
            "strategy": (
                "auto" if engine.settings.active_strategy == "auto" else engine.strategy.name
            ),
        }

    @app.get("/status")
    async def status() -> dict:
        return engine.get_status()

    @app.get("/spreads")
    async def spreads(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        items = [s.model_dump(mode="json") for s in engine.ledger.list_spreads(limit=limit)]
        return {"count": len(items), "spreads": items}

    @app.get("/orders")
    async def orders(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        items = engine.ledger.list_recent_orders(limit=limit)
        return {"count": len(items), "orders": items}

    @app.get("/risk-events")
    async def risk_events(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        items = engine.ledger.list_risk_events(limit=limit)
        return {"count": len(items), "risk_events": items}

    @app.get("/recommendations")
    async def recommendations(
        limit: int = Query(default=20, ge=1, le=200),
        refresh: bool = False,
    ) -> dict:
        if refresh:
            fresh = engine.analyze_market()
            items = [r.model_dump(mode="json") for r in fresh]
            return {"count": len(items), "refreshed": True, "recommendations": items}
        items = engine.ledger.list_recommendations(limit=limit)
        return {"count": len(items), "refreshed": False, "recommendations": items}

    return app
