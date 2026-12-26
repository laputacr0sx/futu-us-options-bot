"""Command-line interface for demo, run-once, daemon run, OAuth PKCE init, and key generation."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
import uuid
from pathlib import Path

import uvicorn

from futu_bot.analysis.recommender import MarketRecommender, dec2026_us_market_snapshots
from futu_bot.broker.auth import build_pkce_auth_url, generate_ed25519_keypair
from futu_bot.broker.mock_broker import MockBroker
from futu_bot.config import BotSettings, load_settings
from futu_bot.engine import TradingBotEngine
from futu_bot.models import OptionType, OrderLeg, OrderSide, StrategyRecommendation, TradeIntent
from futu_bot.server import create_app

logger = logging.getLogger(__name__)

STRATEGY_CHOICES = (
    "auto",
    "bull_put_credit_spread",
    "bear_call_credit_spread",
    "iron_condor",
    "bull_call_debit_spread",
    "bear_put_debit_spread",
)


def _format_recommendation(rec: StrategyRecommendation) -> str:
    reg = rec.regime
    rsi_str = f"{reg.rsi_14:.1f}" if reg.rsi_14 is not None else "n/a"
    rank_str = f"{reg.iv_rank_pct:.0f}%" if reg.iv_rank_pct is not None else "n/a"
    vix_str = f"{reg.vix_level:.2f}" if reg.vix_level is not None else "n/a"
    lines = [
        f"\n[{rec.underlying}] as of {rec.as_of_date} (source: {reg.source})",
        (
            f"  Spot: ${reg.spot:.2f} | IV: {reg.iv_pct:.1f}% (rank {rank_str}) | "
            f"HV20: {reg.hv_20_pct:.1f}% | IV/HV: {reg.iv_hv_ratio:.2f} | "
            f"VIX: {vix_str} | RSI14: {rsi_str}"
        ),
        f"  Regime: {reg.volatility_regime.value} + {reg.trend_regime.value}",
        (
            f"  Recommended: {rec.recommended_strategy} "
            f"(confidence: {rec.confidence}, size: {rec.size_multiplier:.2f}x, "
            f"DTE: {rec.target_dte_min}-{rec.target_dte_max})"
        ),
    ]
    if rec.alternative_strategy:
        lines.append(f"  Alternative: {rec.alternative_strategy}")
    if rec.avoid_strategies:
        lines.append(f"  Avoid: {', '.join(rec.avoid_strategies)}")
    if reg.upcoming_events:
        ev_list = ", ".join(f"{e.event_date} {e.name}" for e in reg.upcoming_events)
        lines.append(f"  Upcoming Events: {ev_list}")
    lines.extend(f"    - {note}" for note in rec.rationale)
    return "\n".join(lines)


def run_recommend(
    *,
    settings: BotSettings,
    preset: str = "mock",
    symbols: list[str] | None = None,
    as_json: bool = False,
) -> list[StrategyRecommendation]:
    """Generate market regime analysis & strategy recommendations from preset or broker."""
    recommender = MarketRecommender(settings.strategy)
    recs: list[StrategyRecommendation] = []

    if preset == "dec2026":
        target_set = {s.upper() for s in symbols} if symbols else None
        for row in dec2026_us_market_snapshots():
            if target_set and row["underlying"] not in target_set:
                continue
            snap = recommender.build_snapshot(**row)
            recs.append(recommender.recommend_from_snapshot(snap))
    else:
        engine = TradingBotEngine(settings=settings)
        recs = engine.analyze_market(symbols=symbols)
        engine.ledger.close()

    if as_json:
        print(json.dumps([r.model_dump(mode="json") for r in recs], indent=2))
    else:
        print(f"=== US Options Strategy Recommendations (preset={preset}) ===")
        for r in recs:
            print(_format_recommendation(r))
    return recs


def run_demo(db_path: str | None = None) -> dict:
    """Run an end-to-end offline simulation across TP, SL, Risk Gate, and Auto-Router scenarios."""
    from futu_bot.storage.ledger import TradeLedger

    target_db = Path(db_path or "data/demo_ledger.db")
    if target_db.exists():
        target_db.unlink()

    settings = BotSettings(
        trading_env="MOCK",
        universe=["US.SPY"],
        active_strategy="bull_put_credit_spread",
        sqlite_path=str(target_db),
    )
    settings.execution.poll_interval_seconds = 0.0
    settings.execution.poll_attempts_per_step = 1

    broker = MockBroker(
        initial_cash=100_000.0,
        rate=settings.risk_free_rate,
        order_id_prefix="DEMO-TP",
    )
    ledger = TradeLedger(target_db)
    engine = TradingBotEngine(settings=settings, broker=broker, ledger=ledger)

    print("=== Futu WebAPI US Options Paper-Trading Bot — Offline Demo ===")
    print(
        f"Environment lock: {settings.trading_env} | "
        f"Strategy: {settings.active_strategy} | Universe: {settings.universe}"
    )

    # 1. Startup reconciliation
    recon = engine.startup_reconcile()
    print(
        f"\n[Startup] Broker health: {recon['broker_health']} | "
        f"Mismatches: {len(recon['mismatches'])}"
    )

    # 2. Scenario 1: Open SPY Bull Put Spread -> 18 days Theta decay -> 50% Take-Profit exit
    print("\n--- Scenario 1: Entry + 18 Days Theta Decay -> Automatic 50% Take-Profit ---")
    c1 = engine.run_cycle(ignore_clock=True)
    for e in c1["entries_executed"]:
        print(
            f"  OPENED {e['spread_id']} ({e['underlying']} exp {e['expiry_date']}) | "
            f"Credit: ${e['entry_credit']:.2f} | Max Loss: ${e['max_loss']:.2f}"
        )

    broker.advance_market(days=18, spot_change_pct=0.008, iv_shift_pts=-2.5)
    c2 = engine.run_cycle(ignore_clock=True, allow_entry=False)
    for x in c2["exits_executed"]:
        print(f"  CLOSED {x['spread_id']} | P/L: ${x['realized_pnl']:+.2f} | {x['reason']}")

    # 3. Scenario 2: Re-enter fresh SPY Bull Put -> Sharp pullback -> 2x Stop-Loss exit
    print("\n--- Scenario 2: Sharp Pullback Stress Test -> Automatic 2x Stop-Loss ---")
    broker_sl = MockBroker(
        initial_cash=100_000.0,
        rate=settings.risk_free_rate,
        order_id_prefix="DEMO-SL",
    )
    engine_sl = TradingBotEngine(settings=settings, broker=broker_sl, ledger=ledger)
    c3 = engine_sl.run_cycle(ignore_clock=True)
    for e in c3["entries_executed"]:
        print(
            f"  OPENED {e['spread_id']} ({e['underlying']} exp {e['expiry_date']}) | "
            f"Credit: ${e['entry_credit']:.2f} | Max Loss: ${e['max_loss']:.2f}"
        )

    broker_sl.advance_market(days=2, spot_change_pct=-0.042, iv_shift_pts=6.0)
    c4 = engine_sl.run_cycle(ignore_clock=True, allow_entry=False)
    for x in c4["exits_executed"]:
        print(f"  CLOSED {x['spread_id']} | P/L: ${x['realized_pnl']:+.2f} | {x['reason']}")

    # 4. Scenario 3: Risk Gate Rejection (naked short & unsupported SPX index option)
    print("\n--- Scenario 3: Pre-Trade Risk Gate Guardrails ---")
    cash = broker.get_account_cash()
    naked_intent = TradeIntent(
        intent_id=f"test-naked-{uuid.uuid4().hex[:6]}",
        action="OPEN_SPREAD",
        strategy_name="naked_short_test",
        underlying="US..SPX",
        expiry_date="2027-02-05",
        legs=[
            OrderLeg(
                symbol="US.SPY270205P00575000",
                option_type=OptionType.PUT,
                strike=575.0,
                expiry_date="2027-02-05",
                side=OrderSide.SELL,
                qty=1,
                expected_mid=4.0,
                bid=3.9,
                ask=4.1,
                delta=-0.22,
                open_interest=5000,
                is_protective=False,
            )
        ],
        contracts=1,
        expected_net_credit=4.0,
        max_loss_per_spread=57500.0,
        total_max_loss=57500.0,
        dte=35,
        reason="Intentional unsafe test intent",
    )
    decision = engine.risk_gate.evaluate(naked_intent, cash, [], {}, cash.net_asset)
    ledger.record_risk_event(
        intent_id=naked_intent.intent_id,
        underlying=naked_intent.underlying,
        action=naked_intent.action,
        approved=decision.approved,
        reasons=decision.reasons,
    )
    print(f"  Approved: {decision.approved}")
    for r in decision.reasons:
        print(f"    - REJECTED: {r}")

    # 5. Scenario 4: Auto-Router in Low-IV Uptrend -> Bull Call Debit Spread -> Rally TP
    print("\n--- Scenario 4: Auto-Router (Low-IV Uptrend -> Bull Call Debit Spread -> TP) ---")
    auto_settings = BotSettings(
        trading_env="MOCK",
        universe=["US.SPY"],
        active_strategy="auto",
        sqlite_path=str(target_db),
    )
    auto_settings.execution.poll_interval_seconds = 0.0
    auto_settings.execution.poll_attempts_per_step = 1
    broker_auto = MockBroker(
        initial_cash=100_000.0,
        rate=auto_settings.risk_free_rate,
        order_id_prefix="DEMO-AUTO",
    )
    broker_auto.set_iv_pct("US.SPY", 9.0)
    engine_auto = TradingBotEngine(settings=auto_settings, broker=broker_auto, ledger=ledger)
    c5 = engine_auto.run_cycle(ignore_clock=True)
    for rec in c5["recommendations"]:
        print(
            f"  RECOMMENDED {rec['underlying']}: {rec['recommended_strategy']} "
            f"({rec['volatility_regime']} + {rec['trend_regime']}, IV/HV={rec['iv_hv_ratio']:.2f})"
        )
    for e in c5["entries_executed"]:
        print(
            f"  OPENED {e['spread_id']} [{e['strategy']}] "
            f"({e['underlying']} exp {e['expiry_date']}) | "
            f"Net Cash: ${e['entry_credit']:+.2f} | Max Loss: ${e['max_loss']:.2f}"
        )

    broker_auto.advance_market(days=12, spot_change_pct=0.055, iv_shift_pts=1.0)
    c6 = engine_auto.run_cycle(ignore_clock=True, allow_entry=False)
    for x in c6["exits_executed"]:
        print(
            f"  CLOSED {x['spread_id']} [{x['strategy']}] | "
            f"P/L: ${x['realized_pnl']:+.2f} | {x['reason']}"
        )

    summary = ledger.get_summary()
    print("\n--- SQLite Trade Ledger Summary ---")
    print(json.dumps(summary, indent=2))
    ledger.close()

    return {
        "scenario1_open": c1,
        "scenario1_exit": c2,
        "scenario2_open": c3,
        "scenario2_exit": c4,
        "scenario4_open": c5,
        "scenario4_exit": c6,
        "risk_rejection": decision.model_dump(),
        "ledger_summary": summary,
    }


def _cmd_run(settings: BotSettings) -> None:
    engine = TradingBotEngine(settings=settings)
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame) -> None:
        logger.info("Received signal %s; shutting down gracefully...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    app = create_app(engine)
    bind_host = "0.0.0.0"  # noqa: S104 - container health server must listen on all interfaces
    uv_config = uvicorn.Config(app, host=bind_host, port=settings.http_port, log_level="info")
    server = uvicorn.Server(uv_config)
    http_thread = threading.Thread(target=server.run, daemon=True)
    http_thread.start()
    logger.info("Health server listening on %s:%d/healthz", bind_host, settings.http_port)

    try:
        recon = engine.startup_reconcile()
        logger.info("Startup reconciliation complete: %s", json.dumps(recon))
        if settings.trading_env == "MOCK":
            # Seed an initial analysis + paper cycle so /recommendations and /status are populated
            seed_res = engine.run_cycle(ignore_clock=True)
            logger.info("Initial MOCK cycle complete: %s", json.dumps(seed_res))
        while not stop_event.is_set():
            try:
                res = engine.run_cycle()
                logger.info("Cycle complete: %s", json.dumps(res))
                engine.last_error = None
            except Exception as exc:  # pragma: no cover - daemon safety net
                engine.last_error = str(exc)
                logger.exception("Cycle error: %s", exc)
            stop_event.wait(timeout=settings.poll_interval_seconds)
    finally:
        server.should_exit = True
        http_thread.join(timeout=5.0)
        engine.ledger.close()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Futu WebAPI US Options Paper-Trading Bot")
    parser.add_argument("--config", default=None, help="Path to JSON settings file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline Black-Scholes demo scenarios")
    p_demo.add_argument("--db-path", default="data/demo_ledger.db")

    p_rec = sub.add_parser("recommend", help="Analyze market regime and recommend strategies")
    p_rec.add_argument("--preset", choices=("mock", "dec2026"), default="mock")
    p_rec.add_argument("--symbols", nargs="*", default=None)
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    p_once = sub.add_parser("run-once", help="Run a single scan/manage cycle")
    p_once.add_argument("--ignore-clock", action="store_true")
    p_once.add_argument("--strategy", choices=STRATEGY_CHOICES, default=None)

    sub.add_parser("run", help="Run health server + scheduler daemon")

    p_oauth = sub.add_parser("oauth-init", help="Generate Futu OAuth 2.1 + PKCE authorization URL")
    p_oauth.add_argument("--client-id", required=True)
    p_oauth.add_argument("--redirect-uri", default="http://localhost:60355/callback")
    p_oauth.add_argument("--api-host", default="https://webapi.futunn.com")

    p_key = sub.add_parser("gen-key", help="Generate Ed25519 keypair for Futu AppKey signing")
    p_key.add_argument("--out-dir", default="secrets")

    args = parser.parse_args(argv)

    if args.command == "demo":
        run_demo(db_path=args.db_path)
        return 0

    if args.command == "oauth-init":
        info = build_pkce_auth_url(args.client_id, args.redirect_uri, args.api_host)
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "gen-key":
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        priv_pem, pub_pem = generate_ed25519_keypair()
        priv_path = out / "futu_private_key.pem"
        pub_path = out / "futu_public_key.pem"
        priv_path.write_bytes(priv_pem)
        priv_path.chmod(0o600)
        pub_path.write_bytes(pub_pem)
        print(
            "Generated Ed25519 keypair:\n"
            f"  Private (keep secret!): {priv_path}\n"
            f"  Public (upload to Futu Dashboard): {pub_path}"
        )
        return 0

    settings = load_settings(args.config)

    if args.command == "recommend":
        run_recommend(
            settings=settings,
            preset=args.preset,
            symbols=args.symbols,
            as_json=args.as_json,
        )
        return 0

    if args.command == "run-once":
        if args.strategy is not None:
            settings.active_strategy = args.strategy
        engine = TradingBotEngine(settings=settings)
        engine.startup_reconcile()
        res = engine.run_cycle(ignore_clock=args.ignore_clock)
        print(json.dumps(res, indent=2))
        engine.ledger.close()
        return 0

    if args.command == "run":
        _cmd_run(settings)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
