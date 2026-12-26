"""Unit tests for pre-trade RiskGate guardrails."""

from __future__ import annotations

import unittest

from futu_bot.config import RiskConfig
from futu_bot.models import (
    AccountCash,
    OptionType,
    OrderLeg,
    OrderSide,
    QuoteSnapshot,
    SpreadStatus,
    TrackedSpread,
    TradeIntent,
)
from futu_bot.risk.risk_gate import RiskGate


def _make_cash(net_asset: float = 100_000.0, buying_power: float = 50_000.0) -> AccountCash:
    return AccountCash(
        account_id="MOCK-US-100",
        net_asset=net_asset,
        cash=buying_power,
        buying_power=buying_power,
    )


def _make_bull_put_intent(
    underlying: str = "US.SPY",
    dte: int = 35,
    total_max_loss: float = 365.0,
    include_long_leg: bool = True,
) -> tuple[TradeIntent, dict[str, QuoteSnapshot]]:
    legs = [
        OrderLeg(
            symbol="US.SPY270205P00575000",
            option_type=OptionType.PUT,
            strike=575.0,
            expiry_date="2027-02-05",
            side=OrderSide.SELL,
            qty=1,
            expected_mid=3.50,
            bid=3.45,
            ask=3.55,
            delta=-0.22,
            open_interest=5000,
            is_protective=False,
        )
    ]
    snaps = {
        "US.SPY270205P00575000": QuoteSnapshot(
            code="US.SPY270205P00575000",
            last_price=3.50,
            bid_price=3.45,
            ask_price=3.55,
            option_valid=True,
            option_type=OptionType.PUT,
            strike_price=575.0,
            dte=dte,
            open_interest=5000,
        )
    }
    if include_long_leg:
        legs.insert(
            0,
            OrderLeg(
                symbol="US.SPY270205P00570000",
                option_type=OptionType.PUT,
                strike=570.0,
                expiry_date="2027-02-05",
                side=OrderSide.BUY,
                qty=1,
                expected_mid=2.15,
                bid=2.10,
                ask=2.20,
                delta=-0.16,
                open_interest=4500,
                is_protective=True,
            ),
        )
        snaps["US.SPY270205P00570000"] = QuoteSnapshot(
            code="US.SPY270205P00570000",
            last_price=2.15,
            bid_price=2.10,
            ask_price=2.20,
            option_valid=True,
            option_type=OptionType.PUT,
            strike_price=570.0,
            dte=dte,
            open_interest=4500,
        )

    intent = TradeIntent(
        intent_id="i-1",
        action="OPEN_SPREAD",
        strategy_name="bull_put_credit_spread",
        underlying=underlying,
        expiry_date="2027-02-05",
        legs=legs,
        contracts=1,
        expected_net_credit=1.35,
        max_loss_per_spread=total_max_loss,
        total_max_loss=total_max_loss,
        dte=dte,
        reason="test",
    )
    return intent, snaps


class TestRiskGate(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RiskConfig()
        self.gate = RiskGate("MOCK", self.cfg)

    def test_approves_clean_defined_risk_spread(self) -> None:
        intent, snaps = _make_bull_put_intent()
        dec = self.gate.evaluate(intent, _make_cash(), [], snaps, 100_000.0)
        self.assertTrue(dec.approved, dec.reasons)
        self.assertEqual(dec.adjusted_contracts, 1)

    def test_blocks_non_paper_env_and_index_options(self) -> None:
        live_gate = RiskGate("REAL", self.cfg)
        intent, snaps = _make_bull_put_intent(underlying="US..SPX")
        dec = live_gate.evaluate(intent, _make_cash(), [], snaps, 100_000.0)
        self.assertFalse(dec.approved)
        self.assertTrue(any("trading_env" in r for r in dec.reasons))
        self.assertTrue(any("blocked" in r.lower() for r in dec.reasons))

    def test_blocks_naked_short_leg(self) -> None:
        intent, snaps = _make_bull_put_intent(include_long_leg=False)
        dec = self.gate.evaluate(intent, _make_cash(), [], snaps, 100_000.0)
        self.assertFalse(dec.approved)
        self.assertTrue(any("Naked short" in r for r in dec.reasons))

    def test_blocks_wide_spread_and_low_open_interest(self) -> None:
        intent, snaps = _make_bull_put_intent()
        snaps["US.SPY270205P00575000"].bid_price = 2.00
        snaps["US.SPY270205P00575000"].ask_price = 3.00  # 40% spread
        snaps["US.SPY270205P00570000"].open_interest = 50
        dec = self.gate.evaluate(intent, _make_cash(), [], snaps, 100_000.0)
        self.assertFalse(dec.approved)
        self.assertTrue(any("bid-ask spread" in r for r in dec.reasons))
        self.assertTrue(any("open interest" in r for r in dec.reasons))

    def test_blocks_excess_risk_sizing_and_dte(self) -> None:
        intent, snaps = _make_bull_put_intent(dte=15, total_max_loss=5000.0)
        dec = self.gate.evaluate(intent, _make_cash(net_asset=100_000.0), [], snaps, 100_000.0)
        self.assertFalse(dec.approved)
        self.assertTrue(any("risk budget" in r for r in dec.reasons))
        self.assertTrue(any("DTE" in r for r in dec.reasons))

    def test_drawdown_kill_switch_blocks_open_but_allows_close(self) -> None:
        open_intent, snaps = _make_bull_put_intent()
        dec_open = self.gate.evaluate(
            open_intent, _make_cash(net_asset=96_000.0), [], snaps, 100_000.0
        )
        self.assertFalse(dec_open.approved)
        self.assertTrue(any("kill switch" in r for r in dec_open.reasons))

        close_intent = open_intent.model_copy(
            update={"action": "CLOSE_SPREAD", "spread_id": "sp-1"}
        )
        dec_close = self.gate.evaluate(
            close_intent, _make_cash(net_asset=96_000.0), [], snaps, 100_000.0
        )
        self.assertTrue(dec_close.approved, dec_close.reasons)

    def test_blocks_max_open_spreads_per_underlying(self) -> None:
        intent, snaps = _make_bull_put_intent(underlying="US.SPY")
        existing = [
            TrackedSpread(
                spread_id="sp-open-1",
                strategy_name="bull_put_credit_spread",
                underlying="US.SPY",
                expiry_date="2027-02-05",
                status=SpreadStatus.OPEN,
                contracts=1,
                entry_credit_per_spread=100.0,
                max_loss_per_spread=400.0,
                legs_json="[]",
            )
        ]
        dec = self.gate.evaluate(intent, _make_cash(), existing, snaps, 100_000.0)
        self.assertFalse(dec.approved)
        self.assertTrue(any("Max open spreads reached for US.SPY" in r for r in dec.reasons))


if __name__ == "__main__":
    unittest.main()
