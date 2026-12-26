"""Pre-trade risk gate protecting every order intent before broker execution."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from futu_bot.config import RiskConfig
from futu_bot.models import (
    AccountCash,
    OrderSide,
    QuoteSnapshot,
    RiskDecision,
    TrackedSpread,
    TradeIntent,
    normalize_us_symbol,
)


class RiskGate:
    """Enforces environment lock, defined-risk legs, drawdown kill switch, and liquidity."""

    def __init__(self, trading_env: str, config: RiskConfig) -> None:
        self.trading_env = trading_env.upper()
        self.cfg = config

    def evaluate(
        self,
        intent: TradeIntent,
        cash: AccountCash,
        open_spreads: Sequence[TrackedSpread],
        snapshots: dict[str, QuoteSnapshot],
        daily_start_nav: float,
    ) -> RiskDecision:
        reasons: list[str] = []

        # 1. Hard paper-only environment lock
        if self.trading_env not in ("MOCK", "SIMULATE"):
            reasons.append(
                f"Blocked trading_env={self.trading_env}; only MOCK or SIMULATE allowed."
            )

        # 2. Block unsupported US index options (e.g. SPX/NDX)
        norm_underlying = normalize_us_symbol(intent.underlying)
        blocked_set = {normalize_us_symbol(s) for s in self.cfg.blocked_underlyings}
        if norm_underlying in blocked_set:
            reasons.append(
                f"Underlying {norm_underlying} is blocked (unsupported in Futu paper trading)."
            )

        # CLOSE_SPREAD intents are risk-reducing: allow them even during drawdown kill switch
        # as long as environment and symbol guards pass.
        if intent.action == "CLOSE_SPREAD":
            return RiskDecision(
                approved=(len(reasons) == 0),
                reasons=reasons,
                adjusted_contracts=intent.contracts if not reasons else 0,
            )

        # 3. Defined-risk check: every short leg must be covered by a long leg of same type & expiry
        buy_qty: dict[tuple[str, str], int] = defaultdict(int)
        sell_qty: dict[tuple[str, str], int] = defaultdict(int)
        for leg in intent.legs:
            key = (leg.option_type.value, leg.expiry_date)
            if leg.side == OrderSide.BUY:
                buy_qty[key] += leg.qty
            else:
                sell_qty[key] += leg.qty

        for key, sq in sell_qty.items():
            if buy_qty[key] < sq:
                reasons.append(
                    f"Naked short leg detected for {key[0]} {key[1]}: "
                    f"sell={sq} > protective buy={buy_qty[key]}."
                )

        if intent.max_loss_per_spread <= 0:
            reasons.append(
                "Invalid max_loss_per_spread (must be > 0 for defined-risk verification)."
            )

        # 4. Daily drawdown kill switch blocks new entries
        if daily_start_nav > 0:
            drawdown = (daily_start_nav - cash.net_asset) / daily_start_nav
            if drawdown >= self.cfg.max_daily_drawdown_pct:
                reasons.append(
                    f"Daily drawdown kill switch active: {drawdown * 100:.2f}% >= "
                    f"{self.cfg.max_daily_drawdown_pct * 100:.2f}%."
                )

        # 5. Open spread count limits
        if len(open_spreads) >= self.cfg.max_open_spreads_total:
            reasons.append(
                f"Max total open spreads reached "
                f"({len(open_spreads)} >= {self.cfg.max_open_spreads_total})."
            )

        same_underlying = sum(
            1 for s in open_spreads if normalize_us_symbol(s.underlying) == norm_underlying
        )
        if same_underlying >= self.cfg.max_open_spreads_per_underlying:
            reasons.append(
                f"Max open spreads reached for {norm_underlying} "
                f"({same_underlying} >= {self.cfg.max_open_spreads_per_underlying})."
            )

        # 6. Liquidity gate on every leg
        for leg in intent.legs:
            snap = snapshots.get(leg.symbol)
            if snap is None:
                reasons.append(f"Missing live quote snapshot for leg {leg.symbol}.")
                continue
            if snap.bid_price <= self.cfg.min_bid_price:
                reasons.append(
                    f"Leg {leg.symbol} bid ${snap.bid_price:.2f} "
                    f"<= min ${self.cfg.min_bid_price:.2f}."
                )
            if snap.spread_pct > self.cfg.max_bid_ask_spread_pct:
                reasons.append(
                    f"Leg {leg.symbol} bid-ask spread {snap.spread_pct * 100:.1f}% > "
                    f"max {self.cfg.max_bid_ask_spread_pct * 100:.1f}%."
                )
            if snap.open_interest < self.cfg.min_open_interest:
                reasons.append(
                    f"Leg {leg.symbol} open interest {snap.open_interest} "
                    f"< min {self.cfg.min_open_interest}."
                )

        # 7. Entry DTE bounds
        if not (self.cfg.min_dte <= intent.dte <= self.cfg.max_dte):
            reasons.append(
                f"Entry DTE {intent.dte} outside allowed range "
                f"[{self.cfg.min_dte}, {self.cfg.max_dte}]."
            )

        # 8. Max risk per trade & buying power
        max_allowed_risk = cash.net_asset * self.cfg.max_risk_per_trade_pct
        if intent.total_max_loss > max_allowed_risk:
            reasons.append(
                f"Total max loss ${intent.total_max_loss:.2f} exceeds per-trade risk budget "
                f"${max_allowed_risk:.2f} ({self.cfg.max_risk_per_trade_pct * 100:.1f}% NAV)."
            )
        if intent.total_max_loss > cash.buying_power:
            reasons.append(
                f"Insufficient buying power: need ${intent.total_max_loss:.2f}, "
                f"have ${cash.buying_power:.2f}."
            )

        return RiskDecision(
            approved=(len(reasons) == 0),
            reasons=reasons,
            adjusted_contracts=intent.contracts if not reasons else 0,
        )
