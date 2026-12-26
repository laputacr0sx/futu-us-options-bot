"""Pure-Python Black-Scholes European option pricing, Greeks, HV, and SMA."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from futu_bot.models import OptionType

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class OptionGreeks:
    price: float
    delta: float
    gamma: float
    theta_daily: float  # Per calendar day (annual / 365)
    vega_pct: float  # Dollar change per +1.0% IV point (annual / 100)
    rho_pct: float  # Dollar change per +1.0% rate point (annual / 100)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def bs_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
    option_type: OptionType | str,
) -> OptionGreeks:
    """Compute European Black-Scholes price and Greeks with zero external deps."""
    opt = option_type.value if isinstance(option_type, OptionType) else str(option_type).upper()
    if opt not in ("CALL", "PUT"):
        raise ValueError(f"Unsupported option_type: {option_type}")

    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")

    is_call = opt == "CALL"
    if t_years <= 0.0 or sigma <= 0.0:
        intrinsic = max(0.0, spot - strike) if is_call else max(0.0, strike - spot)
        if is_call:
            delta = 1.0 if spot > strike else (0.0 if spot < strike else 0.5)
        else:
            delta = -1.0 if spot < strike else (0.0 if spot > strike else -0.5)
        return OptionGreeks(
            price=intrinsic,
            delta=delta,
            gamma=0.0,
            theta_daily=0.0,
            vega_pct=0.0,
            rho_pct=0.0,
        )

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = norm_pdf(d1)
    disc_k = strike * math.exp(-rate * t_years)

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega_pct = (spot * pdf_d1 * sqrt_t) / 100.0

    if is_call:
        cdf_d1 = norm_cdf(d1)
        cdf_d2 = norm_cdf(d2)
        price = spot * cdf_d1 - disc_k * cdf_d2
        theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) - rate * disc_k * cdf_d2
        rho_annual = disc_k * t_years * cdf_d2
        delta = cdf_d1
    else:
        cdf_neg_d1 = norm_cdf(-d1)
        cdf_neg_d2 = norm_cdf(-d2)
        price = disc_k * cdf_neg_d2 - spot * cdf_neg_d1
        theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) + rate * disc_k * cdf_neg_d2
        rho_annual = -disc_k * t_years * cdf_neg_d2
        delta = -cdf_neg_d1

    return OptionGreeks(
        price=max(0.0, price),
        delta=delta,
        gamma=gamma,
        theta_daily=theta_annual / 365.0,
        vega_pct=vega_pct,
        rho_pct=rho_annual / 100.0,
    )


def compute_realized_hv(closes: Sequence[float], window: int = 20) -> float:
    """Annualized realized historical volatility in percentage points (e.g. 18.5 = 18.5%)."""
    if len(closes) < window + 1:
        raise ValueError(f"Need at least {window + 1} closes to compute {window}-day HV")
    recent = closes[-(window + 1) :]
    log_returns = [
        math.log(recent[i] / recent[i - 1])
        for i in range(1, len(recent))
        if recent[i - 1] > 0 and recent[i] > 0
    ]
    if len(log_returns) < 2:
        return 0.0
    mean = sum(log_returns) / len(log_returns)
    var = sum((r - mean) ** 2 for r in log_returns) / (len(log_returns) - 1)
    return math.sqrt(var) * math.sqrt(252.0) * 100.0


def compute_sma(closes: Sequence[float], period: int = 50) -> float:
    """Simple moving average of the last `period` closing prices."""
    if len(closes) < period:
        raise ValueError(f"Need at least {period} closes to compute SMA({period})")
    subset = closes[-period:]
    return sum(subset) / float(period)


def compute_rsi(closes: Sequence[float], period: int = 14) -> float:
    """Wilder's Relative Strength Index (0-100) from closing prices."""
    if len(closes) < period + 1:
        raise ValueError(f"Need at least {period + 1} closes to compute RSI({period})")

    deltas = [float(closes[i]) - float(closes[i - 1]) for i in range(1, len(closes))]
    initial = deltas[:period]
    avg_gain = sum(max(d, 0.0) for d in initial) / float(period)
    avg_loss = sum(max(-d, 0.0) for d in initial) / float(period)

    for d in deltas[period:]:
        gain = max(d, 0.0)
        loss = max(-d, 0.0)
        avg_gain = ((avg_gain * (period - 1)) + gain) / float(period)
        avg_loss = ((avg_loss * (period - 1)) + loss) / float(period)

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_return_pct(closes: Sequence[float], lookback: int = 5) -> float:
    """Trailing percentage return over `lookback` bars (e.g. 6.55 = +6.55%)."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    if len(closes) < lookback + 1:
        raise ValueError(f"Need at least {lookback + 1} closes to compute {lookback}-day return")
    base = float(closes[-1 - lookback])
    if base <= 0.0:
        raise ValueError("Reference closing price must be positive")
    return ((float(closes[-1]) / base) - 1.0) * 100.0
