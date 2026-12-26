"""Unit tests for pure-Python Black-Scholes pricing, Greeks, HV, and SMA."""

from __future__ import annotations

import math
import unittest

from futu_bot.models import OptionType
from futu_bot.pricing.black_scholes import (
    bs_price_and_greeks,
    compute_realized_hv,
    compute_sma,
)


class TestBlackScholes(unittest.TestCase):
    def test_known_analytical_values(self) -> None:
        # Classic Hull benchmark: S=42, K=40, T=0.5, r=0.10, sigma=0.20
        call = bs_price_and_greeks(42.0, 40.0, 0.5, 0.10, 0.20, OptionType.CALL)
        put = bs_price_and_greeks(42.0, 40.0, 0.5, 0.10, 0.20, OptionType.PUT)
        self.assertAlmostEqual(call.price, 4.7594, places=3)
        self.assertAlmostEqual(put.price, 0.8086, places=3)

    def test_put_call_parity(self) -> None:
        spot, rate, sigma = 590.0, 0.0425, 0.18
        for strike in (560.0, 575.0, 590.0, 610.0):
            for dte in (7, 35, 90):
                t = dte / 365.0
                c = bs_price_and_greeks(spot, strike, t, rate, sigma, "CALL")
                p = bs_price_and_greeks(spot, strike, t, rate, sigma, "PUT")
                lhs = c.price - p.price
                rhs = spot - strike * math.exp(-rate * t)
                self.assertAlmostEqual(lhs, rhs, places=6)
                self.assertAlmostEqual(c.delta - p.delta, 1.0, places=6)
                self.assertAlmostEqual(c.gamma, p.gamma, places=6)
                self.assertAlmostEqual(c.vega_pct, p.vega_pct, places=6)

    def test_greeks_match_finite_differences(self) -> None:
        spot, strike, t, r, sigma = 590.0, 580.0, 35 / 365.0, 0.0425, 0.19
        eps_s = 0.05
        eps_sig = 0.0005
        eps_t = 1.0 / 365.0

        for opt in (OptionType.CALL, OptionType.PUT):
            base = bs_price_and_greeks(spot, strike, t, r, sigma, opt)
            up = bs_price_and_greeks(spot + eps_s, strike, t, r, sigma, opt)
            dn = bs_price_and_greeks(spot - eps_s, strike, t, r, sigma, opt)
            fd_delta = (up.price - dn.price) / (2.0 * eps_s)
            fd_gamma = (up.price - 2.0 * base.price + dn.price) / (eps_s**2)

            v_up = bs_price_and_greeks(spot, strike, t, r, sigma + eps_sig, opt)
            v_dn = bs_price_and_greeks(spot, strike, t, r, sigma - eps_sig, opt)
            fd_vega = ((v_up.price - v_dn.price) / (2.0 * eps_sig)) / 100.0

            t_next = bs_price_and_greeks(spot, strike, t - eps_t, r, sigma, opt)
            fd_theta = t_next.price - base.price

            self.assertAlmostEqual(base.delta, fd_delta, places=4)
            self.assertAlmostEqual(base.gamma, fd_gamma, places=4)
            self.assertAlmostEqual(base.vega_pct, fd_vega, places=4)
            self.assertAlmostEqual(base.theta_daily, fd_theta, places=2)

    def test_expiration_boundary(self) -> None:
        c_itm = bs_price_and_greeks(600.0, 590.0, 0.0, 0.0425, 0.20, "CALL")
        c_otm = bs_price_and_greeks(580.0, 590.0, 0.0, 0.0425, 0.20, "CALL")
        p_itm = bs_price_and_greeks(580.0, 590.0, 0.0, 0.0425, 0.20, "PUT")
        p_otm = bs_price_and_greeks(600.0, 590.0, 0.0, 0.0425, 0.20, "PUT")
        self.assertAlmostEqual(c_itm.price, 10.0)
        self.assertEqual(c_itm.delta, 1.0)
        self.assertAlmostEqual(c_otm.price, 0.0)
        self.assertEqual(c_otm.delta, 0.0)
        self.assertAlmostEqual(p_itm.price, 10.0)
        self.assertEqual(p_itm.delta, -1.0)
        self.assertAlmostEqual(p_otm.price, 0.0)
        self.assertEqual(p_otm.delta, 0.0)
        self.assertEqual(c_itm.theta_daily, 0.0)
        self.assertEqual(p_itm.gamma, 0.0)

    def test_hv_and_sma(self) -> None:
        closes = [100.0 + i for i in range(50)]
        self.assertAlmostEqual(compute_sma(closes, 50), 124.5)
        # Constant series has zero realized vol
        flat = [590.0] * 25
        self.assertAlmostEqual(compute_realized_hv(flat, 20), 0.0)
        # Alternating +-1% daily returns produces positive annualized vol
        osc = [590.0 * (1.01 if i % 2 == 0 else 0.99) for i in range(25)]
        hv = compute_realized_hv(osc, 20)
        self.assertGreater(hv, 25.0)
        self.assertLess(hv, 40.0)


if __name__ == "__main__":
    unittest.main()
