"""Tests for Futu WebAPI Ed25519/RSA signing, OAuth 2.1 PKCE/refresh, and paper-only REST client."""

from __future__ import annotations

import base64
import hashlib
import json
import unittest
import urllib.parse

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from pydantic import ValidationError
from urllib3.exceptions import ReadTimeoutError

from futu_bot.broker.auth import (
    AppKeySigner,
    OAuthTokenManager,
    build_pkce_auth_url,
    build_signature_payload,
    generate_ed25519_keypair,
)
from futu_bot.broker.base import (
    BrokerError,
    OrderSubmissionUncertainError,
)
from futu_bot.broker.futu_webapi import FutuWebAPIBroker
from futu_bot.config import BotSettings, FutuConfig
from futu_bot.models import OrderSide


class TestFutuAuthAndClient(unittest.TestCase):
    def test_live_trading_env_rejected_by_config(self) -> None:
        with self.assertRaises(ValidationError):
            BotSettings(trading_env="REAL")  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            BotSettings(trading_env="LIVE")  # type: ignore[arg-type]
        s_mock = BotSettings(trading_env="MOCK")
        s_sim = BotSettings(trading_env="SIMULATE")
        self.assertEqual(s_mock.trading_env, "MOCK")
        self.assertEqual(s_sim.trading_env, "SIMULATE")

    def test_ed25519_signing_get_and_post(self) -> None:
        priv_pem, pub_pem = generate_ed25519_keypair()
        pub_key = serialization.load_pem_public_key(pub_pem)
        signer = AppKeySigner(app_key="ak_test_123", private_key_pem=priv_pem, algorithm="Ed25519")

        # GET with query string & empty body
        headers_get = signer.sign_headers(
            method="GET",
            request_path="/api/v1.0/quote/trading-days",
            query_string="market=US&start=2026-12-01&end=2026-12-31",
            raw_body=b"",
            timestamp_ms=1782357937000,
            nonce="nonce-abc-123",
        )
        self.assertEqual(headers_get["X-Api-Key"], "ak_test_123")
        self.assertEqual(headers_get["X-Timestamp"], "1782357937000")
        self.assertEqual(headers_get["X-Nonce"], "nonce-abc-123")
        self.assertFalse(headers_get["Authorization"].startswith("Bearer "))
        expected_get = (
            b"1782357937000\nGET\n/api/v1.0/quote/trading-days\n"
            b"market=US&start=2026-12-01&end=2026-12-31\n"
        )
        pub_key.verify(base64.b64decode(headers_get["Authorization"]), expected_get)

        # POST with JSON body
        body = b'{"code_list":["US.SPY"]}'
        headers_post = signer.sign_headers(
            method="POST",
            request_path="/api/v1.0/quote/snapshot",
            query_string="",
            raw_body=body,
            timestamp_ms=1782357938000,
            nonce="nonce-xyz-456",
        )
        expected_post = build_signature_payload(
            1782357938000, "POST", "/api/v1.0/quote/snapshot", "", body
        )
        self.assertIn(hashlib.sha256(body).hexdigest().encode("ascii"), expected_post)
        pub_key.verify(base64.b64decode(headers_post["Authorization"]), expected_post)

    def test_rsa_sha256_signing(self) -> None:
        rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        priv_pem = rsa_priv.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        pub_key = rsa_priv.public_key()
        signer = AppKeySigner(app_key="ak_rsa", private_key_pem=priv_pem, algorithm="RSA-SHA256")

        body = b'{"market":100}'
        headers = signer.sign_headers(
            "POST",
            "/api/v1.0/sim-trade/10000001/orders/900/cancel",
            "",
            body,
            timestamp_ms=1782357939000,
            nonce="rsa-nonce-1",
        )
        payload = build_signature_payload(
            1782357939000,
            "POST",
            "/api/v1.0/sim-trade/10000001/orders/900/cancel",
            "",
            body,
        )
        pub_key.verify(
            base64.b64decode(headers["Authorization"]),
            payload,
            padding.PKCS1v15(),
            hashes.SHA256(),
        )

    def test_oauth_pkce_and_non_rotating_refresh(self) -> None:
        pkce = build_pkce_auth_url(
            "cid-999", "http://localhost:60355/callback", "https://webapi.futunn.com"
        )
        parsed = urllib.parse.urlparse(pkce["auth_url"])
        qs = urllib.parse.parse_qs(parsed.query)
        self.assertEqual(parsed.path, "/oauth2/authorize/confirm")
        self.assertEqual(qs["code_challenge_method"], ["S256"])
        expected_ch = (
            base64.urlsafe_b64encode(hashlib.sha256(pkce["code_verifier"].encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        self.assertEqual(qs["code_challenge"], [expected_ch])

        calls = []

        def fake_post(url: str, headers: dict, body: bytes):
            calls.append((url, headers, body.decode("utf-8")))
            resp = json.dumps(
                {"access_token": "new_tok_2", "token_type": "Bearer", "expires_in": 7200}
            )
            return 200, {}, resp.encode("utf-8")

        mgr = OAuthTokenManager(
            api_host="https://webapi.futunn.com",
            client_id="cid-999",
            access_token="",
            refresh_token="orig_refresh_tok",
            post_fn=fake_post,
        )
        hdrs = mgr.get_auth_headers()
        self.assertEqual(hdrs, {"Authorization": "Bearer new_tok_2"})
        # Non-rotating refresh token must be preserved
        self.assertEqual(mgr.refresh_token, "orig_refresh_tok")
        self.assertEqual(len(calls), 1)
        self.assertIn("grant_type=refresh_token", calls[0][2])

    def test_webapi_client_sim_only_discovery_modify_timeout_and_errors(self) -> None:
        priv_pem, _ = generate_ed25519_keypair()
        signer = AppKeySigner(app_key="ak_sim", private_key_pem=priv_pem, algorithm="Ed25519")
        recorded_requests: list[tuple[str, str, dict, bytes]] = []
        mode = {"behavior": "normal"}

        def fake_transport(method: str, url: str, headers: dict[str, str], raw_body: bytes):
            recorded_requests.append((method, url, headers, raw_body))
            path = urllib.parse.urlparse(url).path

            if path == "/api/v1.0/server-time":
                return 200, {}, json.dumps({"server_time_ms": str(1782357937000)}).encode()

            if path == "/api/v1.0/sim-trade/accounts":
                if mode["behavior"] == "no_us_account":
                    data = {
                        "ret_code": 0,
                        "data": {
                            "accounts": [{"account_id": "1", "market_id": 1, "account_type": 1}]
                        },
                    }
                else:
                    data = {
                        "ret_code": 0,
                        "data": {
                            "accounts": [
                                {
                                    "account_id": "10000002",
                                    "market_id": 1,
                                    "account_type": 1,
                                    "account_title": "HK",
                                },
                                {
                                    "account_id": "10000099",
                                    "market_id": 100,
                                    "account_type": 2,
                                    "account_title": "US Contest",
                                },
                                {
                                    "account_id": "10000001",
                                    "market_id": 100,
                                    "account_type": 1,
                                    "account_title": "US Margin Paper",
                                },
                            ]
                        },
                    }
                return 200, {}, json.dumps(data).encode()

            if path == "/api/v1.0/sim-trade/10000001/orders" and method == "POST":
                if mode["behavior"] == "timeout_order":
                    raise ReadTimeoutError(None, url, "Read timed out.")  # type: ignore[arg-type]
                if mode["behavior"] == "biz_error":
                    return (
                        200,
                        {},
                        json.dumps(
                            {
                                "ret_code": -5,
                                "ret_msg": "rejected",
                                "error": {"code": "backend_biz_error"},
                            }
                        ).encode(),
                    )
                return 200, {}, json.dumps({"ret_code": 0, "data": {"order_id": "9001"}}).encode()

            if path == "/api/v1.0/sim-trade/10000001/orders/9001/modify":
                return 200, {}, json.dumps({"ret_code": 0, "data": {"order_id": "9001"}}).encode()

            if path == "/api/v1.0/sim-trade/10000001/orders/9001/cancel":
                return 200, {}, json.dumps({"ret_code": 0, "data": {"order_id": "9001"}}).encode()

            if path == "/api/v1.0/quote/US.SPY/option-chain":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "ret_code": 0,
                            "data": {
                                "option_chain": [
                                    {
                                        "code": "US.SPY270205P00575000",
                                        "stock_owner": "US.SPY",
                                        "option_type": "PUT",
                                        "strike_price": 575000000000,  # Scaled by 1e9 per Futu docs
                                        "strike_time": "2027-02-05",
                                        "lot_size": 100,
                                        "expiration_cycle": "MONTH",
                                    }
                                ]
                            },
                        }
                    ).encode(),
                )

            return 404, {}, b"{}"

        cfg = FutuConfig(auth_method="appkey", max_retries=3)
        broker = FutuWebAPIBroker(
            config=cfg,
            signer=signer,
            http_transport=fake_transport,
            sleep_fn=lambda _s: None,
            clock_fn=lambda: 1782357937.2,
        )

        # 1. Clock drift & US paper account discovery (market_id=100, account_type=1)
        health = broker.check_health()
        self.assertEqual(health["sim_account_id"], "10000001")
        self.assertLess(health["clock_drift_seconds"], 1.0)

        # 2. Option chain 1e9 strike scaling handled accurately
        chain = broker.get_option_chain("US.SPY", "2027-01-01", "2027-03-01")
        self.assertEqual(len(chain), 1)
        self.assertAlmostEqual(chain[0].strike_price, 575.0)

        # 3. Place & modify order verify exact sim-trade schema
        oid = broker.place_limit_order("US.SPY270205P00575000", OrderSide.BUY, 1, 2.45)
        self.assertEqual(oid, "9001")
        place_body = json.loads(recorded_requests[-1][3].decode())
        self.assertEqual(
            place_body,
            {
                "market": 100,
                "symbol": "US.SPY270205P00575000",
                "order_type": 1,
                "order_side": 1,
                "qty": "1",
                "price": "2.45",
            },
        )

        broker.modify_order("9001", 1, 2.50)
        mod_body = json.loads(recorded_requests[-1][3].decode())
        self.assertEqual(mod_body, {"market": 100, "new_qty": "1", "new_price": "2.50"})

        broker.cancel_order("9001")
        cancel_body = json.loads(recorded_requests[-1][3].decode())
        self.assertEqual(cancel_body, {"market": 100})

        # 4. Timeout on POST /orders MUST raise OrderSubmissionUncertainError and NOT retry
        count_before = len(recorded_requests)
        mode["behavior"] = "timeout_order"
        with self.assertRaises(OrderSubmissionUncertainError):
            broker.place_limit_order("US.SPY270205P00575000", OrderSide.BUY, 1, 2.50)
        self.assertEqual(len(recorded_requests) - count_before, 1)

        # 5. Business error ret_code=-5 on HTTP 200 raises BrokerError
        mode["behavior"] = "biz_error"
        with self.assertRaises(BrokerError):
            broker.place_limit_order("US.SPY270205P00575000", OrderSide.BUY, 1, 2.50)

        # 6. Verify zero non-sim-trade/quote paths were ever called
        for _m, url, _h, _b in recorded_requests:
            p = urllib.parse.urlparse(url).path
            self.assertTrue(
                p == "/api/v1.0/server-time"
                or p.startswith(("/api/v1.0/quote/", "/api/v1.0/sim-trade/")),
                msg=f"Unexpected path called: {p}",
            )

        # 7. Missing US paper account raises instead of falling back
        mode["behavior"] = "no_us_account"
        broker_no_us = FutuWebAPIBroker(config=cfg, signer=signer, http_transport=fake_transport)
        with self.assertRaises(BrokerError):
            broker_no_us.discover_us_paper_account()

        # 8. AuthError check on disallowed path guard
        with self.assertRaises(BrokerError):
            broker._request_json("POST", "/api/v1.0/disallowed/path")


if __name__ == "__main__":
    unittest.main()
