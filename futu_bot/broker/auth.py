"""Futu OpenAPI WebAPI authentication: AppKey (Ed25519/RSA-SHA256) and OAuth 2.1 + PKCE."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import urllib3
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from futu_bot.broker.base import AuthError


def build_signature_payload(
    timestamp_ms: int,
    method: str,
    request_path: str,
    query_string: str,
    raw_body: bytes,
) -> bytes:
    """Build Futu's exact 5-line signature payload."""
    body_part = hashlib.sha256(raw_body).hexdigest() if raw_body else ""
    payload = f"{timestamp_ms}\n{method.upper()}\n{request_path}\n{query_string}\n{body_part}"
    return payload.encode("utf-8")


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate an Ed25519 (private_pem, public_pem) pair for Futu AppKey setup."""
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


class AppKeySigner:
    """Signs Futu WebAPI requests using Ed25519 or RSA-SHA256 private keys."""

    def __init__(
        self,
        app_key: str,
        private_key_pem: str | bytes,
        algorithm: Literal["Ed25519", "RSA-SHA256"] = "Ed25519",
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        if not app_key:
            raise AuthError("FUTU_APP_KEY is required for appkey authentication")
        self.app_key = app_key
        self.algorithm = algorithm
        self._clock_fn = clock_fn

        pem_bytes = (
            private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem
        )
        self._private_key = serialization.load_pem_private_key(pem_bytes, password=None)

        if algorithm == "Ed25519" and not isinstance(self._private_key, ed25519.Ed25519PrivateKey):
            raise AuthError("Configured algorithm is Ed25519, but provided key is not Ed25519")
        if algorithm == "RSA-SHA256" and not isinstance(self._private_key, rsa.RSAPrivateKey):
            raise AuthError("Configured algorithm is RSA-SHA256, but provided key is not RSA")

    @classmethod
    def from_config(
        cls,
        app_key: str,
        algorithm: Literal["Ed25519", "RSA-SHA256"],
        private_key_path: str = "",
        private_key_pem: str = "",
    ) -> AppKeySigner:
        if private_key_pem.strip():
            return cls(app_key=app_key, private_key_pem=private_key_pem, algorithm=algorithm)
        if private_key_path.strip():
            key_bytes = Path(private_key_path).read_bytes()
            return cls(app_key=app_key, private_key_pem=key_bytes, algorithm=algorithm)
        raise AuthError("Provide FUTU_PRIVATE_KEY_PATH or FUTU_PRIVATE_KEY_PEM for appkey auth")

    def sign_headers(
        self,
        method: str,
        request_path: str,
        query_string: str = "",
        raw_body: bytes = b"",
        timestamp_ms: int | None = None,
        nonce: str | None = None,
    ) -> dict[str, str]:
        ts_ms = int(self._clock_fn() * 1000) if timestamp_ms is None else int(timestamp_ms)
        req_nonce = nonce if nonce is not None else secrets.token_urlsafe(18)[:32]
        payload = build_signature_payload(ts_ms, method, request_path, query_string, raw_body)

        if self.algorithm == "Ed25519":
            sig_bytes = self._private_key.sign(payload)
        else:
            sig_bytes = self._private_key.sign(payload, padding.PKCS1v15(), hashes.SHA256())

        sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
        # IMPORTANT: AppKey Authorization header has NO "Bearer " prefix.
        return {
            "X-Api-Key": self.app_key,
            "X-Timestamp": str(ts_ms),
            "X-Nonce": req_nonce,
            "Authorization": sig_b64,
        }


def build_pkce_auth_url(
    client_id: str,
    redirect_uri: str = "http://localhost:60355/callback",
    api_host: str = "https://webapi.futunn.com",
) -> dict[str, str]:
    """Generate PKCE verifier, S256 challenge, CSRF state, and OAuth authorize URL."""
    code_verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(24)

    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "state": state,
        }
    )
    url = f"{api_host.rstrip('/')}/oauth2/authorize/confirm?{params}"
    return {
        "auth_url": url,
        "code_verifier": code_verifier,
        "code_challenge": code_challenge,
        "state": state,
        "redirect_uri": redirect_uri,
    }


class OAuthTokenManager:
    """Bearer token manager handling Futu OAuth 2.1 auto-refresh.

    Per Futu WebAPI docs, refresh responses do not rotate refresh_token, so
    we always retain the original refresh_token unless a new one is returned.
    """

    def __init__(
        self,
        api_host: str,
        client_id: str,
        access_token: str = "",
        refresh_token: str = "",
        expires_in_seconds: int = 7200,
        http_pool: urllib3.PoolManager | None = None,
        clock_fn: Callable[[], float] = time.time,
        post_fn: Callable[[str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]]
        | None = None,
    ) -> None:
        self.api_host = api_host.rstrip("/")
        self.client_id = client_id
        self.access_token = access_token
        self.refresh_token = refresh_token
        self._clock_fn = clock_fn
        self._expires_at = (clock_fn() + expires_in_seconds - 60) if access_token else 0.0
        self._http = http_pool or urllib3.PoolManager()
        self._post_fn = post_fn

    def is_expiring(self, buffer_seconds: int = 120) -> bool:
        return not self.access_token or self._clock_fn() >= (self._expires_at - buffer_seconds)

    def get_auth_headers(self) -> dict[str, str]:
        if self.is_expiring():
            self.refresh()
        if not self.access_token:
            raise AuthError("No valid OAuth access_token available")
        return {"Authorization": f"Bearer {self.access_token}"}

    def refresh(self) -> str:
        if not self.client_id or not self.refresh_token:
            raise AuthError(
                "FUTU_OAUTH_CLIENT_ID and FUTU_OAUTH_REFRESH_TOKEN are required to refresh"
            )

        url = f"{self.api_host}/oauth2/token"
        body = urllib.parse.urlencode(
            {
                "grant_type": "refresh_token",
                "refresh_token": self.refresh_token,
                "client_id": self.client_id,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        if self._post_fn is not None:
            status, _resp_headers, raw = self._post_fn(url, headers, body)
        else:
            resp = self._http.request(
                "POST",
                url,
                headers=headers,
                body=body,
                timeout=urllib3.Timeout(connect=5.0, read=10.0),
            )
            status, raw = resp.status, resp.data

        if status >= 400:
            raise AuthError(
                f"OAuth refresh failed with HTTP {status}: {raw.decode('utf-8', errors='replace')}"
            )

        data = json.loads(raw.decode("utf-8"))
        new_access = data.get("access_token")
        if not new_access:
            raise AuthError(f"OAuth refresh response missing access_token: {data}")

        self.access_token = new_access
        if data.get("refresh_token"):
            self.refresh_token = data["refresh_token"]
        expires_in = int(data.get("expires_in", 7200))
        self._expires_at = self._clock_fn() + max(60, expires_in - 60)
        return self.access_token
