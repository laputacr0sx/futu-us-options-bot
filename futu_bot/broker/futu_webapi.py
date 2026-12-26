"""Futu WebAPI paper-trading broker adapter (strictly sim-trade endpoints only)."""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import urllib3
from urllib3.exceptions import ReadTimeoutError
from urllib3.exceptions import TimeoutError as UrllibTimeoutError

from futu_bot.broker.auth import AppKeySigner, OAuthTokenManager
from futu_bot.broker.base import (
    AuthError,
    BrokerAdapter,
    BrokerError,
    OrderSubmissionUncertainError,
    RateLimitError,
)
from futu_bot.config import FutuConfig
from futu_bot.models import (
    AccountCash,
    Bar,
    BrokerOrder,
    OptionContractMeta,
    OptionType,
    OrderSide,
    OrderStatus,
    Position,
    QuoteSnapshot,
    normalize_us_symbol,
)

logger = logging.getLogger(__name__)

US_MARGIN_MARKET_ID = 100
ET = ZoneInfo("America/New_York")

_SIM_ORDER_STATUS_MAP: dict[int, OrderStatus] = {
    1: OrderStatus.PENDING_NEW,
    2: OrderStatus.SUBMITTED,
    3: OrderStatus.PARTIALLY_FILLED,
    4: OrderStatus.FILLED,
    5: OrderStatus.CANCELLED,
    6: OrderStatus.REJECTED,
    7: OrderStatus.PARTIAL_CANCELLED,
}

# Type alias for injectable HTTP transport used in unit tests:
# (method, url, headers, raw_body) -> (status_code, resp_headers, raw_response_bytes)
HttpTransportFn = Callable[[str, str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]]


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _parse_order_side(raw: Any) -> OrderSide:
    # Sim-trade side enum: 1=buy, 2=sell, 3=sell short, 4=buy back
    code = _to_int(raw, 1)
    if code in (1, 4):
        return OrderSide.BUY
    return OrderSide.SELL


class FutuWebAPIBroker(BrokerAdapter):
    """Cloud-native REST client for Futu WebAPI US margin paper trading.

    Safety guarantee: this adapter exclusively invokes /api/v1.0/quote/*,
    /api/v1.0/server-time, and /api/v1.0/sim-trade/*. It contains zero live
    order placement routes.
    """

    def __init__(
        self,
        config: FutuConfig,
        signer: AppKeySigner | None = None,
        oauth: OAuthTokenManager | None = None,
        http_transport: HttpTransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = config
        self.api_host = config.api_host.rstrip("/")
        self._signer = signer
        self._oauth = oauth
        self._http_transport = http_transport
        self._http = urllib3.PoolManager() if http_transport is None else None
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._sim_account_id: str = config.sim_account_id.strip()

        if self._signer is None and self._oauth is None:
            if config.auth_method == "appkey":
                self._signer = AppKeySigner.from_config(
                    app_key=config.app_key,
                    algorithm=config.sign_algorithm,
                    private_key_path=config.private_key_path,
                    private_key_pem=config.private_key_pem,
                )
            else:
                self._oauth = OAuthTokenManager(
                    api_host=self.api_host,
                    client_id=config.oauth_client_id,
                    access_token=config.oauth_access_token,
                    refresh_token=config.oauth_refresh_token,
                    http_pool=self._http,
                    clock_fn=clock_fn,
                )

    def _auth_headers(
        self, method: str, path: str, query_string: str, raw_body: bytes
    ) -> dict[str, str]:
        if self._signer is not None:
            return self._signer.sign_headers(method, path, query_string, raw_body)
        if self._oauth is None:
            raise AuthError("Neither AppKey signer nor OAuth manager is initialized.")
        return self._oauth.get_auth_headers()

    def _raw_request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> tuple[int, dict[str, str], bytes]:
        if self._http_transport is not None:
            return self._http_transport(method, url, headers, raw_body)
        if self._http is None:
            raise BrokerError("HTTP connection pool is not initialized.")
        resp = self._http.request(
            method,
            url,
            headers=headers,
            body=raw_body if raw_body else None,
            timeout=urllib3.Timeout(
                connect=self.cfg.connect_timeout_seconds,
                read=self.cfg.read_timeout_seconds,
            ),
            retries=False,
        )
        return resp.status, dict(resp.headers), resp.data

    def _request_json(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        *,
        is_order_submission: bool = False,
        allow_retry: bool = True,
        requires_auth: bool = True,
    ) -> dict[str, Any]:
        # Hard runtime guard preventing any path outside public quote/time/sim-trade.
        if not (
            path == "/api/v1.0/server-time"
            or path.startswith(("/api/v1.0/quote/", "/api/v1.0/sim-trade/"))
        ):
            raise BrokerError(f"Blocked disallowed API path: {path}")

        query_string = urllib.parse.urlencode(
            {k: v for k, v in (params or {}).items() if v is not None}
        )
        url = f"{self.api_host}{path}" + (f"?{query_string}" if query_string else "")
        raw_body = (
            json.dumps(json_body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if json_body is not None
            else b""
        )

        attempts = 1 if (is_order_submission or not allow_retry) else max(1, self.cfg.max_retries)
        last_err: Exception | None = None

        for attempt in range(attempts):
            headers: dict[str, str] = {}
            if json_body is not None:
                headers["Content-Type"] = "application/json"
            if requires_auth:
                headers.update(self._auth_headers(method, path, query_string, raw_body))

            try:
                status, resp_headers, raw_resp = self._raw_request(method, url, headers, raw_body)
            except (
                TimeoutError,
                UrllibTimeoutError,
                ReadTimeoutError,
                urllib3.exceptions.HTTPError,
            ) as exc:
                if is_order_submission:
                    raise OrderSubmissionUncertainError(
                        f"Order submission timed out or dropped ({exc}); "
                        "reconcile today's orders before retrying."
                    ) from exc
                last_err = BrokerError(f"HTTP transport error on {method} {path}: {exc}")
                if attempt + 1 < attempts:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_err from exc

            retry_after_hdr = (
                resp_headers.get("Retry-After") or resp_headers.get("retry-after") or ""
            )
            retry_after = _to_float(retry_after_hdr, 1.0)

            if status == 401:
                if (
                    self._oauth is not None
                    and attempt == 0
                    and allow_retry
                    and not is_order_submission
                ):
                    self._oauth.refresh()
                    continue
                raise AuthError(
                    f"HTTP 401 on {method} {path}: {raw_resp.decode('utf-8', errors='replace')}"
                )

            if status == 429:
                err = RateLimitError(
                    f"HTTP 429 on {method} {path}", retry_after_seconds=retry_after
                )
                if not is_order_submission and allow_retry and attempt + 1 < attempts:
                    self._sleep_fn(retry_after)
                    last_err = err
                    continue
                raise err

            if status >= 500:
                body_text = raw_resp.decode("utf-8", errors="replace")
                last_err = BrokerError(f"HTTP {status} on {method} {path}: {body_text}")
                if not is_order_submission and allow_retry and attempt + 1 < attempts:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_err

            if status >= 400:
                body_text = raw_resp.decode("utf-8", errors="replace")
                raise BrokerError(f"HTTP {status} on {method} {path}: {body_text}")

            try:
                payload = json.loads(raw_resp.decode("utf-8"))
            except json.JSONDecodeError as exc:
                if is_order_submission:
                    raise OrderSubmissionUncertainError(
                        f"Unparseable response after order POST; reconcile today's orders: {exc}"
                    ) from exc
                raise BrokerError(f"Invalid JSON from {method} {path}: {exc}") from exc

            # /api/v1.0/server-time returns {"server_time_ms": "..."} without ret_code
            if path == "/api/v1.0/server-time":
                return payload

            ret_code = payload.get("ret_code", 0)
            if ret_code == 0:
                return payload

            ret_msg = payload.get("ret_msg", "")
            err_detail = payload.get("error", {})
            err_code = err_detail.get("code", "") if isinstance(err_detail, dict) else ""

            if ret_code in (-12006, -12102, -9) or err_code == "permission_denied":
                raise AuthError(f"Futu auth/permission error {ret_code} ({err_code}): {ret_msg}")
            if ret_code == -11 or err_code == "rate_limited":
                err = RateLimitError(
                    f"Futu rate limit {ret_code} on {path}: {ret_msg}",
                    retry_after_seconds=retry_after,
                )
                if not is_order_submission and allow_retry and attempt + 1 < attempts:
                    self._sleep_fn(retry_after)
                    last_err = err
                    continue
                raise err
            raise BrokerError(f"Futu API error {ret_code} ({err_code}) on {path}: {ret_msg}")

        if last_err is not None:
            raise last_err
        raise BrokerError(f"Request failed unexpectedly on {method} {path}")

    def check_server_time_drift(self) -> float:
        """Compare local clock against Futu server-time (must stay < 5s for AppKey auth)."""
        payload = self._request_json("GET", "/api/v1.0/server-time", requires_auth=False)
        server_ms = _to_float(payload.get("server_time_ms"), 0.0)
        if server_ms <= 0:
            return 0.0
        local_ms = self._clock_fn() * 1000.0
        drift_s = abs(local_ms - server_ms) / 1000.0
        if drift_s > self.cfg.max_clock_drift_seconds:
            logger.warning(
                "Clock drift vs Futu server is %.2fs (max %.2fs)",
                drift_s,
                self.cfg.max_clock_drift_seconds,
            )
        return drift_s

    def discover_us_paper_account(self) -> str:
        """Discover the US Margin Paper Account (market_id=100, account_type=1)."""
        payload = self._request_json("GET", "/api/v1.0/sim-trade/accounts")
        accounts = (payload.get("data") or {}).get("accounts") or []

        if self._sim_account_id:
            for acc in accounts:
                if str(acc.get("account_id")) == self._sim_account_id:
                    if _to_int(acc.get("market_id")) != US_MARGIN_MARKET_ID:
                        raise BrokerError(
                            f"Configured sim_account_id {self._sim_account_id} has "
                            f"market_id={acc.get('market_id')}, expected 100"
                        )
                    return self._sim_account_id
            raise BrokerError(
                f"Configured FUTU_SIM_ACCOUNT_ID {self._sim_account_id} "
                "not found in paper accounts."
            )

        for acc in accounts:
            if (
                _to_int(acc.get("market_id")) == US_MARGIN_MARKET_ID
                and _to_int(acc.get("account_type")) == 1
            ):
                self._sim_account_id = str(acc["account_id"])
                return self._sim_account_id

        raise BrokerError(
            "No US Margin personal paper account (market_id=100, account_type=1) found. "
            "Refusing to fall back to any other account."
        )

    def _ensure_account_id(self) -> str:
        if not self._sim_account_id:
            return self.discover_us_paper_account()
        return self._sim_account_id

    def check_health(self) -> dict:
        drift_s = self.check_server_time_drift()
        acc_id = self._ensure_account_id()
        return {
            "status": "ok",
            "broker": "futu_webapi_sim",
            "sim_account_id": acc_id,
            "clock_drift_seconds": round(drift_s, 3),
        }

    def get_trading_days(self, start_date: str, end_date: str) -> list[str]:
        payload = self._request_json(
            "GET",
            "/api/v1.0/quote/trading-days",
            params={"market": "US", "start": start_date, "end": end_date},
        )
        data = payload.get("data") or {}
        raw_days = data.get("trading_days") or data.get("list") or []
        out: list[str] = []
        for item in raw_days:
            if isinstance(item, str):
                out.append(item[:10])
            elif isinstance(item, dict) and item.get("time"):
                out.append(str(item["time"])[:10])
        return out

    def get_snapshots(self, symbols: Sequence[str]) -> dict[str, QuoteSnapshot]:
        normalized = [normalize_us_symbol(s) for s in symbols if s]
        result: dict[str, QuoteSnapshot] = {}
        # Futu snapshot limit is 400 symbols per request
        for i in range(0, len(normalized), 400):
            chunk = normalized[i : i + 400]
            payload = self._request_json(
                "POST",
                "/api/v1.0/quote/snapshot",
                json_body={"code_list": chunk},
            )
            snaps = (payload.get("data") or {}).get("snapshot_list") or []
            for item in snaps:
                code = normalize_us_symbol(str(item.get("code", "")))
                opt_valid = bool(item.get("option_valid", False))
                raw_opt_type = str(item.get("option_type") or "").upper()
                opt_type = OptionType(raw_opt_type) if raw_opt_type in ("CALL", "PUT") else None
                result[code] = QuoteSnapshot(
                    code=code,
                    last_price=_to_float(item.get("last_price")),
                    bid_price=_to_float(item.get("bid_price")),
                    ask_price=_to_float(item.get("ask_price")),
                    bid_vol=_to_int(item.get("bid_vol")),
                    ask_vol=_to_int(item.get("ask_vol")),
                    volume=_to_int(item.get("volume")),
                    option_valid=opt_valid,
                    option_type=opt_type,
                    strike_price=_to_float(item.get("option_strike_price")),
                    dte=_to_int(item.get("option_expiry_date_distance")),
                    iv_pct=_to_float(item.get("option_implied_volatility")),
                    delta=_to_float(item.get("delta")),
                    gamma=_to_float(item.get("gamma")),
                    theta=_to_float(item.get("theta")),
                    vega=_to_float(item.get("vega")),
                    rho=_to_float(item.get("rho")),
                    open_interest=_to_int(item.get("option_open_interest")),
                    contract_multiplier=_to_int(item.get("option_contract_multiplier"), 100) or 100,
                )
        return result

    def get_daily_bars(
        self, symbol: str, count: int = 80, end_date: str | None = None
    ) -> list[Bar]:
        norm = normalize_us_symbol(symbol)
        end_str = end_date or datetime.now(ET).date().isoformat()
        payload = self._request_json(
            "GET",
            f"/api/v1.0/quote/{urllib.parse.quote(norm, safe='')}/history-kline",
            params={"end": end_str, "ktype": 2, "autype": 1, "num": min(370, max(1, count))},
        )
        raw_bars = (payload.get("data") or {}).get("kline_list") or []
        bars: list[Bar] = []
        for item in raw_bars:
            d_raw = str(item.get("date", ""))
            if len(d_raw) == 8 and d_raw.isdigit():
                date_fmt = f"{d_raw[0:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
            else:
                date_fmt = d_raw
            bars.append(
                Bar(
                    date=date_fmt,
                    time_key=_to_int(item.get("time_key")),
                    open=_to_float(item.get("open")),
                    high=_to_float(item.get("high")),
                    low=_to_float(item.get("low")),
                    close=_to_float(item.get("close")),
                    volume=_to_int(item.get("volume")),
                )
            )
        return bars

    def get_option_expirations(self, underlying: str) -> list[tuple[str, int, str]]:
        norm = normalize_us_symbol(underlying)
        payload = self._request_json(
            "GET",
            f"/api/v1.0/quote/{urllib.parse.quote(norm, safe='')}/option-expiration",
            params={"filter_standard": "STANDARD"},
        )
        exp_list = (payload.get("data") or {}).get("expiration_list") or []
        return [
            (
                str(e.get("strike_time", "")),
                _to_int(e.get("option_expiry_date_distance")),
                str(e.get("expiration_cycle", "N/A")),
            )
            for e in exp_list
            if e.get("strike_time")
        ]

    def get_option_chain(
        self,
        underlying: str,
        start_expiry: str,
        end_expiry: str,
    ) -> list[OptionContractMeta]:
        norm = normalize_us_symbol(underlying)
        payload = self._request_json(
            "GET",
            f"/api/v1.0/quote/{urllib.parse.quote(norm, safe='')}/option-chain",
            params={
                "start": start_expiry,
                "end": end_expiry,
                "filter_standard": "STANDARD",
            },
        )
        raw_chain = (payload.get("data") or {}).get("option_chain") or []
        contracts: list[OptionContractMeta] = []
        for item in raw_chain:
            raw_type = str(item.get("option_type") or "").upper()
            if raw_type not in ("CALL", "PUT"):
                continue
            raw_strike = _to_float(item.get("strike_price"))
            # Per Futu WebAPI spec, option-chain strike_price may be scaled by 1e9
            strike = raw_strike / 1e9 if raw_strike > 1e6 else raw_strike
            contracts.append(
                OptionContractMeta(
                    code=normalize_us_symbol(str(item.get("code", ""))),
                    underlying=normalize_us_symbol(str(item.get("stock_owner", norm))),
                    option_type=OptionType(raw_type),
                    strike_price=strike,
                    expiry_date=str(item.get("strike_time", "")),
                    lot_size=_to_int(item.get("lot_size"), 100) or 100,
                    expiration_cycle=str(item.get("expiration_cycle", "MONTH")),
                )
            )
        return contracts

    def get_option_iv_hv_summary(self, option_symbol: str) -> dict:
        norm = normalize_us_symbol(option_symbol)
        payload = self._request_json(
            "GET",
            f"/api/v1.0/quote/{urllib.parse.quote(norm, safe='')}/option-volatility",
        )
        return payload.get("data") or {}

    def get_account_cash(self) -> AccountCash:
        acc_id = self._ensure_account_id()
        payload = self._request_json("GET", f"/api/v1.0/sim-trade/{acc_id}/cash-info")
        data = payload.get("data") or {}
        net_asset = _to_float(
            data.get("total_assets") or data.get("net_asset") or data.get("net_asset_value")
        )
        cash = _to_float(data.get("cash") or data.get("cash_balance"))
        power = _to_float(
            data.get("max_power") or data.get("buying_power") or data.get("power") or cash
        )
        mv = _to_float(
            data.get("market_val") or data.get("mv") or data.get("position_market_value")
        )
        return AccountCash(
            account_id=acc_id,
            net_asset=net_asset,
            cash=cash,
            buying_power=power,
            market_value=mv,
            unrealized_pnl=_to_float(data.get("unrealized_profit") or data.get("unrealized_pnl")),
            realized_pnl=_to_float(data.get("realized_profit") or data.get("realized_pnl")),
        )

    def get_positions(self) -> list[Position]:
        acc_id = self._ensure_account_id()
        payload = self._request_json(
            "GET",
            f"/api/v1.0/sim-trade/{acc_id}/positions",
            params={"market": US_MARGIN_MARKET_ID},
        )
        raw_positions = (payload.get("data") or {}).get("positions") or []
        return [
            Position(
                symbol=normalize_us_symbol(str(item.get("symbol", ""))),
                qty=_to_int(item.get("qty")),
                available_qty=_to_int(item.get("qty_avbl")),
                cost_price=_to_float(item.get("cost_price")),
                current_price=_to_float(item.get("cur_price")),
                market_value=_to_float(item.get("mv")),
                unrealized_pnl=_to_float(item.get("unrealized_profit") or item.get("profit")),
            )
            for item in raw_positions
        ]

    def get_today_orders(self) -> list[BrokerOrder]:
        acc_id = self._ensure_account_id()
        payload = self._request_json(
            "GET",
            f"/api/v1.0/sim-trade/{acc_id}/orders",
            params={"market": US_MARGIN_MARKET_ID},
        )
        raw_orders = (payload.get("data") or {}).get("orders") or []
        orders: list[BrokerOrder] = []
        for item in raw_orders:
            status_code = _to_int(item.get("status"), 1)
            orders.append(
                BrokerOrder(
                    order_id=str(item.get("order_id", "")),
                    symbol=normalize_us_symbol(str(item.get("symbol", ""))),
                    side=_parse_order_side(item.get("side") or item.get("order_side")),
                    order_type="LIMIT" if _to_int(item.get("order_type"), 1) == 1 else "MARKET",
                    qty=_to_int(item.get("qty")),
                    filled_qty=_to_int(item.get("cum_qty")),
                    price=_to_float(item.get("price")),
                    avg_fill_price=_to_float(item.get("avg_fill_price")),
                    status=_SIM_ORDER_STATUS_MAP.get(status_code, OrderStatus.SUBMITTED),
                    create_time_us=_to_int(item.get("create_time")),
                    update_time_us=_to_int(item.get("update_time")),
                )
            )
        return orders

    def place_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        qty: int,
        limit_price: float,
    ) -> str:
        acc_id = self._ensure_account_id()
        norm_symbol = normalize_us_symbol(symbol)
        # Per Futu Dec 2026 sim-trade alignment: order_side only 1=buy/2=sell, order_type 1=limit
        body = {
            "market": US_MARGIN_MARKET_ID,
            "symbol": norm_symbol,
            "order_type": 1,
            "order_side": 1 if side == OrderSide.BUY else 2,
            "qty": str(int(qty)),
            "price": f"{limit_price:.2f}",
        }
        payload = self._request_json(
            "POST",
            f"/api/v1.0/sim-trade/{acc_id}/orders",
            json_body=body,
            is_order_submission=True,
            allow_retry=False,
        )
        order_id = str((payload.get("data") or {}).get("order_id", ""))
        if not order_id:
            raise BrokerError(f"Sim-trade order succeeded without order_id: {payload}")
        return order_id

    def modify_order(
        self,
        order_id: str,
        new_qty: int,
        new_price: float,
    ) -> str:
        acc_id = self._ensure_account_id()
        # Per Futu Dec 2026 gateway spec: BOTH new_qty and new_price must always be sent.
        body = {
            "market": US_MARGIN_MARKET_ID,
            "new_qty": str(int(new_qty)),
            "new_price": f"{new_price:.2f}",
        }
        payload = self._request_json(
            "POST",
            f"/api/v1.0/sim-trade/{acc_id}/orders/{order_id}/modify",
            json_body=body,
            allow_retry=False,
        )
        return str((payload.get("data") or {}).get("order_id", order_id))

    def cancel_order(self, order_id: str) -> str:
        acc_id = self._ensure_account_id()
        body = {"market": US_MARGIN_MARKET_ID}
        payload = self._request_json(
            "POST",
            f"/api/v1.0/sim-trade/{acc_id}/orders/{order_id}/cancel",
            json_body=body,
            allow_retry=False,
        )
        return str((payload.get("data") or {}).get("order_id", order_id))
