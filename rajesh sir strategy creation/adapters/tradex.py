"""Saral TradeX REST API client — MONITOR-ONLY by default.

ABSOLUTE RULE: this module never calls order-modifying endpoints unless the
module-level flag ``LIVE_TRADING_ENABLED`` is explicitly set to True. It is
False and must stay False. All order methods raise ``LiveTradingDisabledError``.

Credentials are loaded from environment (via python-dotenv) and are NEVER
printed or logged.

Docs: docs/TradeX_API_extracted.txt
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------- safety flag
LIVE_TRADING_ENABLED = False  # DO NOT SET True — monitor-only system

API_VERSION = "1"
DEFAULT_TIMEOUT = 10.0


class TradeXError(Exception):
    """Base error for the TradeX client."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class TradeXNotConfiguredError(TradeXError):
    """Raised when TRADEX_BASE_URL (or credentials) are not configured."""


class TradeXAuthError(TradeXError):
    """401 / authentication failure."""


class LiveTradingDisabledError(TradeXError):
    """Raised by every order-modifying method while monitor-only is on."""


class TradeXClient:
    """REST client for the Saral TradeX API.

    Connection state is tracked honestly: ``authenticated`` is True only after
    a real successful login; ``last_error`` carries the most recent failure.
    """

    def __init__(self, base_url: Optional[str] = None,
                 user_id: Optional[str] = None,
                 app_key: Optional[str] = None,
                 secret_key: Optional[str] = None,
                 source: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT):
        self.base_url = (base_url if base_url is not None
                         else os.environ.get("TRADEX_BASE_URL", "")).strip().rstrip("/")
        self.user_id = user_id if user_id is not None else os.environ.get("TRADEX_USER_ID", "")
        self._app_key = app_key if app_key is not None else os.environ.get("TRADEX_APP_KEY", "")
        self._secret_key = secret_key if secret_key is not None else os.environ.get("TRADEX_SECRET_KEY", "")
        self.source = source if source is not None else os.environ.get("TRADEX_SOURCE", "")
        self.timeout = timeout
        self.token: Optional[str] = None
        self.authenticated = False
        self.last_error: Optional[str] = None
        self._session = requests.Session()
        self._lock = threading.Lock()

    # ------------------------------------------------------------ plumbing

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def status(self) -> Dict[str, Any]:
        return {
            "configured": self.configured,
            "base_url_set": self.configured,
            "authenticated": self.authenticated,
            "user_id": self.user_id or None,
            "last_error": self.last_error,
            "live_trading_enabled": LIVE_TRADING_ENABLED,
        }

    def _require_configured(self) -> None:
        if not self.base_url:
            raise TradeXNotConfiguredError(
                "TRADEX_BASE_URL not configured — broker has not provided the "
                "host URL yet. Set it in .env to enable TradeX API calls.")

    def _require_auth(self) -> None:
        if not self.authenticated or not self.token:
            raise TradeXAuthError("Not authenticated — call login() first.")

    def _url(self, path: str) -> str:
        return f"{self.base_url}/TradeXApi/v{API_VERSION}/{path}"

    def _handle_envelope(self, resp: requests.Response) -> Any:
        """Parse the standard {status, message, data} envelope."""
        try:
            body = resp.json()
        except ValueError:
            raise TradeXError(
                f"Non-JSON response (HTTP {resp.status_code})", resp.status_code)
        status = body.get("status", resp.status_code)
        message = body.get("message", "")
        if resp.status_code == 401 or status == 401:
            self.authenticated = False
            raise TradeXAuthError(message or "Unauthorized", 401)
        if resp.status_code >= 400 or (isinstance(status, int) and status >= 400):
            raise TradeXError(message or f"API error {status}", status)
        return body.get("data")

    def _post(self, path: str, json_body: Optional[dict] = None,
              params: Optional[dict] = None, auth: bool = True) -> Any:
        self._require_configured()
        if auth:
            self._require_auth()
        headers = {}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            resp = self._session.post(self._url(path), json=json_body,
                                      params=params, headers=headers,
                                      timeout=self.timeout)
        except requests.RequestException as exc:
            self.last_error = f"connection error: {exc.__class__.__name__}"
            raise TradeXError(f"Connection error calling {path}: "
                              f"{exc.__class__.__name__}") from exc
        return self._handle_envelope(resp)

    def _get(self, path: str, auth: bool = False) -> Any:
        self._require_configured()
        headers = {}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            resp = self._session.get(self._url(path), headers=headers,
                                     timeout=self.timeout)
        except requests.RequestException as exc:
            self.last_error = f"connection error: {exc.__class__.__name__}"
            raise TradeXError(f"Connection error calling {path}: "
                              f"{exc.__class__.__name__}") from exc
        return self._handle_envelope(resp)

    # ------------------------------------------------------------ read-only API

    def health(self) -> Any:
        """GET /TradeXApi/v1/Health — no auth required."""
        self.last_error = None
        return self._get("Health")

    def login(self) -> Dict[str, Any]:
        """POST Login; stores the Bearer token on success."""
        self._require_configured()
        if not (self.user_id and self._app_key and self._secret_key and self.source):
            raise TradeXNotConfiguredError(
                "TradeX credentials incomplete — need TRADEX_USER_ID, "
                "TRADEX_APP_KEY, TRADEX_SECRET_KEY, TRADEX_SOURCE in .env")
        payload = {
            "user_id": self.user_id,
            "app_key": self._app_key,
            "secret_key": self._secret_key,
            "source": self.source,
        }
        try:
            data = self._post("Login", json_body=payload, auth=False)
        except TradeXError as exc:
            with self._lock:
                self.authenticated = False
                self.token = None
                self.last_error = str(exc)
            raise
        token = (data or {}).get("token")
        if not token:
            with self._lock:
                self.authenticated = False
                self.token = None
                self.last_error = "login response contained no token"
            raise TradeXError("Login succeeded but response has no token")
        with self._lock:
            self.token = token
            self.authenticated = True
            self.last_error = None
        return {
            "user_id": data.get("user_id"),
            "exchanges_allowed": data.get("exchanges_allowed"),
            "products_allowed": data.get("products_allowed"),
        }

    def logout(self) -> Any:
        self._require_auth()
        try:
            return self._post("Logout", params={"ClientID": self.user_id})
        finally:
            with self._lock:
                self.authenticated = False
                self.token = None

    def user_profile(self) -> Any:
        return self._post("UserProfile", params={"ClientID": self.user_id})

    def order_book(self, filter: str = "All") -> List[dict]:
        return self._post("OrderBook",
                          params={"ClientID": self.user_id, "Filter": filter})

    def order_status(self, exchange: str, code: str,
                     exchange_order_no: Optional[str] = None,
                     sender_order_no: Optional[int] = None) -> Any:
        return self._post("OrderStatus", json_body={
            "client": self.user_id,
            "exchange": exchange,
            "code": str(code),
            "exchange_order_no": exchange_order_no,
            "sender_order_no": sender_order_no,
        })

    def trade_book(self) -> List[dict]:
        return self._post("TradeBook", params={"ClientID": self.user_id})

    def order_history(self, exchange: str, code: str,
                      exchange_order_no: Optional[str] = None,
                      sender_order_no: Optional[int] = None) -> Any:
        return self._post("OrderHistory", json_body={
            "client": self.user_id,
            "exchange": exchange,
            "code": str(code),
            "exchange_order_no": exchange_order_no,
            "sender_order_no": sender_order_no,
        })

    def holdings(self) -> List[dict]:
        return self._post("Holdings", params={"ClientID": self.user_id})

    def net_positions(self, filter: str = "All") -> List[dict]:
        return self._post("NetPositions",
                          params={"ClientID": self.user_id, "Filter": filter})

    def funds_report(self) -> List[dict]:
        return self._post("FundsReport", params={"ClientID": self.user_id})

    def exchange_status(self) -> List[dict]:
        return self._post("ExchangeStatus", params={"ClientID": self.user_id})

    # ------------------------------------------------------------ blocked API

    def _blocked(self, endpoint: str):
        raise LiveTradingDisabledError(
            f"{endpoint} is DISABLED: this system is MONITOR-ONLY. "
            "Set adapters.tradex.LIVE_TRADING_ENABLED = True to enable "
            "(NOT permitted by current policy).")

    def place_order(self, **kwargs):
        self._blocked("NewOrder")

    def modify_order(self, **kwargs):
        self._blocked("ModifyOrder")

    def cancel_order(self, **kwargs):
        self._blocked("CancelOrder")

    def cancel_all_orders(self, **kwargs):
        self._blocked("CancelAllOrders")

    def new_gtt_order(self, **kwargs):
        self._blocked("NewGttOrder")

    def modify_gtt_order(self, **kwargs):
        self._blocked("ModifyGttOrder")

    def cancel_gtt_order(self, **kwargs):
        self._blocked("CancelGttOrder")

    def execute_basket(self, **kwargs):
        self._blocked("ExecuteBasket")

    def modify_product(self, **kwargs):
        self._blocked("ModifyProduct")
