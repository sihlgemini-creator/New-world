"""TradeX WebSocket market-data feed — READ-ONLY.

Connects to ``TRADEX_WS_URL?apitoken=<JWT>``, subscribes with
``{"a": action, "x": exchange, "v": [tokens]}``, and parses the documented
binary LTP/Quote/FullQuote/Index structures (see
docs/TradeX_WebSocket_extracted.txt). If TRADEX_WS_URL is not configured the
feed stays honestly DISCONNECTED — no fake data is ever produced.
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

EPOCH_1980_OFFSET = 315532800  # seconds between 1970-01-01 and 1980-01-01

EXCHANGE_CODES = {
    1: "NseCm", 2: "NseFO", 4: "Bse", 8: "BseFO", 16: "NseCD", 32: "MCX",
    64: "Ncdex", 128: "BseCD", 512: "NseCO", 2048: "BseCO",
}

TCODE_LTP = 1
TCODE_QUOTE = 2
TCODE_FULL = 3
TCODE_INDEX = 4
TCODE_GENERAL = 30

_LTP_LEN = 16
_QUOTE_LEN = 60
_FULL_LEN = 256
_INDEX_LEN = 32
_GENERAL_LEN = 534


def price_divider(exchange: str) -> float:
    """Per docs: divide by 10000 for currency exchanges, 100 otherwise."""
    if exchange in ("NseCD", "BseCD", "NseCO"):
        return 10000.0
    return 100.0


def _lut_to_epoch(lut_1980: int) -> Optional[float]:
    if not lut_1980:
        return None
    return float(lut_1980) + EPOCH_1980_OFFSET


def parse_message(payload: bytes) -> List[dict]:
    """Parse a (possibly multi-structure) binary WS payload.

    Returns a list of quote dicts keyed per the documented structures.
    """
    quotes: List[dict] = []
    buf = memoryview(payload)
    pos = 0
    while pos + 2 <= len(buf):
        tcode = struct.unpack_from("<h", buf, pos)[0]
        if tcode == TCODE_LTP and pos + _LTP_LEN <= len(buf):
            tcode, exch, token, ltp, close = struct.unpack_from("<hhiii", buf, pos)
            ex = EXCHANGE_CODES.get(exch, str(exch))
            d = price_divider(ex)
            quotes.append({
                "type": "ltp", "exchange": ex, "token": token,
                "ltp": ltp / d, "close": close / d,
                "exchange_ts": None, "received_ts": time.time(),
            })
            pos += _LTP_LEN
        elif tcode == TCODE_QUOTE and pos + _QUOTE_LEN <= len(buf):
            (tcode, exch, token, ltp, ltq, atp, vol, bid, ask, bid_q, ask_q,
             o, h, lo, c, lut) = struct.unpack_from("<hhiiiiiiiiiiiiii", buf, pos)
            ex = EXCHANGE_CODES.get(exch, str(exch))
            d = price_divider(ex)
            quotes.append({
                "type": "quote", "exchange": ex, "token": token,
                "ltp": ltp / d, "ltq": ltq, "atp": atp / d, "volume": vol,
                "bid": bid / d, "ask": ask / d, "bid_qty": bid_q,
                "ask_qty": ask_q, "open": o / d, "high": h / d, "low": lo / d,
                "close": c / d,
                "exchange_ts": _lut_to_epoch(lut), "received_ts": time.time(),
            })
            pos += _QUOTE_LEN
        elif tcode == TCODE_FULL and pos + _FULL_LEN <= len(buf):
            (tcode, exch, token, ltp, ltq, atp, vol, tbq, tsq,
             o, h, lo, c, ltt, oi, hoi, loi, lut) = struct.unpack_from(
                "<hhiiqiqqqiiii iqqqi".replace(" ", ""), buf, pos)
            ex = EXCHANGE_CODES.get(exch, str(exch))
            d = price_divider(ex)
            buy_depth, sell_depth = [], []
            dpos = pos + 96
            for _ in range(5):
                q, p, n = struct.unpack_from("<qii", buf, dpos)
                buy_depth.append({"qty": q, "price": p / d, "orders": n})
                dpos += 16
            for _ in range(5):
                q, p, n = struct.unpack_from("<qii", buf, dpos)
                sell_depth.append({"qty": q, "price": p / d, "orders": n})
                dpos += 16
            quotes.append({
                "type": "full", "exchange": ex, "token": token,
                "ltp": ltp / d, "ltq": ltq, "atp": atp / d, "volume": vol,
                "total_buy_qty": tbq, "total_sell_qty": tsq,
                "open": o / d, "high": h / d, "low": lo / d, "close": c / d,
                "bid": buy_depth[0]["price"], "ask": sell_depth[0]["price"],
                "bid_qty": buy_depth[0]["qty"], "ask_qty": sell_depth[0]["qty"],
                "buy_depth": buy_depth, "sell_depth": sell_depth,
                "oi": oi,
                "exchange_ts": _lut_to_epoch(lut), "received_ts": time.time(),
            })
            pos += _FULL_LEN
        elif tcode == TCODE_INDEX and pos + _INDEX_LEN <= len(buf):
            tcode, exch, token, val, o, h, lo, c, lut = struct.unpack_from(
                "<hhiiiiiii", buf, pos)
            ex = EXCHANGE_CODES.get(exch, str(exch))
            quotes.append({
                "type": "index", "exchange": ex, "token": token,
                "ltp": val / 100.0, "open": o / 100.0, "high": h / 100.0,
                "low": lo / 100.0, "close": c / 100.0,
                "exchange_ts": _lut_to_epoch(lut), "received_ts": time.time(),
            })
            pos += _INDEX_LEN
        elif tcode == TCODE_GENERAL and pos + _GENERAL_LEN <= len(buf):
            client = bytes(buf[pos + 2:pos + 12]).split(b"\x00")[0].decode(
                "ascii", "replace")
            msg = bytes(buf[pos + 22:pos + _GENERAL_LEN]).split(b"\x00")[0].decode(
                "utf-8", "replace")
            quotes.append({"type": "general", "client": client, "message": msg,
                           "received_ts": time.time()})
            pos += _GENERAL_LEN
        else:
            # Unknown tcode or truncated structure: stop honestly.
            break
    return quotes


@dataclass
class FeedState:
    state: str = "DISCONNECTED"  # DISCONNECTED | CONNECTED | STALE
    last_error: Optional[str] = None
    connected_at: Optional[float] = None


class TradeXMarketDataFeed:
    """Async WS feed with reconnect/backoff, quote cache and callbacks."""

    def __init__(self, ws_url: Optional[str] = None,
                 stale_after: float = 10.0,
                 max_backoff: float = 60.0):
        self.ws_url = (ws_url if ws_url is not None
                       else os.environ.get("TRADEX_WS_URL", "")).strip()
        self.stale_after = stale_after
        self.max_backoff = max_backoff
        self.feed = FeedState()
        self._quotes: Dict[Tuple[str, int], dict] = {}
        self._subscriptions: List[Tuple[str, str, List[int]]] = []  # (action, x, v)
        self._callbacks: List[Callable[[dict], None]] = []
        self._token: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ registry

    def subscribe_quotes(self, exchange: str, tokens: List[int],
                         action: str = "quote") -> None:
        with self._lock:
            self._subscriptions.append((action, exchange, list(tokens)))

    def add_callback(self, cb: Callable[[dict], None]) -> None:
        with self._lock:
            self._callbacks.append(cb)

    def _emit(self, quote: dict) -> None:
        with self._lock:
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb(quote)
            except Exception:
                pass

    # ------------------------------------------------------------ state

    def status(self) -> dict:
        with self._lock:
            n = len(self._quotes)
        return {
            "state": self.state(),
            "ws_url_set": bool(self.ws_url),
            "subscribed": [
                {"action": a, "exchange": x, "tokens": v}
                for a, x, v in self._subscriptions
            ],
            "quotes_cached": n,
            "last_error": self.feed.last_error,
        }

    def state(self) -> str:
        if self.feed.state != "CONNECTED":
            return self.feed.state
        with self._lock:
            latest = max((q["received_ts"] for q in self._quotes.values()),
                         default=None)
        if latest is None:
            return "CONNECTED"  # connected, awaiting first tick
        if time.time() - latest > self.stale_after:
            return "STALE"
        return "CONNECTED"

    def is_healthy(self) -> bool:
        return self.state() == "CONNECTED"

    def latest_quotes(self) -> Dict[str, dict]:
        with self._lock:
            return {f"{ex}:{tok}": dict(q) for (ex, tok), q in self._quotes.items()}

    def get_quote(self, exchange: str, token: int) -> Optional[dict]:
        with self._lock:
            q = self._quotes.get((exchange, token))
            return dict(q) if q else None

    def handle_payload(self, payload: bytes) -> List[dict]:
        """Parse one payload, update cache, emit callbacks. Returns quotes."""
        quotes = parse_message(payload)
        with self._lock:
            for q in quotes:
                if "token" in q:
                    self._quotes[(q["exchange"], q["token"])] = q
        for q in quotes:
            self._emit(q)
        return quotes

    # ------------------------------------------------------------ lifecycle

    def start(self, token: Optional[str] = None) -> dict:
        """Start the background feed thread. Honest result dict."""
        if token:
            self._token = token
        if not self.ws_url:
            self.feed.state = "DISCONNECTED"
            self.feed.last_error = "TRADEX_WS_URL not configured"
            return {"ok": False, "state": "DISCONNECTED",
                    "error": "TRADEX_WS_URL not configured"}
        if not self._token:
            self.feed.state = "DISCONNECTED"
            self.feed.last_error = "no apitoken — login first"
            return {"ok": False, "state": "DISCONNECTED",
                    "error": "no apitoken — login first"}
        if self._thread and self._thread.is_alive():
            return {"ok": True, "state": self.feed.state}
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True,
                                        name="tradex-ws-feed")
        self._thread.start()
        return {"ok": True, "state": self.feed.state}

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        self.feed.state = "DISCONNECTED"

    def _run_loop(self) -> None:
        try:
            asyncio.run(self._async_loop())
        except Exception as exc:  # never let the thread die silently
            self.feed.state = "DISCONNECTED"
            self.feed.last_error = f"{exc.__class__.__name__}: {exc}"

    async def _async_loop(self) -> None:
        import websockets  # imported lazily so the module loads without it
        backoff = 1.0
        url = f"{self.ws_url}?apitoken={self._token}"
        while not self._stop.is_set():
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    self.feed.state = "CONNECTED"
                    self.feed.last_error = None
                    self.feed.connected_at = time.time()
                    backoff = 1.0
                    with self._lock:
                        subs = list(self._subscriptions)
                    for action, x, v in subs:
                        await ws.send(json.dumps({"a": action, "x": x, "v": v}))
                    async for message in ws:
                        if self._stop.is_set():
                            break
                        if isinstance(message, (bytes, bytearray)):
                            self.handle_payload(bytes(message))
            except Exception as exc:
                self.feed.state = "DISCONNECTED"
                self.feed.last_error = f"{exc.__class__.__name__}: {exc}"
            if self._stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self.max_backoff)
        self.feed.state = "DISCONNECTED"
