"""READ-ONLY live verification of the Saral TradeX integration.

Safe to run: it NEVER calls any order-modifying endpoint. It only exercises
Health, Login, UserProfile, ExchangeStatus, FundsReport, NetPositions,
OrderBook, TradeBook, Logout, plus a market-data WS subscription.

Prints PASS / FAIL / SKIP per step. Never prints secrets.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.tradex import (TradeXClient, TradeXNotConfiguredError,
                             TradeXError)
from adapters.market_data_ws import TradeXMarketDataFeed, parse_message

results = []


def report(step: str, outcome: str, detail: str = "") -> None:
    results.append((step, outcome, detail))
    print(f"[{outcome:4}] {step}" + (f" — {detail}" if detail else ""))


def main() -> int:
    print("=== TradeX READ-ONLY verification (monitor-only; no order calls) ===\n")

    from dotenv import load_dotenv
    load_dotenv()
    # --- config presence (never print values) ---
    for key in ("TRADEX_APP_KEY", "TRADEX_SECRET_KEY", "TRADEX_USER_ID",
                "TRADEX_SOURCE", "TRADEX_BASE_URL", "TRADEX_WS_URL"):
        present = bool(os.environ.get(key, "").strip())
        report(f"config {key}", "PASS" if present else "SKIP",
               "set" if present else "not configured")

    client = TradeXClient()
    feed = TradeXMarketDataFeed()

    def step(name, fn):
        try:
            data = fn()
            report(name, "PASS", _brief(data))
            return data
        except TradeXNotConfiguredError as exc:
            report(name, "SKIP", str(exc))
        except TradeXError as exc:
            report(name, "FAIL", str(exc))
        except Exception as exc:
            report(name, "FAIL", f"{exc.__class__.__name__}: {exc}")
        return None

    step("health", client.health)
    login = step("login", client.login)

    if login:
        step("user_profile", client.user_profile)
        step("exchange_status", client.exchange_status)
        step("funds_report", client.funds_report)
        step("net_positions", client.net_positions)
        step("order_book", client.order_book)
        step("trade_book", client.trade_book)
    else:
        for name in ("user_profile", "exchange_status", "funds_report",
                     "net_positions", "order_book", "trade_book"):
            report(name, "SKIP", "login not completed")

    # --- websocket market data ---
    if not feed.ws_url:
        report("ws connect", "SKIP", "TRADEX_WS_URL not configured")
    elif not client.authenticated:
        report("ws connect", "SKIP", "login required for apitoken")
    else:
        _run_ws_check(client, feed)

    if client.authenticated:
        step("logout", client.logout)

    print()
    counts = {}
    for _, outcome, _ in results:
        counts[outcome] = counts.get(outcome, 0) + 1
    print("Summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


def _brief(data) -> str:
    if isinstance(data, list):
        return f"{len(data)} record(s)"
    if isinstance(data, dict):
        keys = [k for k in data.keys() if k != "token"]
        return f"keys: {', '.join(keys[:8])}"
    return str(data)[:80]


def _run_ws_check(client: TradeXClient, feed: TradeXMarketDataFeed) -> None:
    # Test token: RELIANCE NseCm 2885 is a common scrip code; subscribe and
    # wait briefly for any quote. No order activity whatsoever.
    received = []

    async def _collect():
        import websockets
        url = f"{feed.ws_url}?apitoken={client.token}"
        async with websockets.connect(url, ping_interval=20) as ws:
            await ws.send(json.dumps({"a": "quote", "x": "NseCm", "v": [2885]}))
            deadline = time.time() + 15
            while time.time() < deadline and not received:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=5)
                except asyncio.TimeoutError:
                    continue
                if isinstance(msg, (bytes, bytearray)):
                    received.extend(parse_message(bytes(msg)))
            try:
                await ws.send(json.dumps({"a": "unsubscribe", "x": "NseCm",
                                          "v": [2885]}))
            except Exception:
                pass

    try:
        asyncio.run(_collect())
    except Exception as exc:
        report("ws connect", "FAIL", f"{exc.__class__.__name__}: {exc}")
        return
    report("ws connect", "PASS", "connected, subscribed NseCm:2885")
    if received:
        q = received[0]
        safe = {k: v for k, v in q.items() if k not in ("buy_depth", "sell_depth")}
        report("ws quote received", "PASS", json.dumps(safe, default=str)[:200])
    else:
        report("ws quote received", "FAIL",
               "no quote within 15s (market may be closed)")


if __name__ == "__main__":
    raise SystemExit(main())
