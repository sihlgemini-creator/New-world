"""Market-data health state machine fed by the TradeX WS feed.

States: DISCONNECTED / CONNECTED / STALE. The strategy engine must refuse new
orders whenever :meth:`MarketState.allows_trading` is False.
"""
from __future__ import annotations

import threading
import time
from typing import Optional


class MarketState:
    DISCONNECTED = "DISCONNECTED"
    CONNECTED = "CONNECTED"
    STALE = "STALE"

    def __init__(self, feed=None, stale_after: float = 10.0):
        self._feed = feed
        self.stale_after = stale_after
        self._state = self.DISCONNECTED
        self._last_quote_ts: Optional[float] = None
        self._lock = threading.Lock()

    def attach_feed(self, feed) -> None:
        self._feed = feed

    def on_quote(self, quote: dict) -> None:
        """Feed callback: any received quote marks data fresh."""
        with self._lock:
            self._last_quote_ts = time.time()
            if self._state == self.STALE:
                self._state = self.CONNECTED

    def on_disconnect(self, error: Optional[str] = None) -> None:
        with self._lock:
            self._state = self.DISCONNECTED

    def refresh(self) -> str:
        """Recompute the state from the feed (if attached) and staleness."""
        with self._lock:
            if self._feed is not None:
                feed_state = self._feed.state()
                if feed_state == self.DISCONNECTED:
                    self._state = self.DISCONNECTED
                    return self._state
                if self._state == self.DISCONNECTED:
                    self._state = self.CONNECTED
            if self._state == self.DISCONNECTED:
                return self._state
            if self._last_quote_ts is not None and \
                    time.time() - self._last_quote_ts > self.stale_after:
                self._state = self.STALE
            return self._state

    def state(self) -> str:
        return self.refresh()

    def is_healthy(self) -> bool:
        return self.refresh() == self.CONNECTED

    def allows_trading(self) -> bool:
        """Strategy gate: no new orders unless market data is healthy."""
        return self.is_healthy()
