"""Market-data / execution provider protocol.

The bot only talks to this interface; `paper.PaperProvider` is the working
default (simulated live feed + simulated fills). `fyers.FyersProvider` is the
real-broker adapter skeleton to fill in with live credentials.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from ..ist import now_ist


class MarketProvider(Protocol):
    def now(self) -> datetime:
        """The provider's clock (real time, or simulated time in fast mode)."""
        ...

    def candles_2m(self, now: datetime) -> list[dict]:
        """All completed 2M bars up to `now` (dicts: ts/open/high/low/close)."""
        ...

    def candles_10m(self, now: datetime) -> list[dict]:
        """All completed 10M bars up to `now` (session-anchored 09:15...)."""
        ...

    def candles_15m(self, now: datetime) -> list[dict]:
        """All completed 15M bars up to `now`."""
        ...

    def spot(self, now: datetime) -> float:
        ...

    def option_chain(self, spot: float, now: datetime) -> list[dict]:
        """[{strike, right (PE|CE), premium, delta}] around the spot."""
        ...

    def execute(self, legs: list[dict], qty: int, tag: str, now: datetime) -> dict:
        """Place the order; returns {order_id, status, legs, qty}."""
        ...


def live_clock() -> datetime:
    return now_ist()
