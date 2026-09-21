"""Graph node implementations.

Shared small helpers live here so individual node modules stay focused.
Every node returns a partial state dict and appends to ``decision_path``.
"""

from __future__ import annotations

from datetime import datetime

from ..constants import (
    IST,
    MARKET_CLOSE_HOUR,
    MARKET_CLOSE_MINUTE,
    MARKET_OPEN_HOUR,
    MARKET_OPEN_MINUTE,
)


def now_ist() -> datetime:
    return datetime.now(IST)


def now_ist_iso() -> str:
    return now_ist().isoformat()


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def is_market_open(now: datetime | None = None) -> bool:
    now = now or now_ist()
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    minutes = now.hour * 60 + now.minute
    return (MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE) <= minutes <= (
        MARKET_CLOSE_HOUR * 60 + MARKET_CLOSE_MINUTE
    )


def default_risk() -> dict:
    return {
        "daily_pnl": 0.0,
        "equity": 400_000.0,
        "peak_equity": 400_000.0,
        "drawdown_pct": 0.0,
        "open_positions": 0,
        "consecutive_losses": 0,
    }
