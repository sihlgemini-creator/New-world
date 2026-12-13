"""In-memory latest-quote store shared by the paper feed and the API.

Everything here is SIMULATED (paper) data — never a real market price.
"""

from __future__ import annotations

from typing import Dict, Optional

SPREAD = 0.05

# symbol -> {"ltp": float, "bid": float, "ask": float, "simulated": True}
QUOTES: Dict[str, dict] = {}


def set_ltp(symbol: str, ltp: float) -> dict:
    quote = {
        "ltp": round(ltp, 2),
        "bid": round(ltp - SPREAD, 2),
        "ask": round(ltp + SPREAD, 2),
        "simulated": True,
    }
    QUOTES[symbol] = quote
    return quote


def get(symbol: str) -> Optional[dict]:
    return QUOTES.get(symbol)


def all_quotes() -> Dict[str, dict]:
    return dict(QUOTES)


def clear() -> None:
    QUOTES.clear()
