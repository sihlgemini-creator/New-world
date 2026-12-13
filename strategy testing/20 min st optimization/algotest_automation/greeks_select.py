"""Delta-based strike selection — pure functions, no browser dependency.

Rules (spec sections 4-6):
- BUY signal  -> PE spread: SELL put at delta closest to -0.35, BUY put at -0.15
- SELL signal -> CE spread: SELL call at delta closest to +0.35, BUY call at +0.15
- Selection minimizes |actual_delta - target_delta| over one chain snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class ChainRow:
    strike: float
    call_delta: float | None
    put_delta: float | None
    call_ltp: float | None
    put_ltp: float | None


@dataclass
class Leg:
    strike: float
    delta: float
    target_delta: float
    deviation: float
    premium: float | None
    action: str


def option_type_for(direction: str) -> str:
    """BUY signal -> PE spread (sell puts); SELL signal -> CE spread."""
    return "PE" if direction.upper() == "BUY" else "CE"


def select_leg(chain: List[ChainRow], option_type: str, target_abs_delta: float,
               action: str) -> Leg | None:
    """Pick the strike whose delta is closest to the target (sign-aware:
    puts use their negative delta, calls their positive delta)."""
    target = -abs(target_abs_delta) if option_type == "PE" else abs(target_abs_delta)
    best, best_dist = None, float("inf")
    for row in chain:
        delta = row.put_delta if option_type == "PE" else row.call_delta
        if delta is None:
            continue
        dist = abs(delta - target)
        if dist < best_dist - 1e-12:          # strict < keeps first strike on ties
            best, best_dist = row, dist
    if best is None:
        return None
    delta = best.put_delta if option_type == "PE" else best.call_delta
    premium = best.put_ltp if option_type == "PE" else best.call_ltp
    return Leg(strike=best.strike, delta=delta, target_delta=target,
               deviation=round(dist, 4), premium=premium, action=action)


def build_spread(chain: List[ChainRow], direction: str,
                 sell_target: float = 0.35, buy_target: float = 0.15):
    """Returns (option_type, sell_leg, buy_leg). SELL leg is always first."""
    otype = option_type_for(direction)
    sell_leg = select_leg(chain, otype, sell_target, "SELL")
    buy_leg = select_leg(chain, otype, buy_target, "BUY")
    return otype, sell_leg, buy_leg
