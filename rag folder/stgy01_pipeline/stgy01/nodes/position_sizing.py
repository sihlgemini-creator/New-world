"""S6: Kelly-style position sizing from the rolling 15-trade win rate."""

from __future__ import annotations

from ..constants import (
    SIZE_DEFAULT_QTY,
    SIZE_HIGH_QTY,
    SIZE_HIGH_WIN_RATE,
    SIZE_LOW_QTY,
    SIZE_MID_QTY,
    WIN_RATE_WINDOW,
)

# Win rate 37-60% -> 265. The 35-37% band is unspecified in the document and is
# treated as 125 (conservative); see README design decisions.
SIZE_MID_WIN_RATE_BOUNDARY = 0.37


def _size_for(win_rate):
    if win_rate > SIZE_HIGH_WIN_RATE:
        return SIZE_HIGH_QTY
    if win_rate >= SIZE_MID_WIN_RATE_BOUNDARY:
        return SIZE_MID_QTY
    return SIZE_LOW_QTY


def position_sizing(state: dict) -> dict:
    history = list(state.get("trade_history") or [])[-WIN_RATE_WINDOW:]
    if history:
        wins = sum(1 for t in history if t.get("win"))
        win_rate = wins / len(history)
        qty = _size_for(win_rate)
    else:
        win_rate = None
        qty = SIZE_DEFAULT_QTY  # no trade history -> documented default

    return {
        "win_rate": win_rate,
        "position_size": qty,
        "trade_candidate": True,
        "decision": (
            f"position size {qty}"
            + (f" (win rate {win_rate:.0%} over last {len(history)} trades)" if win_rate is not None else " (no trade history, default)")
        ),
        "decision_path": ["position_sizing:PASS"],
    }
