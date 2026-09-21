"""S7: mark-to-market P&L monitoring with profit target / hard stop / MIS exit."""

from __future__ import annotations

from .. import runtime
from ..constants import HARD_STOP_PCT, MIS_SQUAREOFF_TIME, PROFIT_TARGET_PCT
from . import now_ist, now_ist_iso


def pnl_monitor(state: dict) -> dict:
    position = state.get("position") or {}
    risk = dict(state.get("risk") or {})
    history = list(state.get("trade_history") or [])

    if not position:
        return {
            "pnl": {"pct": 0.0, "rupees": 0.0, "event": "NONE"},
            "decision": "no open position",
            "decision_path": ["pnl_monitor:NONE"],
        }

    md = state.get("market_data") or {}
    current = md.get("spread_value")
    entry = position.get("entry_spread_value")
    qty = position.get("qty", 0)

    if current is None or entry in (None, 0):
        return {
            "pnl": {"pct": 0.0, "rupees": 0.0, "event": "NONE"},
            "decision": "pnl unavailable (missing spread values)",
            "decision_path": ["pnl_monitor:NONE"],
        }

    pnl_points = entry - current  # credit spread profits as its value falls
    pct = pnl_points / entry
    rupees = pnl_points * qty

    hh, mm = MIS_SQUAREOFF_TIME.split(":")
    mis_time = now_ist().replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)

    if pct >= PROFIT_TARGET_PCT:
        event = "TARGET_HIT"
    elif pct <= HARD_STOP_PCT:
        event = "STOP_HIT"
    elif not runtime.market_hours_ignored() and now_ist() >= mis_time:
        # MIS square-off only applies during real market hours; the
        # ignore_market_hours flag (demos/tests) suppresses it.
        event = "MIS_EXIT"
    else:
        event = "NONE"

    pnl = {"pct": round(pct, 6), "rupees": round(rupees, 2), "event": event}

    if event == "NONE":
        return {
            "pnl": pnl,
            "decision": f"position open: pnl {pct:+.2%} ({rupees:+.0f} INR)",
            "decision_path": ["pnl_monitor:HOLD"],
        }

    # Realize the position.
    risk["daily_pnl"] = round(risk.get("daily_pnl", 0.0) + rupees, 2)
    risk["open_positions"] = 0
    win = rupees > 0
    risk["consecutive_losses"] = 0 if win else risk.get("consecutive_losses", 0) + 1
    history.append({"win": win, "pnl": round(rupees, 2)})

    return {
        "pnl": pnl,
        "position": {},
        "risk": risk,
        "trade_history": history,
        "decision": (
            f"{event}: pnl {pct:+.2%} ({rupees:+.0f} INR) — position closed"
        ),
        "decision_path": [f"pnl_monitor:{event}"],
        "alerts": [
            f"PNL EVENT {event}: {pct:+.2%} ({rupees:+.0f} INR) on qty {qty} at {now_ist_iso()}"
        ],
    }
