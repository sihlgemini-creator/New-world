"""Terminal halt node: freeze trading and notify the owner via the alert emitter."""

from __future__ import annotations


def halt(state: dict) -> dict:
    reason = (
        state.get("halt_reason")
        or state.get("data_error")
        or state.get("decision")
        or "unspecified halt condition"
    )
    alert = f"TRADING HALTED: {reason} — notifying owner"
    return {
        "halted": True,
        "halt_reason": reason,
        "trade_candidate": False,
        "decision": f"HALTED: {reason}",
        "decision_path": ["halt"],
        "alerts": [alert],
    }
