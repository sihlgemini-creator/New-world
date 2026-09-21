"""S1/S2: validate the held 30m signal against the 10m Supertrend window."""

from __future__ import annotations

from .. import runtime
from ..constants import CONFIRMATION_CANDLES
from ..llm import make_rationale
from . import now_ist_iso

_EXPECTED_COLOR = {"BUY": "GREEN", "SELL": "RED"}


def _rationale(signal, current_color):
    rules = list(runtime.get_retriever().get_section("S1")) + list(
        runtime.get_retriever().get_section("S2")
    )
    return make_rationale(
        "signal_validator",
        rules,
        {
            "decision": signal.get("status"),
            "side": signal.get("side"),
            "supertrend_color": current_color,
            "candles_checked": signal.get("candles_checked"),
            "confirmation_candles": CONFIRMATION_CANDLES,
        },
    )


def signal_validator(state: dict) -> dict:
    md = state.get("market_data") or {}
    side = md.get("signal_30m")
    signal = dict(state.get("signal") or {})

    if side not in ("BUY", "SELL"):
        signal = {"side": None, "status": "NO_SIGNAL", "candles_checked": 0}
        return {
            "signal": signal,
            "decision": "no 30m signal",
            "decision_path": ["signal_validator:FAIL"],
        }

    candles = md.get("candles_10m") or []
    current_color = candles[-1]["supertrend"] if candles else None

    # New signal (or side flipped): start a fresh confirmation window.
    if signal.get("status") not in ("PENDING", "CONFIRMED") or signal.get("side") != side:
        signal = {
            "side": side,
            "status": "PENDING",
            "candles_checked": 0,
            "window_started_at": now_ist_iso(),
        }

    if signal["status"] == "PENDING":
        if current_color == _EXPECTED_COLOR[side]:
            signal["status"] = "CONFIRMED"
        else:
            signal["candles_checked"] = signal.get("candles_checked", 0) + 1
            if signal["candles_checked"] >= CONFIRMATION_CANDLES:
                signal["status"] = "DISCARDED"

    if signal["status"] == "CONFIRMED":
        result = {
            "signal": signal,
            "decision": f"30m {side} signal CONFIRMED by 10m Supertrend ({current_color})",
            "decision_path": ["signal_validator:PASS"],
        }
    else:
        result = {
            "signal": signal,
            "decision": f"signal {signal['status']} ({signal.get('candles_checked', 0)}/{CONFIRMATION_CANDLES} candles)",
            "decision_path": ["signal_validator:FAIL"],
        }
    result["llm_rationale"] = [_rationale(signal, current_color)]
    return result
