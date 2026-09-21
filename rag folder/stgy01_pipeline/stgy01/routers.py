"""Pure conditional-edge router functions. Each reads state only and returns
the name of the next node (or END sentinel handled by the graph)."""

from __future__ import annotations


def router_data_ingest(state: dict) -> str:
    if not state.get("data_fresh") or state.get("data_error"):
        return "halt"
    return "continue"


def router_signal_check(state: dict) -> str:
    if state.get("halted"):
        return "halt"
    status = (state.get("signal") or {}).get("status")
    if status == "CONFIRMED":
        return "pass"
    return "fail"  # NO_SIGNAL, PENDING, DISCARDED


def router_option_check(state: dict) -> str:
    if (state.get("option_plan") or {}).get("status") == "READY":
        return "pass"
    if state.get("halted"):
        return "halt"
    return "fail"  # WAITING_COMPRESSION / CANCELLED / INVALID


def router_hawkeye(state: dict) -> str:
    if (state.get("hawkeye") or {}).get("passed"):
        return "pass"
    if state.get("halted"):
        return "halt"
    return "fail"


def router_position_size(state: dict) -> str:
    if state.get("halted"):
        return "halt"
    return "continue"


def router_risk(state: dict) -> str:
    if state.get("halted"):
        return "halt"
    if state.get("trade_candidate"):
        return "continue"
    return "pnl"


def router_pnl(state: dict) -> str:
    if (state.get("pnl") or {}).get("event", "NONE") != "NONE":
        return "alert"
    return "audit"


def router_audit(state: dict) -> str:
    max_cycles = state.get("max_cycles_per_invoke", 1)
    if state.get("halted") or not state.get("market_open"):
        return "end"
    if state.get("cycle", 0) >= max_cycles:
        return "end"
    return "loop"
