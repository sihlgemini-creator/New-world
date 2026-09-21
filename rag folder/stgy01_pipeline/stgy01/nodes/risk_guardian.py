"""S7/S8: risk limits, capital constraints, and the halt decision."""

from __future__ import annotations

from .. import runtime
from ..constants import (
    BASE_CAPITAL,
    DAILY_MAX_LOSS,
    MAX_CAPITAL_UTILIZATION_PCT,
    MAX_DRAWDOWN_PCT,
    MAX_OPEN_POSITIONS,
)
from ..llm import make_rationale
from . import default_risk, now_ist


def _no_new_entries_cutoff():
    hh, mm = runtime.get_settings().no_new_entries_after.split(":")
    return now_ist().replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)


def risk_guardian(state: dict) -> dict:
    settings = runtime.get_settings()
    risk = {**default_risk(), **(state.get("risk") or {})}
    base = settings.base_capital or BASE_CAPITAL
    daily_pnl = risk.get("daily_pnl", 0.0)
    equity = base + daily_pnl
    peak = max(risk.get("peak_equity", base), equity)
    drawdown = (peak - equity) / peak if peak else 0.0
    risk.update(
        {
            "equity": round(equity, 2),
            "peak_equity": round(peak, 2),
            "drawdown_pct": round(drawdown, 6),
        }
    )

    candidate = bool(state.get("trade_candidate"))
    plan = state.get("option_plan") or {}
    qty = state.get("position_size", 0)
    alerts: list = []
    halt_reason = state.get("halt_reason", "")

    # --- Hard breaches -> HALT -------------------------------------------------
    if daily_pnl <= -DAILY_MAX_LOSS:
        halt_reason = f"daily loss {daily_pnl:.0f} breached limit -{DAILY_MAX_LOSS:.0f}"
    elif drawdown > MAX_DRAWDOWN_PCT:
        halt_reason = f"drawdown {drawdown:.1%} breached limit {MAX_DRAWDOWN_PCT:.0%}"
    elif risk.get("consecutive_losses", 0) >= settings.max_consecutive_losses:
        halt_reason = (
            f"consecutive losses {risk['consecutive_losses']} >= "
            f"{settings.max_consecutive_losses}"
        )

    if halt_reason:
        rationale = make_rationale(
            "risk_guardian",
            list(runtime.get_retriever().get_section("S7"))
            + list(runtime.get_retriever().get_section("S8")),
            {"decision": "HALT", "halt_reason": halt_reason, **risk},
        )
        return {
            "risk": risk,
            "halted": True,
            "halt_reason": halt_reason,
            "decision": f"RISK BREACH: {halt_reason}",
            "decision_path": ["risk_guardian:HALT"],
            "llm_rationale": [rationale],
        }

    # --- Candidate constraints -> alert + drop candidate (route pnl) -----------
    blocked_reason = None
    if candidate and risk.get("open_positions", 0) >= MAX_OPEN_POSITIONS:
        blocked_reason = (
            f"max {MAX_OPEN_POSITIONS} open position(s) already held; new candidate blocked"
        )
    elif candidate and plan:
        # Margin proxy: qty x (short_strike - long_strike); documented in README.
        margin = qty * abs(plan.get("short_strike", 0) - plan.get("long_strike", 0))
        if margin > MAX_CAPITAL_UTILIZATION_PCT * base:
            blocked_reason = (
                f"capital utilization proxy {margin:.0f} exceeds "
                f"{MAX_CAPITAL_UTILIZATION_PCT:.0%} of base capital"
            )
    elif candidate and now_ist() >= _no_new_entries_cutoff():
        blocked_reason = (
            f"new entries blocked after {settings.no_new_entries_after} IST"
        )

    if blocked_reason:
        alerts.append(f"RISK CONSTRAINT: {blocked_reason}")
        return {
            "risk": risk,
            "trade_candidate": False,
            "decision": blocked_reason,
            "decision_path": ["risk_guardian:BLOCKED"],
            "alerts": alerts,
        }

    if candidate:
        decision, path = "risk checks passed for trade candidate", "risk_guardian:PASS"
    else:
        decision, path = "risk nominal; no candidate", "risk_guardian:PASS"
    return {"risk": risk, "decision": decision, "decision_path": [path]}
