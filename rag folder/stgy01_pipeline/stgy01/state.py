"""LangGraph shared state schema for the STGY-01 monitoring pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict


class MonitorState(TypedDict, total=False):
    cycle: int
    timestamp: str  # ISO with IST offset
    market_open: bool
    market_data: dict  # serialized MarketSnapshot
    data_fresh: bool
    data_error: Optional[str]
    retrieved_rules: dict  # section_id -> list of chunk texts
    signal: dict  # {side, status: PENDING/CONFIRMED/DISCARDED, candles_checked, window_started_at}
    option_plan: dict  # {spread_type, short_strike, long_strike, short_premium, long_premium,
    #  gap_points, spread_value, initial_spread_value, target_spread_value,
    #  wait_started_at, status: WAITING_COMPRESSION/READY/CANCELLED/INVALID}
    hawkeye: dict  # {classification, score, hawkeye_intensity, normal_intensity, passed}
    win_rate: Optional[float]
    position_size: int
    trade_candidate: bool  # True when a fully validated trade awaits order_fire
    order: dict  # {order_id, legs, qty, status: PENDING/FILLED/REJECTED}
    approval: str  # "pending" | "approved" | "rejected" — consumed+reset by order_fire
    position: dict  # open position {entry_spread_value, entry_time, qty, spread_type,
    #  short_strike, long_strike} or {}
    pnl: dict  # {pct, rupees, event: NONE/TARGET_HIT/STOP_HIT/MIS_EXIT}
    risk: dict  # {daily_pnl, equity, peak_equity, drawdown_pct, open_positions, consecutive_losses}
    trade_history: list  # [{win: bool, pnl: float}] persisted across cycles via checkpointer
    decision: str  # latest node decision summary
    decision_path: Annotated[list, operator.add]
    alerts: Annotated[list, operator.add]
    alerts_emitted_count: int
    audit_trail: Annotated[list, operator.add]
    llm_rationale: Annotated[list, operator.add]
    halted: bool
    halt_reason: str
    max_cycles_per_invoke: int


def initial_state() -> dict:
    """Fresh-state seed used on first run (via the checkpointer thread)."""
    return {
        "cycle": 0,
        "risk": {
            "daily_pnl": 0.0,
            "equity": 400_000.0,
            "peak_equity": 400_000.0,
            "drawdown_pct": 0.0,
            "open_positions": 0,
            "consecutive_losses": 0,
        },
        "approval": "pending",
        "trade_history": [],
        "position": {},
        "max_cycles_per_invoke": 1,
        "decision_path": [],
        "alerts": [],
        "alerts_emitted_count": 0,
        "audit_trail": [],
        "llm_rationale": [],
        "halted": False,
        "halt_reason": "",
    }
