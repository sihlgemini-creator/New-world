"""Irreversible order-fire node — pauses for human approval via interrupt().

The gate lives inside the graph: interrupt() suspends the node and surfaces
the order plan to the caller, which resumes with Command(resume=<bool>) so the
operator's decision is injected at this exact point and checkpointed.
"""

from __future__ import annotations

import uuid

from langgraph.types import interrupt

from . import now_ist_iso


def order_fire(state: dict) -> dict:
    plan = state.get("option_plan") or {}
    qty = state.get("position_size", 0)
    risk = dict(state.get("risk") or {})

    # Suspends execution; Command(resume=<bool>) from the caller injects the
    # operator's decision here on resume.
    approved = bool(
        interrupt(
            {
                "action": "ORDER_FIRE",
                "message": "Approve order fire?",
                "spread_type": plan.get("spread_type"),
                "short_strike": plan.get("short_strike"),
                "long_strike": plan.get("long_strike"),
                "qty": qty,
                "spread_value": plan.get("spread_value"),
            }
        )
    )

    if not approved:
        order = {
            "order_id": f"ORD-{uuid.uuid4().hex[:8].upper()}",
            "legs": [
                {"strike": plan.get("short_strike"), "side": "SELL", "qty": qty},
                {"strike": plan.get("long_strike"), "side": "BUY", "qty": qty},
            ],
            "qty": qty,
            "status": "REJECTED",
        }
        return {
            "order": order,
            "trade_candidate": False,
            "approval": "pending",  # always reset after consuming
            "decision": "ORDER REJECTED by operator",
            "decision_path": ["order_fire:REJECTED"],
            "alerts": [f"ORDER REJECTED by operator ({order['order_id']})"],
            "audit_trail": [
                {"event": "ORDER_REJECTED", "order_id": order["order_id"], "at": now_ist_iso()}
            ],
        }

    # approved: mock fill.
    md = state.get("market_data") or {}
    order = {
        "order_id": f"ORD-{uuid.uuid4().hex[:8].upper()}",
        "legs": [
            {"strike": plan.get("short_strike"), "right": "SHORT", "qty": qty},
            {"strike": plan.get("long_strike"), "right": "LONG", "qty": qty},
        ],
        "qty": qty,
        "status": "FILLED",
        "fired_at": now_ist_iso(),
    }
    position = {
        "entry_spread_value": md.get("spread_value"),
        "entry_time": now_ist_iso(),
        "qty": qty,
        "spread_type": plan.get("spread_type"),
        "short_strike": plan.get("short_strike"),
        "long_strike": plan.get("long_strike"),
    }
    risk["open_positions"] = 1
    return {
        "order": order,
        "position": position,
        "risk": risk,
        "trade_candidate": False,
        "approval": "pending",  # always reset after consuming
        "decision": (
            f"ORDER FIRED {order['order_id']}: {plan.get('spread_type')} "
            f"{plan.get('short_strike')}/{plan.get('long_strike')} x {qty}"
        ),
        "decision_path": ["order_fire:FILLED"],
        "alerts": [
            f"ORDER FIRED {order['order_id']}: {plan.get('spread_type')} "
            f"{plan.get('short_strike')}/{plan.get('long_strike')} x {qty} @ {now_ist_iso()}"
        ],
        "audit_trail": [
            {"event": "ORDER_FILLED", "order_id": order["order_id"], "at": now_ist_iso()}
        ],
    }
