"""Append a durable audit record (in-state trail + logs/audit.jsonl)."""

from __future__ import annotations

import json

from .. import runtime


def audit_logger(state: dict) -> dict:
    path = list(state.get("decision_path") or [])
    entry = {
        "cycle": state.get("cycle", 0),
        "timestamp": state.get("timestamp"),
        "decision": state.get("decision", ""),
        "decision_path_tail": path[-4:],
        "halted": bool(state.get("halted")),
        "position_open": bool(state.get("position")),
        "daily_pnl": (state.get("risk") or {}).get("daily_pnl", 0.0),
    }

    logs_dir = runtime.get_settings().logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    with open(logs_dir / "audit.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")

    return {
        "audit_trail": [entry],
        "decision_path": ["audit_logger"],
    }
