"""LangGraph wiring for the STGY-01 monitoring pipeline.

The irreversible ``order_fire`` node gates itself with interrupt(), so no
static breakpoint is needed at compile time: invoking the graph runs until the
operator approval pause, and the caller resumes with Command(resume=<bool>).
The loop-back edge from ``audit_logger`` to ``data_ingest`` honors
``max_cycles_per_invoke`` so one invocation is one monitoring cycle by default
while the external loop in ``run_monitor.py`` drives cadence.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes.alert_emitter import alert_emitter
from .nodes.audit_logger import audit_logger
from .nodes.data_ingest import data_ingest
from .nodes.halt import halt
from .nodes.hawkeye_filter import hawkeye_filter
from .nodes.option_validator import option_validator
from .nodes.order_fire import order_fire
from .nodes.pnl_monitor import pnl_monitor
from .nodes.position_sizing import position_sizing
from .nodes.rag_retrieve import rag_retrieve
from .nodes.risk_guardian import risk_guardian
from .nodes.signal_validator import signal_validator
from .routers import (
    router_audit,
    router_data_ingest,
    router_hawkeye,
    router_option_check,
    router_pnl,
    router_position_size,
    router_risk,
    router_signal_check,
)
from .state import MonitorState


def build_graph(checkpointer=None):
    g = StateGraph(MonitorState)

    g.add_node("data_ingest", data_ingest)
    g.add_node("rag_retrieve", rag_retrieve)
    g.add_node("signal_validator", signal_validator)
    g.add_node("option_validator", option_validator)
    g.add_node("hawkeye_filter", hawkeye_filter)
    g.add_node("position_sizing", position_sizing)
    g.add_node("risk_guardian", risk_guardian)
    g.add_node("order_fire", order_fire)
    g.add_node("pnl_monitor", pnl_monitor)
    g.add_node("alert_emitter", alert_emitter)
    g.add_node("audit_logger", audit_logger)
    g.add_node("halt", halt)

    g.add_edge(START, "data_ingest")
    g.add_conditional_edges("data_ingest", router_data_ingest, {"continue": "rag_retrieve", "halt": "halt"})
    g.add_edge("rag_retrieve", "signal_validator")
    g.add_conditional_edges("signal_validator", router_signal_check, {"pass": "option_validator", "fail": "risk_guardian", "halt": "halt"})
    g.add_conditional_edges("option_validator", router_option_check, {"pass": "hawkeye_filter", "fail": "risk_guardian", "halt": "halt"})
    g.add_conditional_edges("hawkeye_filter", router_hawkeye, {"pass": "position_sizing", "fail": "risk_guardian", "halt": "halt"})
    g.add_conditional_edges("position_sizing", router_position_size, {"continue": "risk_guardian", "halt": "halt"})
    g.add_conditional_edges("risk_guardian", router_risk, {"continue": "order_fire", "pnl": "pnl_monitor", "halt": "alert_emitter"})
    g.add_edge("order_fire", "pnl_monitor")
    g.add_conditional_edges("pnl_monitor", router_pnl, {"alert": "alert_emitter", "audit": "audit_logger"})
    g.add_edge("alert_emitter", "audit_logger")
    g.add_edge("halt", "alert_emitter")
    g.add_conditional_edges("audit_logger", router_audit, {"loop": "data_ingest", "end": END})

    return g.compile(checkpointer=checkpointer)
