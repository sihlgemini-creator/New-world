"""End-to-end graph tests: MemorySaver, mock provider injected via runtime."""

import asyncio
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from stgy01 import runtime
from stgy01.graph import build_graph
from stgy01.market.mock import MockNiftyProvider


def _fresh_config():
    return {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}


def _invoke(graph, payload, config):
    """Run one graph invocation (data_ingest is an async node)."""
    return asyncio.run(graph.ainvoke(payload, config))


def _drive(graph, config, max_steps=10, auto_approve=True):
    """Run cycles until the order is FILLED / halted / steps exhausted.

    Resumes order_fire interrupts with Command(resume=<bool>).
    Returns final state values.
    """
    for _ in range(max_steps):
        values = _invoke(graph, {}, config)
        while values.get("__interrupt__"):
            values = _invoke(graph, Command(resume=auto_approve), config)
        if (values.get("order") or {}).get("status") == "FILLED" or values.get("halted"):
            return values
    return graph.get_state(config).values


def test_pass_scenario_full_chain_to_filled_order():
    runtime.configure(provider=MockNiftyProvider("pass"), ignore_market_hours=True)
    graph = build_graph(MemorySaver())
    config = _fresh_config()

    values = _drive(graph, config)

    assert values["order"]["status"] == "FILLED"
    assert values["position"], "open position expected after fill"
    assert values["position"]["qty"] == values["order"]["qty"]
    path = values["decision_path"]
    for step in ("signal_validator:PASS", "option_validator:PASS",
                 "hawkeye_filter:PASS", "position_sizing:PASS",
                 "risk_guardian:PASS", "order_fire:FILLED"):
        assert step in path, f"missing {step} in {path}"
    assert values["risk"]["open_positions"] == 1
    assert values["approval"] == "pending"  # consumed and reset
    assert values["trade_candidate"] is False


def test_stale_scenario_halts():
    runtime.configure(provider=MockNiftyProvider("stale"), ignore_market_hours=True)
    graph = build_graph(MemorySaver())
    config = _fresh_config()

    _invoke(graph, {}, config)
    values = graph.get_state(config).values

    assert values["halted"] is True
    assert "stale" in values["halt_reason"]
    assert "halt" in values["decision_path"]


def test_fail_hawkeye_never_fires_order():
    runtime.configure(provider=MockNiftyProvider("fail_hawkeye"), ignore_market_hours=True)
    graph = build_graph(MemorySaver())
    config = _fresh_config()

    values = _drive(graph, config, max_steps=6)

    assert not (values.get("order") or {}).get("status") == "FILLED"
    assert "hawkeye_filter:FAIL" in values["decision_path"]
    assert "order_fire" not in " ".join(values["decision_path"])
    snapshot = graph.get_state(config)
    assert not (snapshot.next and "order_fire" in snapshot.next)


def test_rejected_approval_marks_order_rejected():
    runtime.configure(provider=MockNiftyProvider("pass"), ignore_market_hours=True)
    graph = build_graph(MemorySaver())
    config = _fresh_config()

    values = _drive(graph, config, auto_approve=False)

    assert values["order"]["status"] == "REJECTED"
    assert "order_fire:REJECTED" in values["decision_path"]
    assert values["approval"] == "pending"
    assert values.get("position", {}) == {}


def test_pnl_target_hit_closes_position_and_updates_history():
    runtime.configure(provider=MockNiftyProvider("pass"), ignore_market_hours=True)
    graph = build_graph(MemorySaver())
    config = _fresh_config()

    values = _drive(graph, config, max_steps=10)
    # Keep cycling after the fill: the mock spread keeps drifting down past +0.30%.
    for _ in range(6):
        if not values.get("position"):
            break
        _invoke(graph, {}, config)
        values = graph.get_state(config).values

    assert values["pnl"]["event"] == "TARGET_HIT"
    assert values["position"] == {}
    assert values["risk"]["open_positions"] == 0
    assert len(values["trade_history"]) == 1
    assert values["trade_history"][0]["win"] is True
