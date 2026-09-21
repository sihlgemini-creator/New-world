"""Entry point: STGY-01 live monitoring loop.

Cycles the LangGraph pipeline during market hours (09:15-15:30 IST), one cycle
every POLL_SECONDS. The irreversible order_fire node pauses itself via
interrupt(); this loop surfaces the order plan, collects the operator
decision, and resumes the graph with Command(resume=<bool>).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252; we print IST/INR text
sys.stderr.reconfigure(encoding="utf-8")

from langgraph.types import Command

from stgy01 import runtime
from stgy01.checkpoint import build_checkpointer
from stgy01.config import Settings
from stgy01.graph import build_graph
from stgy01.market.mock import MockNiftyProvider
from stgy01.rag import store as rag_store
from stgy01.state import initial_state


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STGY-01 NIFTY credit-spread live monitor")
    p.add_argument("--cycles", type=int, default=5, help="monitoring cycles to run")
    p.add_argument("--no-sleep", action="store_true", help="skip the inter-cycle sleep")
    p.add_argument("--ignore-market-hours", action="store_true", help="force market_open=True (demos/tests)")
    p.add_argument("--scenario", default=None, help="override MOCK_SCENARIO (pass/fail_hawkeye/random/stale)")
    p.add_argument("--thread-id", default="stgy01-live", help="LangGraph checkpoint thread id")
    p.add_argument("--fresh", action="store_true", help="reset checkpointed state for the thread first")
    p.add_argument("--auto-approve", action="store_true", help="auto-approve the order_fire interrupt")
    p.add_argument("--cycle-timeout", type=float, default=300.0, help="max seconds per cycle before fail-safe halt (default 300)")
    return p.parse_args()


def print_cycle(values: dict) -> None:
    path = " -> ".join((values.get("decision_path") or [])[-4:])
    pos = values.get("position") or {}
    risk = values.get("risk") or {}
    print(
        f"[cycle {values.get('cycle', '?')}] {path} | "
        f"decision: {values.get('decision', '')} | "
        f"position: {'OPEN' if pos else '-'} | "
        f"daily pnl: {risk.get('daily_pnl', 0):+.0f} | "
        f"halted: {values.get('halted', False)}"
    )


def _has_pending_interrupt(values: dict) -> bool:
    """True when the graph paused at an interrupt() and awaits a resume."""
    interrupts = values.get("__interrupt__")
    return interrupts is not None and len(interrupts) > 0


async def _ask_operator(payload: dict, auto_approve: bool) -> bool:
    """Render the interrupt payload and return the operator's decision.

    input() is blocking, so it runs in a worker thread to keep the event
    loop free for graph tasks.
    """
    print("\n=== ORDER FIRE APPROVAL REQUIRED ===")
    print(
        f"  {payload.get('spread_type')}  short {payload.get('short_strike')} / "
        f"long {payload.get('long_strike')}  qty {payload.get('qty')}  "
        f"(spread value {payload.get('spread_value')})"
    )
    if auto_approve:
        print("Auto-approving (AUTO_APPROVE=1 / --auto-approve).")
        return True
    try:
        decision = await asyncio.to_thread(input, "Approve order fire? [y/n]: ")
        return decision.strip().lower().startswith("y")
    except EOFError:
        # No interactive stdin (e.g. background/CI run): fail safe — reject
        # the order instead of crashing the monitoring loop.
        print("No stdin available — auto-REJECTING order (fail-safe).")
        return False


async def run_cycle(graph, config: dict, auto_approve: bool, timeout: float = 300.0) -> dict:
    """Run one monitoring cycle with interrupt handling and a hang timeout."""

    async def _inner() -> dict:
        values = await graph.ainvoke({}, config)
        while _has_pending_interrupt(values):
            payload = values["__interrupt__"][0].value
            decision = await _ask_operator(payload, auto_approve)
            values = await graph.ainvoke(Command(resume=decision), config)
        return values

    try:
        return await asyncio.wait_for(_inner(), timeout=timeout)
    except asyncio.TimeoutError:
        # The cycle (or the operator decision) took too long. Fail safe:
        # reject any pending order so the graph is not left half-interrupted
        # (an interrupted graph cannot be re-invoked, only resumed), then halt.
        try:
            await graph.ainvoke(Command(resume=False), config)
        except Exception:
            pass
        return {
            "halted": True,
            "halt_reason": f"cycle_timeout (>{timeout:.0f}s)",
            "decision": "cycle timed out — order rejected, monitor halted",
            "decision_path": ["run_cycle:TIMEOUT"],
            "alerts": [f"CRITICAL: cycle exceeded {timeout:.0f}s — order rejected, halting"],
            "risk": {},
            "position": {},
        }


async def main_async() -> None:
    args = parse_args()

    settings = Settings()
    if args.scenario:
        settings.mock_scenario = args.scenario
    auto_approve = settings.auto_approve or args.auto_approve

    runtime.configure(
        settings=settings,
        provider=MockNiftyProvider(settings.mock_scenario),
        ignore_market_hours=args.ignore_market_hours,
    )

    seeded = rag_store.ensure_seeded(settings.chroma_dir)
    print(f"[setup] vector store ready ({seeded} curated rule chunks)")

    checkpointer, persistent = build_checkpointer(settings.database_url)
    print(f"[setup] checkpointer: {'Postgres (durable)' if persistent else 'MemorySaver (fallback)'}")

    graph = build_graph(checkpointer)
    config = {
        "configurable": {"thread_id": args.thread_id},
        "recursion_limit": 10000,
    }

    if args.fresh:
        graph.update_state(config, initial_state())
        print(f"[setup] checkpoint state reset for thread '{args.thread_id}'")

    for i in range(args.cycles):
        values = await run_cycle(graph, config, auto_approve, timeout=args.cycle_timeout)
        print_cycle(values)

        if values.get("halted"):
            print(f"[halt] {values.get('halt_reason')}")
            break
        if not values.get("market_open") and not args.ignore_market_hours:
            print("[stop] market closed.")
            break
        if i < args.cycles - 1 and not args.no_sleep:
            await asyncio.sleep(settings.poll_seconds)


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
