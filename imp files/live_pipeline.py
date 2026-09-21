"""Live Pipeline Orchestrator — single-call entry point.

This module wires together the three independent engines:

    Hawkes Validation Engine  →  {trade_allowed, trade_category}
    Rolling Position Sizing Engine  →  total_qty (565 / 265 / 125)
    Quantity Allocation Engine  →  {passive_qty, bullbear_qty}
    Execution Engine  →  broker orders

It is intentionally thin: all decision logic stays in the underlying modules.
The Rolling Position Sizing Engine is still imported unchanged and still
returns only an integer quantity.
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from execution_engine import ExecutionEngine, OrderRequest
from quantity_allocation_engine import QuantityAllocation, allocate_quantity

# Rolling Position Sizing Engine — imported unchanged.
from rolling_position_sizing_engine import get_position_size

# Hawkes decision helper — import with fallback so this file can run even if
# the rest of the Hawkes project dependencies (storage.sqlite) are unavailable.
try:
    from hawkes_intensity_model import get_trade_decision
except Exception as exc:  # pragma: no cover - local smoke-test fallback
    logging.getLogger("LivePipeline").warning(
        "Could not import hawkes_intensity_model (%s); using minimal fallback decision helper.",
        exc,
    )

    PASSIVE_CATEGORY = "PASSIVE"
    PASSIVE_BULLBEAR_CATEGORY = "PASSIVE_BULLBEAR"

    def get_trade_decision(state: dict, trade_type: str = "STANDARD") -> dict:
        """Minimal fallback that mirrors the real helper's contract."""
        standard_pass = bool(state.get("standard_filter_pass", 0))
        bullbear_pass = bool(state.get("bullbear_filter_pass", 0))
        if not standard_pass:
            return {"trade_allowed": False, "trade_category": PASSIVE_CATEGORY}
        category = PASSIVE_BULLBEAR_CATEGORY if bullbear_pass else PASSIVE_CATEGORY
        return {"trade_allowed": True, "trade_category": category}


log = logging.getLogger("LivePipeline")

__all__ = ["process_signal", "PipelineResult"]


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------
class PipelineResult:
    """Structured result returned by ``process_signal``."""

    def __init__(
        self,
        allowed: bool,
        trade_category: str | None,
        total_quantity: int | None,
        allocation: QuantityAllocation | None,
        orders: list[OrderRequest],
        reason: str | None = None,
    ) -> None:
        self.allowed = allowed
        self.trade_category = trade_category
        self.total_quantity = total_quantity
        self.allocation = allocation
        self.orders = orders
        self.reason = reason

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "trade_category": self.trade_category,
            "total_quantity": self.total_quantity,
            "allocation": self.allocation.to_dict() if self.allocation else None,
            "orders": [asdict(o) for o in self.orders],
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Single-call pipeline
# ---------------------------------------------------------------------------
def process_signal(
    hawkes_state: dict,
    symbol: str = "NIFTY",
    side: str = "BUY",
    order_type: str = "MARKET",
) -> PipelineResult:
    """Run one signal through the complete pipeline.

    Parameters
    ----------
    hawkes_state
        Hawkes state dict. Must contain ``standard_filter_pass`` and
        ``bullbear_filter_pass`` keys (1/0 or True/False).
    symbol
        Instrument symbol.
    side
        "BUY" or "SELL".
    order_type
        Order type passed to the broker (default ``MARKET``).

    Returns
    -------
    PipelineResult
        Structured result with the allocation and any orders generated.
    """
    # 1. Hawkes Validation Engine → {trade_allowed, trade_category}
    decision = get_trade_decision(hawkes_state)
    log.info("Hawkes decision: %s", decision)

    if not decision["trade_allowed"]:
        log.info("Trade rejected by Hawkes; no orders generated.")
        return PipelineResult(
            allowed=False,
            trade_category=decision.get("trade_category"),
            total_quantity=None,
            allocation=None,
            orders=[],
            reason="Hawkes filter rejected the trade",
        )

    # 2. Rolling Position Sizing Engine → 565 / 265 / 125 (unchanged)
    total_qty = get_position_size()
    log.info("Rolling position size: %s", total_qty)

    # 3. Quantity Allocation Engine → passive / bullbear split
    allocation = allocate_quantity(
        total_quantity=total_qty,
        trade_category=decision["trade_category"],
    )

    # 4. Execution Engine → broker orders
    engine = ExecutionEngine()
    orders = engine.execute(
        allocation=allocation,
        symbol=symbol,
        side=side,
        order_type=order_type,
    )

    return PipelineResult(
        allowed=True,
        trade_category=decision["trade_category"],
        total_quantity=total_qty,
        allocation=allocation,
        orders=orders,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    examples = [
        ("A. PASSIVE only", {"standard_filter_pass": 1, "bullbear_filter_pass": 0}),
        ("B. PASSIVE_BULLBEAR", {"standard_filter_pass": 1, "bullbear_filter_pass": 1}),
        ("C. Rejected", {"standard_filter_pass": 0, "bullbear_filter_pass": 0}),
    ]

    for label, state in examples:
        print(f"\n{'=' * 50}\n{label}\n{'=' * 50}")
        result = process_signal(state)
        print(result.to_dict())
