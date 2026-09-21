"""End-to-end pipeline integration example.

Shows how the three new/updated modules connect without changing the
Rolling Position Sizing Engine or Hawkes math.

Flow
----
1. Hawkes Validation Engine  →  {trade_allowed, trade_category}
2. Rolling Position Sizing Engine  →  total_qty (565 / 265 / 125)
3. Quantity Allocation Engine  →  {passive_qty, bullbear_qty}
4. Execution Engine  →  broker orders

This file is intended as documentation / a smoke test. It is NOT meant to be
run in production unless all dependencies (storage.sqlite, etc.) are present.
"""
from __future__ import annotations

import logging

# Rolling Position Sizing Engine — unchanged public API
from rolling_position_sizing_engine import get_position_size

# Quantity Allocation Engine — new module
from quantity_allocation_engine import allocate_quantity

# Execution Engine — new module
from execution_engine import ExecutionEngine

# Hawkes decision helper — new public function on existing Hawkes module
from hawkes_intensity_model import get_trade_decision

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("PipelineExample")


def run_pipeline_example(hawkes_state: dict, symbol: str = "NIFTY", side: str = "BUY") -> None:
    """Run one full signal through the live pipeline.

    Parameters
    ----------
    hawkes_state
        Latest Hawkes state row (e.g. from HawkesIntensityModel.snapshot_for_signal).
    symbol
        Trading symbol.
    side
        "BUY" or "SELL".
    """
    # 1. Hawkes Validation Engine
    decision = get_trade_decision(hawkes_state)
    log.info("Hawkes decision: %s", decision)

    if not decision["trade_allowed"]:
        log.info("Trade rejected by Hawkes engine; nothing to do.")
        return

    # 2. Rolling Position Sizing Engine (unchanged)
    total_qty = get_position_size()
    log.info("Rolling Position Size: %s", total_qty)

    # 3. Quantity Allocation Engine (new)
    allocation = allocate_quantity(
        total_quantity=total_qty,
        trade_category=decision["trade_category"],
    )
    log.info("Allocation: %s", allocation.to_dict())

    # 4. Execution Engine (new)
    engine = ExecutionEngine()
    orders = engine.execute(
        allocation=allocation,
        symbol=symbol,
        side=side,
    )

    log.info("Orders placed: %d", len(orders))


if __name__ == "__main__":
    # Example A: Standard signal, not in BullBear band
    log.info("\n=== Example A: PASSIVE ===")
    run_pipeline_example(
        hawkes_state={
            "standard_filter_pass": 1,
            "bullbear_filter_pass": 0,
        }
    )

    # Example B: Standard signal inside BullBear band
    log.info("\n=== Example B: PASSIVE_BULLBEAR ===")
    run_pipeline_example(
        hawkes_state={
            "standard_filter_pass": 1,
            "bullbear_filter_pass": 1,
        }
    )

    # Example C: Rejected signal
    log.info("\n=== Example C: REJECTED ===")
    run_pipeline_example(
        hawkes_state={
            "standard_filter_pass": 0,
            "bullbear_filter_pass": 0,
        }
    )
