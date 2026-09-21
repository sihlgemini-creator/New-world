"""Quantity Allocation Engine — Module 2.

Single responsibility: convert a validated trade category and the total
position size returned by the Rolling Position Sizing Engine into separate
Passive and BullBear quantities for execution.

Integration flow
----------------
Strategy Signal
        │
        ▼
Hawkes Validation Engine  →  {trade_allowed, trade_category}
        │
        ▼
Trade Approved
        │
        ▼
Rolling Position Sizing Engine  →  total_qty (565 / 265 / 125)
        │
        ▼
Quantity Allocation Engine  →  {total, passive, bullbear, trade_category}
        │
        ▼
Execution Engine
        │
        ▼
Broker

This module:
- Does NOT calculate rolling win rates.
- Does NOT perform Hawkes math.
- Does NOT read trade history.
- Receives only ``total_quantity`` and ``trade_category`` and applies the
  configured allocation rules deterministically.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from config import (
    ALLOCATION_FALLBACK_TO_PASSIVE,
    PASSIVE_BULLBEAR_ALLOCATION_MAP,
    PASSIVE_BULLBEAR_CATEGORY,
    PASSIVE_CATEGORY,
    VALID_TRADE_CATEGORIES,
)

log = logging.getLogger("QuantityAllocation")

__all__ = ["QuantityAllocation", "allocate_quantity"]


# ---------------------------------------------------------------------------
# Internal data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuantityAllocation:
    """Immutable result of a quantity allocation decision."""

    total_quantity: int
    passive_quantity: int
    bullbear_quantity: int
    trade_category: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""
        return {
            "total_quantity": self.total_quantity,
            "passive_quantity": self.passive_quantity,
            "bullbear_quantity": self.bullbear_quantity,
            "trade_category": self.trade_category,
        }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _validate_inputs(total_quantity: int, trade_category: str) -> None:
    """Validate inputs before allocation.

    Raises
    ------
    ValueError
        If the total quantity is not a positive integer or the trade category
        is not recognized.
    """
    if not isinstance(total_quantity, int) or total_quantity <= 0:
        raise ValueError(
            f"total_quantity must be a positive integer, got {total_quantity!r}"
        )

    if trade_category not in VALID_TRADE_CATEGORIES:
        raise ValueError(
            f"trade_category must be one of {VALID_TRADE_CATEGORIES}, "
            f"got {trade_category!r}"
        )


# ---------------------------------------------------------------------------
# Business logic
# ---------------------------------------------------------------------------
def _split_for_bullbear(total_quantity: int) -> tuple[int, int]:
    """Return (passive_quantity, bullbear_quantity) for PASSIVE_BULLBEAR.

    Uses the configured mapping. If the exact total quantity is not present
    and ``ALLOCATION_FALLBACK_TO_PASSIVE`` is True, the entire quantity is
    allocated to Passive rather than raising an error.
    """
    if total_quantity in PASSIVE_BULLBEAR_ALLOCATION_MAP:
        return PASSIVE_BULLBEAR_ALLOCATION_MAP[total_quantity]

    if ALLOCATION_FALLBACK_TO_PASSIVE:
        log.warning(
            "No PASSIVE_BULLBEAR allocation defined for total_quantity=%s; "
            "falling back to 100%% Passive",
            total_quantity,
        )
        return total_quantity, 0

    raise ValueError(
        f"No allocation configured for total_quantity={total_quantity} in "
        f"PASSIVE_BULLBEAR_ALLOCATION_MAP"
    )


def allocate_quantity(total_quantity: int, trade_category: str) -> QuantityAllocation:
    """Allocate the total rolling position size into Passive and BullBear lots.

    Parameters
    ----------
    total_quantity
        Total position size returned by the Rolling Position Sizing Engine.
    trade_category
        Trade category returned by the Hawkes Validation Engine.
        One of ``PASSIVE_CATEGORY`` or ``PASSIVE_BULLBEAR_CATEGORY``.

    Returns
    -------
    QuantityAllocation
        Structured allocation result with passive and bullbear quantities.

    Raises
    ------
    ValueError
        For invalid inputs or unsupported quantity/category combinations.
    """
    _validate_inputs(total_quantity, trade_category)

    if trade_category == PASSIVE_BULLBEAR_CATEGORY:
        passive_qty, bullbear_qty = _split_for_bullbear(total_quantity)
    else:
        # PASSIVE: no BullBear trade exists, allocate everything to Passive.
        passive_qty, bullbear_qty = total_quantity, 0

    # Defensive invariant: the split must always sum to the total.
    if passive_qty + bullbear_qty != total_quantity:
        raise ValueError(
            f"Allocation invariant violated: {passive_qty} + {bullbear_qty} "
            f"!= {total_quantity}"
        )

    allocation = QuantityAllocation(
        total_quantity=total_quantity,
        passive_quantity=passive_qty,
        bullbear_quantity=bullbear_qty,
        trade_category=trade_category,
    )

    log.info("Trade Category      : %s", trade_category)
    log.info("Rolling Quantity    : %s", total_quantity)
    log.info("Passive Quantity    : %s", passive_qty)
    log.info("BullBear Quantity   : %s", bullbear_qty)

    return allocation
