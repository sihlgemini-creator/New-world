"""Execution Engine — Module 3.

This module consumes the structured output of the Quantity Allocation Engine
and dispatches the resulting Passive / BullBear orders. It performs NO quantity
or allocation calculations itself; it simply executes what the allocation engine
returns.

Integration flow
----------------
Hawkes Validation Engine
        │
        ▼
{trade_allowed, trade_category}
        │
        ▼
Rolling Position Sizing Engine
        │
        ▼
total_qty (565 / 265 / 125)
        │
        ▼
Quantity Allocation Engine
        │
        ▼
{total_quantity, passive_quantity, bullbear_quantity, trade_category}
        │
        ▼
Execution Engine  →  place Passive order, place BullBear order (if any)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from quantity_allocation_engine import QuantityAllocation

log = logging.getLogger("ExecutionEngine")

__all__ = ["ExecutionEngine", "OrderRequest"]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OrderRequest:
    """A single order ready to be sent to the broker."""

    symbol: str
    quantity: int
    side: str  # "BUY" or "SELL"
    order_type: str  # e.g. "MARKET", "LIMIT"
    trade_category: str


# ---------------------------------------------------------------------------
# Execution engine
# ---------------------------------------------------------------------------
class ExecutionEngine:
    """Thin execution wrapper around the Quantity Allocation Engine.

    The engine does not decide quantities. It receives an allocation and
    forwards one Passive order and (if applicable) one BullBear order.

    Parameters
    ----------
    broker_callback
        Optional callable invoked with each ``OrderRequest``. In production
        this would be replaced by the broker API client. Defaults to a logger.
    """

    def __init__(self, broker_callback: Callable[[OrderRequest], Any] | None = None) -> None:
        self.broker_callback = broker_callback or self._default_broker_callback

    @staticmethod
    def _default_broker_callback(order: OrderRequest) -> None:
        """Fallback callback that just logs the order."""
        log.info(
            "BROKER_PLACE_ORDER | symbol=%s qty=%s side=%s type=%s category=%s",
            order.symbol,
            order.quantity,
            order.side,
            order.order_type,
            order.trade_category,
        )

    def execute(
        self,
        allocation: QuantityAllocation,
        symbol: str,
        side: str,
        order_type: str = "MARKET",
    ) -> list[OrderRequest]:
        """Convert an allocation into one or two broker orders.

        Returns
        -------
        list[OrderRequest]
            The list of orders that were submitted. Contains only the Passive
            order when ``bullbear_quantity`` is zero; otherwise contains both.
        """
        orders: list[OrderRequest] = []

        if allocation.passive_quantity > 0:
            orders.append(
                OrderRequest(
                    symbol=symbol,
                    quantity=allocation.passive_quantity,
                    side=side,
                    order_type=order_type,
                    trade_category=allocation.trade_category,
                )
            )

        if allocation.bullbear_quantity > 0:
            orders.append(
                OrderRequest(
                    symbol=symbol,
                    quantity=allocation.bullbear_quantity,
                    side=side,
                    order_type=order_type,
                    trade_category=allocation.trade_category,
                )
            )

        if not orders:
            log.warning("No orders generated for allocation: %s", allocation.to_dict())
            return orders

        log.info("Executing allocation: %s", allocation.to_dict())
        for order in orders:
            self.broker_callback(order)

        return orders
