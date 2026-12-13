"""Order state machine.

States: CREATED, VALIDATED, SUBMITTED, OPEN, PARTIALLY_FILLED, FILLED,
CANCEL_PENDING, CANCELLED, REJECTED, EXPIRED, UNKNOWN.
"""

from __future__ import annotations

from typing import Optional

from backend.app.strategies.price_ladder.models import Order, OrderState


class InvalidOrderTransition(Exception):
    pass


VALID_TRANSITIONS = {
    OrderState.CREATED: {
        OrderState.VALIDATED,
        OrderState.SUBMITTED,
        OrderState.REJECTED,
        OrderState.CANCELLED,
    },
    OrderState.VALIDATED: {
        OrderState.SUBMITTED,
        OrderState.REJECTED,
        OrderState.CANCELLED,
    },
    OrderState.SUBMITTED: {
        OrderState.OPEN,
        OrderState.REJECTED,
        OrderState.EXPIRED,
        OrderState.CANCEL_PENDING,
    },
    OrderState.OPEN: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.CANCEL_PENDING,
        OrderState.REJECTED,
        OrderState.EXPIRED,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.CANCEL_PENDING,
        OrderState.EXPIRED,
    },
    OrderState.CANCEL_PENDING: {
        OrderState.CANCELLED,
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
    },
    # UNKNOWN is the recovery state: anything may be asserted from it.
    OrderState.UNKNOWN: set(OrderState) - {OrderState.UNKNOWN},
}

TERMINAL = {
    OrderState.FILLED,
    OrderState.CANCELLED,
    OrderState.REJECTED,
    OrderState.EXPIRED,
}


def can_transition(current: OrderState, target: OrderState) -> bool:
    if current in TERMINAL:
        return False
    return target in VALID_TRANSITIONS.get(current, set())


def transition(
    order: Order, target: OrderState, reason: Optional[str] = None
) -> Order:
    """Move `order` to `target`, raising InvalidOrderTransition if illegal."""
    if not can_transition(order.state, target):
        raise InvalidOrderTransition(
            f"order {order.order_id}: {order.state.value} -> {target.value} not allowed"
        )
    order.state = target
    if target == OrderState.REJECTED:
        order.rejection_reason = reason
    return order
