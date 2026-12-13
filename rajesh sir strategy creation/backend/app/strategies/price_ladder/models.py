"""Domain models for the price-ladder strategy. Stdlib dataclasses only."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"


class OrderState(str, Enum):
    CREATED = "CREATED"
    VALIDATED = "VALIDATED"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"


TERMINAL_STATES = frozenset(
    {OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED, OrderState.EXPIRED}
)

ACTIVE_STATES = frozenset(
    {
        OrderState.CREATED,
        OrderState.VALIDATED,
        OrderState.SUBMITTED,
        OrderState.OPEN,
        OrderState.PARTIALLY_FILLED,
        OrderState.CANCEL_PENDING,
    }
)


class ObligationStatus(str, Enum):
    OUTSTANDING = "OUTSTANDING"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    COMPLETED = "COMPLETED"


@dataclass
class LadderConfig:
    symbol: str
    reference_price: float
    sell_gap: float
    buyback_gap: float
    qty_per_level: int
    starting_inventory: int = 0
    # "paper" (default) or "live" — drives holdings-provider selection.
    execution_mode: str = "paper"
    max_active_sell_orders: Optional[int] = None
    max_active_buyback_orders: Optional[int] = None
    max_outstanding_buyback_qty: Optional[int] = None
    max_daily_loss: Optional[float] = None
    max_sell_reservation: Optional[int] = None


@dataclass
class Order:
    order_id: str
    symbol: str
    side: OrderSide
    price: float
    qty: int
    order_type: OrderType = OrderType.LIMIT
    state: OrderState = OrderState.CREATED
    filled_qty: int = 0
    level: int = 0
    parent_order_id: Optional[str] = None
    obligation_id: Optional[str] = None
    next_level_generated: bool = False
    rejection_reason: Optional[str] = None

    @property
    def remaining_qty(self) -> int:
        return self.qty - self.filled_qty

    @property
    def is_active(self) -> bool:
        return self.state in ACTIVE_STATES

    def to_dict(self) -> dict:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "price": self.price,
            "qty": self.qty,
            "order_type": self.order_type.value,
            "state": self.state.value,
            "filled_qty": self.filled_qty,
            "level": self.level,
            "parent_order_id": self.parent_order_id,
            "obligation_id": self.obligation_id,
            "next_level_generated": self.next_level_generated,
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Order":
        return cls(
            order_id=data["order_id"],
            symbol=data["symbol"],
            side=OrderSide(data["side"]),
            price=data["price"],
            qty=data["qty"],
            order_type=OrderType(data.get("order_type", "LIMIT")),
            state=OrderState(data["state"]),
            filled_qty=data.get("filled_qty", 0),
            level=data.get("level", 0),
            parent_order_id=data.get("parent_order_id"),
            obligation_id=data.get("obligation_id"),
            next_level_generated=data.get("next_level_generated", False),
            rejection_reason=data.get("rejection_reason"),
        )


@dataclass
class Fill:
    fill_id: str
    order_id: str
    qty: int
    price: float
    timestamp: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "fill_id": self.fill_id,
            "order_id": self.order_id,
            "qty": self.qty,
            "price": self.price,
            "timestamp": self.timestamp,
        }


@dataclass
class BuybackObligation:
    obligation_id: str
    sell_order_id: str
    fill_id: str
    qty: int
    sell_exec_price: float
    buy_price: float
    status: ObligationStatus = ObligationStatus.OUTSTANDING
    remaining_qty: int = 0
    filled_qty: int = 0
    realized_pnl: float = 0.0
    buy_order_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.remaining_qty == 0 and self.filled_qty == 0:
            self.remaining_qty = self.qty

    def to_dict(self) -> dict:
        return {
            "obligation_id": self.obligation_id,
            "sell_order_id": self.sell_order_id,
            "fill_id": self.fill_id,
            "qty": self.qty,
            "sell_exec_price": self.sell_exec_price,
            "buy_price": self.buy_price,
            "status": self.status.value,
            "remaining_qty": self.remaining_qty,
            "filled_qty": self.filled_qty,
            "realized_pnl": self.realized_pnl,
            "buy_order_ids": list(self.buy_order_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BuybackObligation":
        return cls(
            obligation_id=data["obligation_id"],
            sell_order_id=data["sell_order_id"],
            fill_id=data["fill_id"],
            qty=data["qty"],
            sell_exec_price=data["sell_exec_price"],
            buy_price=data["buy_price"],
            status=ObligationStatus(data["status"]),
            remaining_qty=data["remaining_qty"],
            filled_qty=data["filled_qty"],
            realized_pnl=data["realized_pnl"],
            buy_order_ids=list(data["buy_order_ids"]),
        )


@dataclass
class Event:
    event_type: str
    timestamp: str
    order_id: Optional[str] = None
    obligation_id: Optional[str] = None
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "order_id": self.order_id,
            "obligation_id": self.obligation_id,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Event":
        return cls(
            event_type=data["event_type"],
            timestamp=data["timestamp"],
            order_id=data.get("order_id"),
            obligation_id=data.get("obligation_id"),
            details=dict(data.get("details", {})),
        )
