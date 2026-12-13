"""Core dataclasses and enums for the SARAL MONEYMAKER trading system."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional


class LevelState(Enum):
    """State of a single price-ladder level."""
    WAITING_TO_SELL = "WAITING_TO_SELL"
    SELL_TRIGGERED = "SELL_TRIGGERED"
    SELL_ORDER_PENDING = "SELL_ORDER_PENDING"
    SELL_PARTIALLY_FILLED = "SELL_PARTIALLY_FILLED"
    WAITING_TO_BUY_BACK = "WAITING_TO_BUY_BACK"
    BUYBACK_TRIGGERED = "BUYBACK_TRIGGERED"
    BUYBACK_ORDER_PENDING = "BUYBACK_ORDER_PENDING"
    BUYBACK_PARTIALLY_FILLED = "BUYBACK_PARTIALLY_FILLED"
    CYCLE_COMPLETE = "CYCLE_COMPLETE"
    CANCELLED = "CANCELLED"
    ERROR_REQUIRES_RECONCILIATION = "ERROR_REQUIRES_RECONCILIATION"


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


@dataclass
class StockConfig:
    enabled: bool = False
    symbol: str = ""
    exchange: str = "NSE"
    instrument_id: str = ""
    reference_price: float = 0.0
    sell_gap: float = 0.0
    buyback_drop: float = 0.0
    sell_qty: int = 0
    buyback_qty: int = 0
    max_shares_to_sell: int = 0
    starting_inventory: int = 0

    def level_count(self) -> int:
        """Number of sell levels: max_shares_to_sell // sell_qty."""
        if self.sell_qty <= 0:
            return 0
        return self.max_shares_to_sell // self.sell_qty


@dataclass
class GlobalSettings:
    exchange: str = "NSE"
    product_type: str = "DELIVERY"
    order_type: str = "LIMIT"
    validity: str = "DAY"
    default_qty: int = 1
    tick_size: float = 0.05
    trading_start: str = "09:15"
    stop_new_orders_time: str = "15:00"
    max_order_value: float = 0.0          # 0 = unlimited
    daily_loss_limit: float = 0.0         # 0 = unlimited
    max_open_orders: int = 0              # 0 = unlimited
    max_position_size: int = 0            # 0 = unlimited

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GlobalSettings":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class OrderRequest:
    """An order the strategy wants the executor/simulator to place."""
    level_id: int
    side: OrderSide
    qty: int
    price: float  # limit price at which trigger occurred (not guaranteed fill)
    symbol: str


@dataclass
class Fill:
    side: OrderSide
    qty: int
    price: float
    level_id: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["side"] = self.side.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Fill":
        d = dict(d)
        d["side"] = OrderSide(d["side"])
        return cls(**d)
