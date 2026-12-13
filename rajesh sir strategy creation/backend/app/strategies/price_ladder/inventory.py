"""Inventory accounting with sell reservations.

- Open SELL orders reserve inventory (remaining open qty per order).
- Only confirmed SELL fills decrease confirmed inventory.
- Only confirmed BUY fills increase confirmed inventory.
- available = confirmed - sum(open sell reservations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Inventory:
    confirmed: int = 0
    reservations: Dict[str, int] = field(default_factory=dict)

    @property
    def reserved(self) -> int:
        return sum(self.reservations.values())

    @property
    def available(self) -> int:
        return self.confirmed - self.reserved

    def reserve(self, order_id: str, qty: int) -> None:
        if qty <= 0:
            return
        self.reservations[order_id] = self.reservations.get(order_id, 0) + qty

    def release(self, order_id: str, qty: int) -> None:
        if order_id not in self.reservations:
            return
        left = self.reservations[order_id] - qty
        if left <= 0:
            del self.reservations[order_id]
        else:
            self.reservations[order_id] = left

    def release_all(self, order_id: str) -> None:
        self.reservations.pop(order_id, None)

    def confirm_sell_fill(self, qty: int) -> None:
        self.confirmed -= qty

    def confirm_buy_fill(self, qty: int) -> None:
        self.confirmed += qty

    def to_dict(self) -> dict:
        return {
            "confirmed": self.confirmed,
            "reservations": dict(self.reservations),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Inventory":
        return cls(
            confirmed=data["confirmed"],
            reservations=dict(data.get("reservations", {})),
        )
