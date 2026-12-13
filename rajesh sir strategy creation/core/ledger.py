"""Fill ledger per stock: quantities, average execution prices, P&L."""
from __future__ import annotations

from typing import List, Optional

from .models import Fill, OrderSide


class FillLedger:
    """Records fills and computes inventory, average prices and P&L.

    Realized P&L matches sells against earlier buys on a FIFO-like average basis:
    realized = sum over sells of qty * (sell_price - avg_buy_price_at_time).
    """

    def __init__(self, starting_inventory: int = 0, starting_avg_price: float = 0.0):
        self.fills: List[Fill] = []
        self.starting_inventory = starting_inventory
        self.starting_avg_price = starting_avg_price
        self.total_buy_qty = 0
        self.total_sell_qty = 0
        self._buy_value = 0.0     # total value of buys (incl. starting inventory)
        self._sell_value = 0.0
        self.realized_pnl = 0.0

    def record_fill(self, fill: Fill) -> None:
        if fill.qty <= 0:
            raise ValueError("fill qty must be positive")
        self.fills.append(fill)
        if fill.side == OrderSide.BUY:
            self.total_buy_qty += fill.qty
            self._buy_value += fill.qty * fill.price
        else:
            avg_buy = self.avg_buy_price
            self.realized_pnl += fill.qty * (fill.price - avg_buy)
            self.total_sell_qty += fill.qty
            self._sell_value += fill.qty * fill.price

    @property
    def avg_buy_price(self) -> float:
        qty = self.total_buy_qty + self.starting_inventory
        if qty <= 0:
            return 0.0
        value = self._buy_value + self.starting_inventory * self.starting_avg_price
        return value / qty

    @property
    def avg_sell_price(self) -> float:
        if self.total_sell_qty <= 0:
            return 0.0
        return self._sell_value / self.total_sell_qty

    @property
    def inventory(self) -> int:
        return self.starting_inventory + self.total_buy_qty - self.total_sell_qty

    def unrealized_pnl(self, ltp: float) -> float:
        return (ltp - self.avg_buy_price) * self.inventory

    def pnl(self, ltp: Optional[float] = None,
            charges: Optional[float] = None) -> dict:
        """Gross/net P&L. Net only computed when charges are provided."""
        unrealized = self.unrealized_pnl(ltp) if ltp is not None else None
        gross = self.realized_pnl + (unrealized if unrealized is not None else 0.0)
        result = {
            "realized": self.realized_pnl,
            "unrealized": unrealized,
            "gross": gross,
            "net": gross - charges if charges is not None else None,
        }
        return result

    def to_dict(self) -> dict:
        return {
            "fills": [f.to_dict() for f in self.fills],
            "starting_inventory": self.starting_inventory,
            "starting_avg_price": self.starting_avg_price,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FillLedger":
        led = cls(d.get("starting_inventory", 0), d.get("starting_avg_price", 0.0))
        for f in d.get("fills", []):
            led.record_fill(Fill.from_dict(f))
        return led
