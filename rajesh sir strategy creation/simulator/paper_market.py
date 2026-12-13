"""Deterministic paper-trading simulator.

Feeds a scripted price series into a PriceLadder engine. Orders emitted by the
ladder are filled at the tick price `fill_delay` ticks later (default 1, i.e.
the next tick). Supports partial fills (via fill_ratio) and rejections (via
reject_ratio). NO external/broker calls are made anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from core.ladder import LadderAction, PriceLadder
from core.ledger import FillLedger
from core.models import Fill, OrderSide


@dataclass
class _PendingOrder:
    level_id: int
    side: OrderSide
    remaining_qty: int
    fill_tick_index: int   # tick index at which this order starts filling


@dataclass
class SimulationResult:
    fills: List[Fill] = field(default_factory=list)
    rejected_orders: List[tuple] = field(default_factory=list)  # (level_id, side)
    final_prices_seen: int = 0


class PaperMarket:
    def __init__(self, ladder: PriceLadder, ledger: FillLedger,
                 fill_delay: int = 1, fill_ratio: float = 1.0,
                 reject_ratio: float = 0.0):
        """fill_ratio: fraction of an order filled per tick (0 < r <= 1).
        reject_ratio: probability [0,1) that an order is rejected on placement."""
        self.ladder = ladder
        self.ledger = ledger
        self.fill_delay = fill_delay
        self.fill_ratio = fill_ratio
        self.reject_ratio = reject_ratio
        self._pending: List[_PendingOrder] = []
        self._tick_index = 0
        self._reject_counter = 0  # deterministic rejection pattern

    def on_price(self, price: float) -> List[LadderAction]:
        """Process one market tick at `price`. Returns ladder actions for info."""
        self._tick_index += 1
        actions = self.ladder.on_price(price)

        # Place newly emitted orders (they become fillable after fill_delay ticks).
        for act in actions:
            self._reject_counter += 1
            # Deterministic rejection: every Nth order is rejected, N = ceil(1/ratio).
            if self.reject_ratio > 0:
                every = max(1, round(1.0 / self.reject_ratio))
                if self._reject_counter % every == 0:
                    self.ladder.on_order_rejected(act.order.level_id)
                    continue
            self._pending.append(_PendingOrder(
                level_id=act.order.level_id, side=act.order.side,
                remaining_qty=act.order.qty,
                fill_tick_index=self._tick_index + self.fill_delay))

        # Fill eligible pending orders at this tick's price.
        still_pending: List[_PendingOrder] = []
        for po in self._pending:
            if self._tick_index < po.fill_tick_index:
                still_pending.append(po)
                continue
            fill_qty = max(1, int(po.remaining_qty * self.fill_ratio))
            fill_qty = min(fill_qty, po.remaining_qty)
            self.ledger.record_fill(Fill(side=po.side, qty=fill_qty, price=price,
                                         level_id=po.level_id))
            if po.side == OrderSide.SELL:
                self.ladder.on_sell_fill(po.level_id, fill_qty, price)
            else:
                self.ladder.on_buyback_fill(po.level_id, fill_qty, price)
            po.remaining_qty -= fill_qty
            if po.remaining_qty > 0:
                po.fill_tick_index = self._tick_index + self.fill_delay
                still_pending.append(po)
        self._pending = still_pending
        return actions

    def run(self, prices: List[float]) -> SimulationResult:
        result = SimulationResult()
        for p in prices:
            self.on_price(p)
            result.final_prices_seen += 1
        result.fills = list(self.ledger.fills)
        return result
