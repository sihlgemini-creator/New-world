"""Price-ladder engine: pure logic, no I/O, deterministic.

Sell levels: level N (1-based) triggers when price >= reference_price + N * sell_gap,
for N in 1 .. max_shares_to_sell // sell_qty.

Buyback: after a sell fill, the buyback trigger is
    actual_sell_avg_fill_price - buyback_drop
(never derived from the requested/trigger price).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .models import (
    Fill,
    LevelState,
    OrderRequest,
    OrderSide,
    StockConfig,
)


@dataclass
class LadderLevel:
    """Independent state object for one ladder level."""
    index: int                     # 1-based
    trigger_price: float           # sell trigger price
    sell_qty: int
    buyback_qty: int
    buyback_drop: float
    state: LevelState = LevelState.WAITING_TO_SELL
    sell_filled_qty: int = 0
    sell_avg_fill_price: Optional[float] = None
    buyback_trigger_price: Optional[float] = None
    buyback_filled_qty: int = 0
    last_event_price: Optional[float] = None  # duplicate-event protection

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "trigger_price": self.trigger_price,
            "sell_qty": self.sell_qty,
            "buyback_qty": self.buyback_qty,
            "buyback_drop": self.buyback_drop,
            "state": self.state.value,
            "sell_filled_qty": self.sell_filled_qty,
            "sell_avg_fill_price": self.sell_avg_fill_price,
            "buyback_trigger_price": self.buyback_trigger_price,
            "buyback_filled_qty": self.buyback_filled_qty,
            "last_event_price": self.last_event_price,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LadderLevel":
        d = dict(d)
        d["state"] = LevelState(d["state"])
        return cls(**d)


@dataclass
class LadderAction:
    """Something the ladder wants to happen (place an order, etc.)."""
    kind: str                      # "SELL_ORDER" | "BUYBACK_ORDER"
    order: OrderRequest


class PriceLadder:
    def __init__(self, config: StockConfig):
        self.config = config
        self.levels: List[LadderLevel] = []
        n = config.level_count()
        for i in range(1, n + 1):
            self.levels.append(LadderLevel(
                index=i,
                trigger_price=round(config.reference_price + i * config.sell_gap, 10),
                sell_qty=config.sell_qty,
                buyback_qty=config.buyback_qty,
                buyback_drop=config.buyback_drop,
            ))

    # ---------------- fill feedback ----------------

    def on_sell_fill(self, level_index: int, qty: int, avg_price: float) -> None:
        """Record an actual sell fill; sets buyback trigger from real fill price."""
        lv = self.levels[level_index - 1]
        prev = lv.sell_filled_qty
        lv.sell_filled_qty += qty
        total_value = (lv.sell_avg_fill_price or 0.0) * prev + avg_price * qty
        lv.sell_avg_fill_price = total_value / lv.sell_filled_qty
        if lv.buyback_trigger_price is None:
            # Buyback trigger derived ONLY from the actual average fill price.
            lv.buyback_trigger_price = lv.sell_avg_fill_price - lv.buyback_drop
        if lv.state == LevelState.BUYBACK_ORDER_PENDING:
            pass  # buyback already in flight; extra sell fills must not re-arm it
        else:
            lv.state = (LevelState.SELL_PARTIALLY_FILLED
                        if lv.sell_filled_qty < lv.sell_qty
                        else LevelState.WAITING_TO_BUY_BACK)

    def on_buyback_fill(self, level_index: int, qty: int, avg_price: float) -> None:
        lv = self.levels[level_index - 1]
        lv.buyback_filled_qty += qty
        if lv.buyback_filled_qty >= min(lv.sell_filled_qty, lv.buyback_qty):
            lv.state = LevelState.CYCLE_COMPLETE
        else:
            lv.state = LevelState.BUYBACK_PARTIALLY_FILLED

    def on_order_rejected(self, level_index: int) -> None:
        lv = self.levels[level_index - 1]
        if lv.state in (LevelState.SELL_ORDER_PENDING, LevelState.SELL_TRIGGERED):
            lv.state = LevelState.WAITING_TO_SELL
        elif lv.state in (LevelState.BUYBACK_ORDER_PENDING, LevelState.BUYBACK_TRIGGERED):
            lv.state = LevelState.WAITING_TO_BUY_BACK

    # ---------------- price events ----------------

    def on_price(self, price: float) -> List[LadderAction]:
        """Process a tick. A level is evaluated once per distinct price value
        (duplicate events on the same tick do not re-trigger)."""
        actions: List[LadderAction] = []
        for lv in self.levels:
            if price == lv.last_event_price:
                continue  # duplicate event protection
            lv.last_event_price = price

            if lv.state == LevelState.WAITING_TO_SELL and price >= lv.trigger_price:
                lv.state = LevelState.SELL_ORDER_PENDING
                actions.append(LadderAction("SELL_ORDER", OrderRequest(
                    level_id=lv.index, side=OrderSide.SELL,
                    qty=lv.sell_qty, price=price, symbol=self.config.symbol)))

            elif lv.state in (LevelState.WAITING_TO_BUY_BACK,
                              LevelState.SELL_PARTIALLY_FILLED) and \
                    lv.buyback_trigger_price is not None and \
                    price <= lv.buyback_trigger_price:
                # Buyback qty capped at actually filled sell qty, so after a
                # partial sell fill the buyback never exceeds what was sold
                # and is still outstanding for this cycle.
                remaining = min(lv.sell_filled_qty, lv.buyback_qty) - lv.buyback_filled_qty
                if remaining > 0:
                    lv.state = LevelState.BUYBACK_ORDER_PENDING
                    actions.append(LadderAction("BUYBACK_ORDER", OrderRequest(
                        level_id=lv.index, side=OrderSide.BUY,
                        qty=remaining, price=price, symbol=self.config.symbol)))

        return actions

    # ---------------- persistence ----------------

    def to_dict(self) -> dict:
        return {"levels": [lv.to_dict() for lv in self.levels]}

    @classmethod
    def from_dict(cls, config: StockConfig, d: dict) -> "PriceLadder":
        lad = cls(config)
        lad.levels = [LadderLevel.from_dict(x) for x in d["levels"]]
        return lad
