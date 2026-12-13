"""LadderEngine — the exact price-ladder strategy (Section 4).

Rules implemented precisely:
1. start() generates exactly ONE sell LIMIT at reference + sell_gap.
2. A confirmed SELL fill creates a BUY limit at (actual fill price -
   buyback_gap) for the filled qty; the NEXT sell level (previous sell
   ladder price + sell_gap) is generated only when that sell order is fully
   filled, immediately, without waiting for any buyback.
3. Partial fills create per-fill-lot buyback obligations at each lot's
   actual fill price; the remaining sell qty stays open; no next sell level
   until full fill.
4. Idempotency: processed fill_ids plus unique generation keys make a
   redelivered fill a no-op.
5. Inventory: open sells reserve; confirmed sells decrease; confirmed buys
   increase; available = confirmed - reservations.
6. Rejected BUY: obligation stays outstanding and visible; no fake cycle
   completion.
7. Configurable risk limits block new generation, record a risk event, and
   never discard state.
8. Every state change appends an event to the in-memory audit trail.
9. Cycle P&L = (sell_exec_price - buyback_exec_price) * matched_qty, booked
   per confirmed buy fill; the cycle completes only when the obligation's
   qty has actually filled.
10. snapshot()/restore() give restart recovery without regenerating the
    initial SELL.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from backend.app.strategies.price_ladder import state_machine
from backend.app.strategies.price_ladder.buyback import BuybackBook
from backend.app.strategies.price_ladder.inventory import Inventory
from backend.app.strategies.price_ladder.models import (
    BuybackObligation,
    Event,
    Fill,
    LadderConfig,
    ObligationStatus,
    Order,
    OrderSide,
    OrderState,
)
from backend.app.strategies.price_ladder.risk import RiskManager


class LadderEngine:
    def __init__(
        self,
        config: LadderConfig,
        clock: Optional[Callable[[], str]] = None,
    ) -> None:
        self._config = config
        self._clock = clock or (lambda: datetime.now(timezone.utc).isoformat())
        self._lock = threading.RLock()
        self._started = False
        self._orders: Dict[str, Order] = {}
        self._buybacks = BuybackBook()
        self._inventory = Inventory(confirmed=config.starting_inventory)
        self._risk = RiskManager(config)
        self._processed_fill_ids: set[str] = set()
        self._generation_keys: set[str] = set()
        self._events: List[Event] = []
        self._risk_events: List[Event] = []
        self._realized_pnl = 0.0
        self._order_seq = 0
        self._obligation_seq = 0

    # ------------------------------------------------------------------
    # public accessors
    # ------------------------------------------------------------------
    @property
    def config(self) -> LadderConfig:
        return self._config

    @property
    def orders(self) -> Dict[str, Order]:
        return self._orders

    @property
    def inventory(self) -> Inventory:
        return self._inventory

    @property
    def buybacks(self) -> BuybackBook:
        return self._buybacks

    @property
    def events(self) -> List[Event]:
        return self._events

    @property
    def risk_events(self) -> List[Event]:
        return self._risk_events

    @property
    def realized_pnl(self) -> float:
        return self._realized_pnl

    @property
    def processed_fill_ids(self) -> set[str]:
        return set(self._processed_fill_ids)

    def active_orders(self, side: Optional[OrderSide] = None) -> List[Order]:
        return [
            o
            for o in self._orders.values()
            if o.is_active and (side is None or o.side == side)
        ]

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self) -> List[Order]:
        """Generate exactly one initial SELL at reference + sell_gap."""
        with self._lock:
            if self._started:
                return []
            self._started = True
            self._emit("ENGINE_STARTED", details={
                "symbol": self._config.symbol,
                "reference_price": self._config.reference_price,
            })
            order = self._try_generate_sell(
                price=self._config.reference_price + self._config.sell_gap,
                qty=self._config.qty_per_level,
                level=1,
                parent_order_id=None,
            )
            return [order] if order else []

    # ------------------------------------------------------------------
    # fills
    # ------------------------------------------------------------------
    def on_fill(self, fill: Fill) -> List[Order]:
        """Process one confirmed fill. Idempotent on fill_id; thread-safe."""
        with self._lock:
            if fill.fill_id in self._processed_fill_ids:
                self._emit(
                    "FILL_DUPLICATE_IGNORED",
                    order_id=fill.order_id,
                    details={"fill_id": fill.fill_id},
                )
                return []
            order = self._orders.get(fill.order_id)
            if order is None or order.state not in (
                OrderState.OPEN,
                OrderState.PARTIALLY_FILLED,
            ):
                self._emit(
                    "FILL_UNPROCESSABLE",
                    order_id=fill.order_id,
                    details={"fill_id": fill.fill_id},
                )
                return []
            self._processed_fill_ids.add(fill.fill_id)

            applied = min(fill.qty, order.remaining_qty)
            order.filled_qty += applied
            fully_filled = order.filled_qty == order.qty
            state_machine.transition(
                order,
                OrderState.FILLED if fully_filled else OrderState.PARTIALLY_FILLED,
            )
            self._emit(
                "ORDER_FILLED" if fully_filled else "ORDER_PARTIALLY_FILLED",
                order_id=order.order_id,
                obligation_id=order.obligation_id,
                details={
                    "fill_id": fill.fill_id,
                    "fill_qty": applied,
                    "fill_price": fill.price,
                    "filled_qty": order.filled_qty,
                    "remaining_qty": order.remaining_qty,
                },
            )

            generated: List[Order] = []
            if order.side == OrderSide.SELL:
                generated.extend(self._handle_sell_fill(order, fill, applied))
            else:
                self._handle_buy_fill(order, fill, applied)
            return generated

    def _handle_sell_fill(self, order: Order, fill: Fill, applied: int) -> List[Order]:
        generated: List[Order] = []
        # Inventory: release the filled part of the reservation; confirmed
        # inventory decreases only by confirmed sell fills.
        self._inventory.release(order.order_id, applied)
        self._inventory.confirm_sell_fill(applied)

        # One buyback obligation per fill lot, priced off the actual fill.
        obl_key = f"obligation:{fill.fill_id}"
        if obl_key not in self._generation_keys:
            self._generation_keys.add(obl_key)
            self._obligation_seq += 1
            obligation = BuybackObligation(
                obligation_id=f"OBL-{self._obligation_seq}",
                sell_order_id=order.order_id,
                fill_id=fill.fill_id,
                qty=applied,
                sell_exec_price=fill.price,
                buy_price=fill.price - self._config.buyback_gap,
            )
            self._buybacks.add(obligation)
            self._emit(
                "BUYBACK_OBLIGATION_CREATED",
                order_id=order.order_id,
                obligation_id=obligation.obligation_id,
                details={
                    "qty": obligation.qty,
                    "sell_exec_price": obligation.sell_exec_price,
                    "buy_price": obligation.buy_price,
                },
            )
            buy = self._try_generate_buyback(obligation)
            if buy is not None:
                generated.append(buy)

        # Next sell level only on FULL fill of this sell order, exactly once,
        # without waiting for any buyback. Ladder price steps from the
        # previous sell's ladder price, not the fill price.
        if order.state == OrderState.FILLED and not order.next_level_generated:
            next_key = f"next_sell:{order.order_id}"
            if next_key not in self._generation_keys:
                self._generation_keys.add(next_key)
                order.next_level_generated = True
                nxt = self._try_generate_sell(
                    price=order.price + self._config.sell_gap,
                    qty=self._config.qty_per_level,
                    level=order.level + 1,
                    parent_order_id=order.order_id,
                )
                if nxt is not None:
                    generated.append(nxt)
        return generated

    def _handle_buy_fill(self, order: Order, fill: Fill, applied: int) -> None:
        self._inventory.confirm_buy_fill(applied)
        obligation = (
            self._buybacks.get(order.obligation_id) if order.obligation_id else None
        )
        if obligation is None:
            return
        lot_pnl = (obligation.sell_exec_price - fill.price) * applied
        obligation.filled_qty += applied
        obligation.remaining_qty -= applied
        obligation.realized_pnl += lot_pnl
        self._realized_pnl += lot_pnl
        if obligation.remaining_qty == 0:
            obligation.status = ObligationStatus.COMPLETED
            self._emit(
                "CYCLE_COMPLETED",
                order_id=order.order_id,
                obligation_id=obligation.obligation_id,
                details={
                    "sell_exec_price": obligation.sell_exec_price,
                    "matched_qty": obligation.qty,
                    "cycle_pnl": obligation.realized_pnl,
                },
            )
        else:
            obligation.status = ObligationStatus.PARTIALLY_FILLED
            self._emit(
                "BUYBACK_OBLIGATION_PARTIALLY_FILLED",
                order_id=order.order_id,
                obligation_id=obligation.obligation_id,
                details={
                    "fill_id": fill.fill_id,
                    "filled_qty": obligation.filled_qty,
                    "remaining_qty": obligation.remaining_qty,
                },
            )

    # ------------------------------------------------------------------
    # rejections
    # ------------------------------------------------------------------
    def on_reject(self, order_id: str, reason: str = "rejected") -> bool:
        """Record an exchange-side rejection.

        A rejected BUY leaves its obligation OUTSTANDING and visible; no
        cycle completion and no P&L is fabricated.
        """
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                return False
            state_machine.transition(order, OrderState.REJECTED, reason=reason)
            if order.side == OrderSide.SELL:
                self._inventory.release_all(order.order_id)
            self._emit(
                "ORDER_REJECTED",
                order_id=order.order_id,
                obligation_id=order.obligation_id,
                details={"reason": reason},
            )
            return True

    # ------------------------------------------------------------------
    # order generation (risk + inventory gated)
    # ------------------------------------------------------------------
    def _try_generate_sell(
        self,
        price: float,
        qty: int,
        level: int,
        parent_order_id: Optional[str],
    ) -> Optional[Order]:
        violations = self._risk.check_new_sell(
            active_sell_orders=len(self.active_orders(OrderSide.SELL)),
            current_sell_reservation=self._inventory.reserved,
            additional_qty=qty,
            daily_realized_pnl=self._realized_pnl,
        )
        if violations:
            self._record_risk_event(
                "RISK_LIMIT_BREACHED",
                {"blocked": "SELL", "price": price, "qty": qty,
                 "level": level, "violations": violations},
            )
            return None
        if self._inventory.available < qty:
            self._record_risk_event(
                "INVENTORY_REJECTION",
                {"blocked": "SELL", "price": price, "qty": qty,
                 "level": level,
                 "available": self._inventory.available},
            )
            return None
        order = self._new_order(OrderSide.SELL, price, qty, level, parent_order_id)
        self._inventory.reserve(order.order_id, qty)
        return order

    def _try_generate_buyback(self, obligation: BuybackObligation) -> Optional[Order]:
        violations = self._risk.check_new_buyback(
            active_buyback_orders=len(self.active_orders(OrderSide.BUY)),
            outstanding_buyback_qty=self._buybacks.outstanding_qty
            - obligation.remaining_qty,
            additional_qty=obligation.qty,
        )
        if violations:
            # Obligation stays outstanding and visible; state not discarded.
            self._record_risk_event(
                "RISK_LIMIT_BREACHED",
                {"blocked": "BUY", "obligation_id": obligation.obligation_id,
                 "qty": obligation.qty, "violations": violations},
                obligation_id=obligation.obligation_id,
            )
            return None
        order = self._new_order(
            OrderSide.BUY,
            obligation.buy_price,
            obligation.qty,
            level=0,
            parent_order_id=obligation.sell_order_id,
            obligation_id=obligation.obligation_id,
        )
        obligation.buy_order_ids.append(order.order_id)
        return order

    def _new_order(
        self,
        side: OrderSide,
        price: float,
        qty: int,
        level: int,
        parent_order_id: Optional[str],
        obligation_id: Optional[str] = None,
    ) -> Order:
        self._order_seq += 1
        order = Order(
            order_id=f"{self._config.symbol}-{side.value[0]}-{self._order_seq}",
            symbol=self._config.symbol,
            side=side,
            price=price,
            qty=qty,
            level=level,
            parent_order_id=parent_order_id,
            obligation_id=obligation_id,
        )
        self._orders[order.order_id] = order
        self._emit("ORDER_CREATED", order_id=order.order_id,
                   obligation_id=obligation_id,
                   details={"side": side.value, "price": price, "qty": qty,
                            "level": level})
        for state in (OrderState.VALIDATED, OrderState.SUBMITTED, OrderState.OPEN):
            state_machine.transition(order, state)
            self._emit(f"ORDER_{state.value}", order_id=order.order_id,
                       obligation_id=obligation_id)
        return order

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def _emit(
        self,
        event_type: str,
        order_id: Optional[str] = None,
        obligation_id: Optional[str] = None,
        details: Optional[dict] = None,
    ) -> None:
        self._events.append(
            Event(
                event_type=event_type,
                timestamp=self._clock(),
                order_id=order_id,
                obligation_id=obligation_id,
                details=details or {},
            )
        )

    def _record_risk_event(
        self,
        event_type: str,
        details: dict,
        obligation_id: Optional[str] = None,
    ) -> None:
        event = Event(
            event_type=event_type,
            timestamp=self._clock(),
            obligation_id=obligation_id,
            details=details,
        )
        self._events.append(event)
        self._risk_events.append(event)

    # ------------------------------------------------------------------
    # snapshot / restore
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "started": self._started,
                "order_seq": self._order_seq,
                "obligation_seq": self._obligation_seq,
                "orders": {oid: o.to_dict() for oid, o in self._orders.items()},
                "processed_fill_ids": sorted(self._processed_fill_ids),
                "generation_keys": sorted(self._generation_keys),
                "inventory": self._inventory.to_dict(),
                "buybacks": self._buybacks.to_dict(),
                "events": [e.to_dict() for e in self._events],
                "risk_events": [e.to_dict() for e in self._risk_events],
                "realized_pnl": self._realized_pnl,
            }

    @classmethod
    def restore(cls, config: LadderConfig, snapshot: dict) -> "LadderEngine":
        """Rebuild an identical engine. Does NOT re-run start()."""
        engine = cls(config)
        engine._started = snapshot["started"]
        engine._order_seq = snapshot["order_seq"]
        engine._obligation_seq = snapshot["obligation_seq"]
        engine._orders = {
            oid: Order.from_dict(o) for oid, o in snapshot["orders"].items()
        }
        engine._processed_fill_ids = set(snapshot["processed_fill_ids"])
        engine._generation_keys = set(snapshot["generation_keys"])
        engine._inventory = Inventory.from_dict(snapshot["inventory"])
        engine._buybacks = BuybackBook.from_dict(snapshot["buybacks"])
        engine._events = [Event.from_dict(e) for e in snapshot["events"]]
        engine._risk_events = [Event.from_dict(e) for e in snapshot["risk_events"]]
        engine._realized_pnl = snapshot["realized_pnl"]
        return engine
