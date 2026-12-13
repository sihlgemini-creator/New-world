"""LadderService — bridges the in-memory LadderEngine to the database.

The service is stateless: the engine is rebuilt from strategy_runtime_state
on every operation, mutated, and persisted back (orders, obligations, fills,
inventory/pnl ledger entries, events, snapshot) inside ONE DB transaction.
Recovery therefore never re-runs start() and never duplicates the initial
SELL order.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from sqlalchemy.orm import Session

from backend.app.database.models import (
    AuditLog,
    BuybackObligationRow,
    InventoryLedgerEntry,
    OrderFill,
    OrderRow,
    PnlLedgerEntry,
    RiskEventRow,
    SessionState,
    StrategyConfig,
    StrategyEventRow,
    StrategyRuntimeState,
    StrategySession,
)
from backend.app.services import quotes as quotes_store
from backend.app.services.holdings_service import HoldingsError, check_holdings
from backend.app.strategies.price_ladder import (
    Fill,
    LadderConfig,
    LadderEngine,
    ObligationStatus,
    Order,
    OrderSide,
    OrderState,
)


class ServiceError(Exception):
    """Business-rule violation; `status_code` maps to an HTTP response."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _config_from_snapshot(snapshot: dict) -> LadderConfig:
    return LadderConfig(**snapshot)


def load_engine(session: StrategySession) -> LadderEngine:
    """Rebuild the engine from persisted runtime state (restart recovery)."""
    config = _config_from_snapshot(session.config_snapshot)
    runtime = session.runtime_state
    if runtime is None:
        engine = LadderEngine(config)
        engine._started = True  # session exists -> start() must not re-fire
        return engine
    engine_snapshot = runtime.snapshot["engine"]
    return LadderEngine.restore(config, engine_snapshot)


class LadderService:
    # ------------------------------------------------------------------
    # session lifecycle
    # ------------------------------------------------------------------
    def create_session(
        self, db: Session, *, client_id: int, config_id: int
    ) -> StrategySession:
        config = db.get(StrategyConfig, config_id)
        if config is None or config.client_id != client_id:
            raise ServiceError("strategy config not found", 404)
        session = StrategySession(
            client_id=client_id,
            config_id=config_id,
            state=SessionState.CREATED,
            config_snapshot=dict(config.snapshot),
        )
        db.add(session)
        db.flush()
        self._audit(db, client_id, "SESSION_CREATED", {"session_id": session.id})
        db.commit()
        return session

    def start_session(self, db: Session, session: StrategySession) -> StrategySession:
        if session.state not in (SessionState.CREATED, SessionState.BLOCKED):
            raise ServiceError(f"cannot start session in state {session.state}", 409)
        # Pre-trade holdings gate: verify the client owns enough of the
        # stock before any order is generated.
        try:
            holdings = check_holdings(db, session.client_id, session.config_snapshot)
        except HoldingsError as exc:
            raise ServiceError(str(exc), 400)
        session.holdings_info = holdings
        if not holdings["sufficient"]:
            session.state = SessionState.BLOCKED
            message = (
                f"INSUFFICIENT HOLDINGS — client has {holdings['actual_qty']}, "
                f"needs {holdings['required_qty']}"
            )
            db.add(
                RiskEventRow(
                    session_id=session.id,
                    event_type="HOLDINGS_BLOCKED",
                    details={"reason": message, **holdings},
                )
            )
            self._audit(db, session.client_id, "SESSION_BLOCKED_HOLDINGS",
                        {"session_id": session.id, **holdings})
            db.commit()
            raise ServiceError(message, 409)
        engine = LadderEngine(_config_from_snapshot(session.config_snapshot))
        engine.start()
        for order in engine.orders.values():
            db.add(self._order_row(session, order))
        session.state = SessionState.RUNNING
        db.flush()
        self._persist_runtime(db, session, engine, persisted_events_before=0,
                              persisted_risk_before=0)
        self._audit(db, session.client_id, "SESSION_STARTED",
                    {"session_id": session.id})
        db.commit()
        return session

    def _set_state(
        self,
        db: Session,
        session: StrategySession,
        allowed_from: tuple[str, ...],
        target: str,
        action: str,
    ) -> StrategySession:
        if session.state not in allowed_from:
            raise ServiceError(
                f"cannot {action} session in state {session.state}", 409
            )
        session.state = target
        self._audit(db, session.client_id, action, {"session_id": session.id})
        db.commit()
        return session

    def pause_session(self, db, session):
        return self._set_state(db, session, (SessionState.RUNNING,),
                               SessionState.PAUSED, "SESSION_PAUSED")

    def resume_session(self, db, session):
        return self._set_state(db, session, (SessionState.PAUSED,),
                               SessionState.RUNNING, "SESSION_RESUMED")

    def stop_session(self, db, session):
        return self._set_state(db, session,
                               (SessionState.RUNNING, SessionState.PAUSED),
                               SessionState.STOPPED, "SESSION_STOPPED")

    def emergency_stop_session(self, db, session):
        return self._set_state(
            db, session,
            (SessionState.CREATED, SessionState.RUNNING, SessionState.PAUSED),
            SessionState.EMERGENCY, "SESSION_EMERGENCY_STOP",
        )

    # ------------------------------------------------------------------
    # fills
    # ------------------------------------------------------------------
    def process_fill(
        self,
        db: Session,
        session: StrategySession,
        *,
        fill_id: str,
        order_ref: str,
        qty: int,
        price: float,
        is_paper: bool = False,
    ) -> dict:
        if session.state != SessionState.RUNNING:
            raise ServiceError(
                f"session {session.id} is not RUNNING (state={session.state})", 409
            )
        # Idempotency at the DB boundary: unique fill_id.
        existing = (
            db.query(OrderFill).filter(OrderFill.fill_id == fill_id).one_or_none()
        )
        if existing is not None:
            return {"status": "duplicate", "fill_id": fill_id, "generated": []}

        engine = load_engine(session)
        runtime = session.runtime_state
        persisted_events = runtime.snapshot["persisted_events"]
        persisted_risk = runtime.snapshot["persisted_risk_events"]
        confirmed_before = engine.inventory.confirmed
        realized_before = engine.realized_pnl

        generated = engine.on_fill(
            Fill(fill_id=fill_id, order_id=order_ref, qty=qty, price=price)
        )
        if fill_id not in engine.processed_fill_ids:
            raise ServiceError(
                f"fill could not be applied to order {order_ref} "
                "(unknown or not open)",
                400,
            )

        order_row = (
            db.query(OrderRow)
            .filter(
                OrderRow.session_id == session.id, OrderRow.order_ref == order_ref
            )
            .one_or_none()
        )
        db.add(
            OrderFill(
                fill_id=fill_id,
                order_id=order_row.id,
                session_id=session.id,
                qty=qty,
                price=price,
                is_paper=is_paper,
            )
        )
        self._sync_orders(db, session, engine)
        self._sync_obligations(db, session, engine)

        # Inventory ledger: only confirmed fills move confirmed inventory.
        order = engine.orders[order_ref]
        delta = engine.inventory.confirmed - confirmed_before
        if delta != 0:
            db.add(
                InventoryLedgerEntry(
                    session_id=session.id,
                    client_id=session.client_id,
                    fill_id=fill_id,
                    change_qty=delta,
                    reason="SELL_FILL" if order.side == OrderSide.SELL else "BUY_FILL",
                    confirmed_after=engine.inventory.confirmed,
                )
            )

        # P&L ledger: one entry per newly completed cycle.
        if engine.realized_pnl != realized_before:
            for ev in engine.events[persisted_events:]:
                if ev.event_type == "CYCLE_COMPLETED":
                    db.add(
                        PnlLedgerEntry(
                            session_id=session.id,
                            client_id=session.client_id,
                            obligation_ref=ev.obligation_id,
                            matched_qty=ev.details.get("matched_qty", 0),
                            sell_exec_price=ev.details.get("sell_exec_price", 0.0),
                            cycle_pnl=ev.details.get("cycle_pnl", 0.0),
                        )
                    )

        self._persist_runtime(db, session, engine, persisted_events, persisted_risk)
        db.commit()
        return {
            "status": "processed",
            "fill_id": fill_id,
            "generated": [self._order_dict(o) for o in generated],
        }

    # ------------------------------------------------------------------
    # persistence helpers (all inside the caller's transaction)
    # ------------------------------------------------------------------
    def _order_row(self, session: StrategySession, order: Order) -> OrderRow:
        return OrderRow(
            order_ref=order.order_id,
            client_id=session.client_id,
            session_id=session.id,
            symbol=order.symbol,
            side=order.side.value,
            order_type=order.order_type.value,
            limit_price=order.price,
            qty=order.qty,
            filled_qty=order.filled_qty,
            status=order.state.value,
            broker_order_id=None,
            parent_order_ref=order.parent_order_id,
            cycle_ref=order.obligation_id,
            level=order.level,
        )

    def _sync_orders(self, db: Session, session: StrategySession,
                     engine: LadderEngine) -> None:
        existing = {
            row.order_ref: row
            for row in db.query(OrderRow)
            .filter(OrderRow.session_id == session.id)
            .all()
        }
        for order in engine.orders.values():
            row = existing.get(order.order_id)
            if row is None:
                db.add(self._order_row(session, order))
            else:
                row.filled_qty = order.filled_qty
                row.status = order.state.value

    def _sync_obligations(self, db: Session, session: StrategySession,
                          engine: LadderEngine) -> None:
        existing = {
            row.obligation_ref: row
            for row in db.query(BuybackObligationRow)
            .filter(BuybackObligationRow.session_id == session.id)
            .all()
        }
        for ob in engine.buybacks.all():
            row = existing.get(ob.obligation_id)
            if row is None:
                db.add(
                    BuybackObligationRow(
                        obligation_ref=ob.obligation_id,
                        session_id=session.id,
                        sell_order_ref=ob.sell_order_id,
                        fill_id=ob.fill_id,
                        qty=ob.qty,
                        filled_qty=ob.filled_qty,
                        remaining_qty=ob.remaining_qty,
                        sell_exec_price=ob.sell_exec_price,
                        buy_price=ob.buy_price,
                        status=ob.status.value,
                        realized_pnl=ob.realized_pnl,
                    )
                )
            else:
                row.filled_qty = ob.filled_qty
                row.remaining_qty = ob.remaining_qty
                row.status = ob.status.value
                row.realized_pnl = ob.realized_pnl

    def _persist_runtime(
        self,
        db: Session,
        session: StrategySession,
        engine: LadderEngine,
        persisted_events_before: int,
        persisted_risk_before: int,
    ) -> None:
        for ev in engine.events[persisted_events_before:]:
            db.add(
                StrategyEventRow(
                    session_id=session.id,
                    event_type=ev.event_type,
                    order_ref=ev.order_id,
                    obligation_ref=ev.obligation_id,
                    details=ev.details,
                    event_timestamp=ev.timestamp,
                )
            )
        for ev in engine.risk_events[persisted_risk_before:]:
            db.add(
                RiskEventRow(
                    session_id=session.id,
                    event_type=ev.event_type,
                    obligation_ref=ev.obligation_id,
                    details=ev.details,
                )
            )
        snapshot = {
            "engine": engine.snapshot(),
            "persisted_events": len(engine.events),
            "persisted_risk_events": len(engine.risk_events),
        }
        runtime = session.runtime_state
        if runtime is None:
            db.add(StrategyRuntimeState(session_id=session.id, snapshot=snapshot))
        else:
            runtime.snapshot = snapshot

    def _audit(self, db: Session, client_id: Optional[int], action: str,
               details: dict) -> None:
        db.add(AuditLog(client_id=client_id, action=action, details=details))

    # ------------------------------------------------------------------
    # dashboard payload
    # ------------------------------------------------------------------
    @staticmethod
    def _order_dict(order: Order) -> dict:
        return {
            "order_ref": order.order_id,
            "side": order.side.value,
            "price": order.price,
            "qty": order.qty,
            "filled_qty": order.filled_qty,
            "remaining_qty": order.remaining_qty,
            "state": order.state.value,
            "level": order.level,
            "parent_order_ref": order.parent_order_id,
            "obligation_ref": order.obligation_id,
        }

    def build_state_payload(self, db: Session, session: StrategySession) -> dict:
        engine = load_engine(session)
        orders = list(engine.orders.values())
        sells = sorted(
            (o for o in orders if o.side == OrderSide.SELL), key=lambda o: o.level
        )
        buys = [o for o in orders if o.side == OrderSide.BUY]
        obligations = engine.buybacks.all()
        inventory = engine.inventory

        sold_qty = sum(o.filled_qty for o in sells)
        bought_qty = sum(o.filled_qty for o in buys)
        completed = [ob for ob in obligations
                     if ob.status == ObligationStatus.COMPLETED]

        daily_pnl = (
            db.query(PnlLedgerEntry)
            .filter(PnlLedgerEntry.session_id == session.id)
            .all()
        )

        return {
            "session_id": session.id,
            "client_id": session.client_id,
            "state": session.state,
            "config": session.config_snapshot,
            # Latest SIMULATED paper-feed quote for this symbol (None if the
            # feed isn't ticking this symbol).
            "quote": quotes_store.get(session.config_snapshot.get("symbol")),
            "holdings": session.holdings_info,
            "ladder_levels": [
                {
                    "level": o.level,
                    "price": o.price,
                    "qty": o.qty,
                    "filled_qty": o.filled_qty,
                    "state": o.state.value,
                    "order_ref": o.order_id,
                }
                for o in sells
            ],
            "active_sell_orders": [
                self._order_dict(o) for o in sells if o.is_active
            ],
            "active_buyback_orders": [
                self._order_dict(o) for o in buys if o.is_active
            ],
            "buyback_obligations": [
                {
                    "obligation_ref": ob.obligation_id,
                    "qty": ob.qty,
                    "filled_qty": ob.filled_qty,
                    "remaining_qty": ob.remaining_qty,
                    "sell_exec_price": ob.sell_exec_price,
                    "buy_price": ob.buy_price,
                    "status": ob.status.value,
                    "realized_pnl": ob.realized_pnl,
                }
                for ob in obligations
            ],
            "inventory": {
                "starting": engine.config.starting_inventory,
                "confirmed": inventory.confirmed,
                "reserved": inventory.reserved,
                "available": inventory.available,
                "sold": sold_qty,
                "bought": bought_qty,
                "outstanding_buyback": engine.buybacks.outstanding_qty,
            },
            "pnl": {
                "realized": engine.realized_pnl,
                "daily": sum(e.cycle_pnl for e in daily_pnl),
            },
            "counts": {
                "completed_cycles": len(completed),
                "rejected_orders": len(
                    [o for o in orders if o.state == OrderState.REJECTED]
                ),
                "cancelled_orders": len(
                    [o for o in orders if o.state == OrderState.CANCELLED]
                ),
            },
            "recent_events": [
                {
                    "event_type": ev.event_type,
                    "timestamp": ev.timestamp,
                    "order_ref": ev.order_id,
                    "obligation_ref": ev.obligation_id,
                    "details": ev.details,
                }
                for ev in engine.events[-50:]
            ],
        }


ladder_service = LadderService()
