"""Paper market feed (Milestone D) — clearly SIMULATED prices.

An asyncio task started with the FastAPI lifespan ticks every TICK_SECONDS.

Price model: per symbol (one walker per symbol, shared by all sessions on
that symbol) a sine oscillation plus gaussian noise around an anchor of
reference_price + sell_gap. Amplitude ~2.2x sell_gap and a 40s period make
prices cross sell levels on the way up and buyback levels on the way down
within ~30-60s.

Session-state rules:
- RUNNING    -> quotes update AND paper execution.
- PAUSED     -> quotes update, but NO fills.
- STOPPED / EMERGENCY -> neither; a symbol with only such sessions stops
  ticking (walker is left in place, no quote updates).

Paper execution: marketable OPEN/PARTIALLY_FILLED limit orders are filled
through ladder_service.process_fill (the same path as the fill endpoint,
with unique paper fill_ids) AT THE LIMIT PRICE — a SELL limit fills when
ltp >= limit, a BUY limit fills when ltp <= limit. Newly generated orders
become eligible on the NEXT tick (no instant cascade inside one tick).

Set PAPER_FEED_ENABLED=0/false/no to disable the background task (tests do
this and drive tick_once() manually).
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import uuid
from typing import Dict, Optional

from backend.app.database.base import get_session_factory
from backend.app.database.models import OrderRow, SessionState, StrategySession
from backend.app.services import quotes
from backend.app.services.ladder_service import ServiceError, ladder_service

TICK_SECONDS = 1.0
PERIOD_TICKS = 40.0  # ~40s full oscillation

_ENABLED_VALUES = {"1", "true", "yes", "on"}


def feed_enabled() -> bool:
    return os.environ.get("PAPER_FEED_ENABLED", "1").lower() in _ENABLED_VALUES


class _Walker:
    """Sine oscillation + gaussian noise around a fixed anchor."""

    def __init__(self, anchor: float, gap: float) -> None:
        self.anchor = anchor
        self.amplitude = max(2.2 * gap, 1.0)
        self.step = 2 * math.pi / PERIOD_TICKS
        self.phase = 0.0
        self.noise_sigma = 0.05 * gap
        self.ltp = anchor

    def tick(self) -> float:
        self.phase += self.step
        self.ltp = (
            self.anchor
            + self.amplitude * math.sin(self.phase)
            + random.gauss(0.0, self.noise_sigma)
        )
        return self.ltp

    def force(self, price: float) -> None:
        """Pin the walker to an exact price (test/demo hook)."""
        self.anchor = price
        self.amplitude = 0.0
        self.noise_sigma = 0.0
        self.phase = 0.0
        self.ltp = price


class PaperFeed:
    def __init__(self) -> None:
        self._task: Optional[asyncio.Task] = None
        self._walkers: Dict[str, _Walker] = {}
        # async callback(session_id) invoked after a session's state changed
        self.on_update = None

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    def reset(self) -> None:
        """Clear walkers and quotes (test isolation)."""
        self._walkers.clear()
        quotes.clear()

    def force_price(self, symbol: str, price: float) -> None:
        """Pin a symbol's price (test/demo hook)."""
        walker = self._walkers.get(symbol)
        if walker is None:
            walker = self._walkers[symbol] = _Walker(price, 1.0)
        walker.force(price)

    async def _run(self) -> None:
        while True:
            try:
                await self.tick_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # the feed must never crash the app
            await asyncio.sleep(TICK_SECONDS)

    async def tick_once(self) -> None:
        db = get_session_factory()()
        try:
            sessions = (
                db.query(StrategySession)
                .filter(
                    StrategySession.state.in_(
                        [SessionState.RUNNING, SessionState.PAUSED]
                    )
                )
                .all()
            )
            # 1. tick one walker per symbol (RUNNING + PAUSED get prices)
            ltps: Dict[str, float] = {}
            for session in sessions:
                cfg = session.config_snapshot
                symbol = cfg.get("symbol")
                if not symbol or symbol in ltps:
                    continue
                gap = float(cfg.get("sell_gap", 1.0))
                walker = self._walkers.get(symbol)
                if walker is None:
                    walker = self._walkers[symbol] = _Walker(
                        float(cfg.get("reference_price", 0.0)) + gap, gap
                    )
                ltps[symbol] = walker.tick()
                quotes.set_ltp(symbol, ltps[symbol])
            # 2. paper execution for RUNNING sessions only
            for session in sessions:
                if session.state != SessionState.RUNNING:
                    continue
                symbol = session.config_snapshot.get("symbol")
                ltp = ltps.get(symbol)
                if ltp is None:
                    continue
                changed = self._execute(db, session, ltp)
                if changed and self.on_update is not None:
                    try:
                        await self.on_update(session.id)
                    except Exception:
                        pass
        finally:
            db.close()

    def _execute(self, db, session: StrategySession, ltp: float) -> bool:
        open_orders = (
            db.query(OrderRow)
            .filter(
                OrderRow.session_id == session.id,
                OrderRow.status.in_(["OPEN", "PARTIALLY_FILLED"]),
            )
            .all()
        )
        changed = False
        for order in open_orders:
            marketable = (
                order.side == "SELL"
                and ltp >= order.limit_price
                or order.side == "BUY"
                and ltp <= order.limit_price
            )
            if not marketable:
                continue
            try:
                ladder_service.process_fill(
                    db,
                    session,
                    fill_id=f"paper-{uuid.uuid4().hex[:12]}",
                    order_ref=order.order_ref,
                    qty=order.qty - order.filled_qty,
                    price=order.limit_price,  # realistic: fill AT the limit
                    is_paper=True,
                )
                changed = True
            except ServiceError:
                pass  # session raced to a non-running state, etc.
        return changed


paper_feed = PaperFeed()
