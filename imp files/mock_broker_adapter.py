"""Mock broker adapter for testing the Trade Lifecycle Monitoring Engine.

This adapter simulates a real broker: it accepts exit orders and, after a short
delay, reports a fill via the registered callback. It is NOT for production.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from trade_lifecycle_monitoring_engine import BrokerAdapter, Trade

log = logging.getLogger("MockBroker")

__all__ = ["MockBrokerAdapter"]


class MockBrokerAdapter(BrokerAdapter):
    """In-memory broker adapter that fills exit orders after a configurable delay.

    Parameters
    ----------
    fill_delay
        Seconds to wait before reporting a fill. Default 0.2s.
    slippage
        Price offset applied on fill to simulate real market impact.
        BUY exits fill slightly below the trigger; SELL exits fill slightly above.
    """

    def __init__(self, fill_delay: float = 0.2, slippage: float = 0.05) -> None:
        super().__init__()
        self.fill_delay = float(fill_delay)
        self.slippage = float(slippage)
        self._order_counter = 0
        self._tasks: set[asyncio.Task] = set()

    async def place_exit_order(self, trade: Trade, exit_reason: str) -> str:
        """Accept the exit order and schedule a simulated fill."""
        self._order_counter += 1
        exit_order_id = f"EXIT-{trade.trade_id}-{self._order_counter}"
        log.info(
            "MOCK_BROKER_PLACE_EXIT | trade_id=%s reason=%s exit_order_id=%s",
            trade.trade_id,
            exit_reason,
            exit_order_id,
        )

        # Determine simulated fill price based on exit reason and side.
        if exit_reason == "TARGET":
            base_price = trade.tp
        elif exit_reason == "STOPLOSS":
            base_price = trade.sl
        else:
            # Time/manual exit: use last known entry price as approximation.
            base_price = trade.entry_price

        # Apply simple slippage.
        if trade.side == "BUY":
            fill_price = base_price - self.slippage
        else:
            fill_price = base_price + self.slippage

        task = asyncio.create_task(
            self._delayed_fill(trade.trade_id, fill_price, exit_reason),
            name=f"mock-fill-{exit_order_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        return exit_order_id

    async def _delayed_fill(
        self,
        trade_id: str,
        fill_price: float,
        exit_reason: str,
    ) -> None:
        await asyncio.sleep(self.fill_delay)
        await self._notify_fill(
            trade_id=trade_id,
            exit_price=fill_price,
            exit_time=datetime.now(timezone.utc),
            exit_reason=exit_reason,
        )
