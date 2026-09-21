"""Trade Lifecycle Monitoring Engine — Module 5.

Single responsibility: monitor every live trade after broker entry confirmation,
detect TP / SL / time exit / manual exit, send exit orders, wait for broker
confirmation, and persist completed trades to DuckDB so the Rolling Position
Sizing Engine can use them for the next trade's rolling win rate.

This module contains NO strategy logic, NO Hawkes math, NO rolling position
sizing logic, and NO quantity allocation logic. It only reacts to market data
and broker events.

Pipeline position
-----------------
Broker Order Executed
        │
        ▼
Trade Lifecycle Monitoring Engine
        │
        ▼
DuckDB Trade History
        │
        ▼
Rolling Position Sizing Engine (Next Trade)
"""
from __future__ import annotations

import asyncio
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine

import duckdb
import pandas as pd

from config import (
    COMPLETED_STATUS,
    DUCKDB_PATH,
    EXIT_REASON_MANUAL_EXIT,
    EXIT_REASON_STOPLOSS,
    EXIT_REASON_TARGET,
    EXIT_REASON_TIME_EXIT,
    LOSS_RESULT,
    OPEN_STATUS,
    WIN_RESULT,
)

log = logging.getLogger("TradeLifecycleMonitor")

__all__ = [
    "BrokerAdapter",
    "Trade",
    "TradeLifecycleMonitor",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Trade:
    """In-memory representation of an open trade being monitored."""

    trade_id: str
    broker_order_id: str
    symbol: str
    side: str  # "BUY" or "SELL"
    entry_price: float
    entry_time: datetime
    sl: float
    tp: float
    quantity: int
    passive_qty: int
    bullbear_qty: int
    trade_category: str
    strategy: str
    exit_time: time  # strategy-level time-of-day exit, e.g. 15:15
    exit_sent: bool = False
    exit_order_id: str | None = None
    exit_reason: str | None = None

    def __post_init__(self) -> None:
        if self.side not in ("BUY", "SELL"):
            raise ValueError(f"side must be BUY or SELL, got {self.side}")
        if self.entry_price <= 0:
            raise ValueError("entry_price must be positive")
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")


# ---------------------------------------------------------------------------
# Broker adapter interface
# ---------------------------------------------------------------------------
class BrokerAdapter(ABC):
    """Abstract broker adapter.

    Implementations must place exit orders with the broker and call the
    registered fill callback when the broker confirms a fill.
    """

    def __init__(self) -> None:
        self._fill_callback: Callable[[str, float, datetime, str], Coroutine[Any, Any, None]] | None = None

    def register_fill_callback(
        self,
        callback: Callable[[str, float, datetime, str], Coroutine[Any, Any, None]],
    ) -> None:
        """Register the callback the broker adapter invokes on a fill."""
        self._fill_callback = callback

    async def _notify_fill(
        self,
        trade_id: str,
        exit_price: float,
        exit_time: datetime,
        exit_reason: str,
    ) -> None:
        """Convenience helper for implementations to report a fill."""
        if self._fill_callback is not None:
            await self._fill_callback(trade_id, exit_price, exit_time, exit_reason)
        else:
            log.warning("No fill callback registered; cannot report fill for %s", trade_id)

    @abstractmethod
    async def place_exit_order(
        self,
        trade: Trade,
        exit_reason: str,
    ) -> str:
        """Submit an exit order to the broker.

        Returns
        -------
        str
            The broker's exit order id. The adapter must later call the fill
            callback with this trade_id when the broker confirms the fill.
        """


# ---------------------------------------------------------------------------
# Monitoring engine
# ---------------------------------------------------------------------------
class TradeLifecycleMonitor:
    """Production-grade async trade lifecycle monitor.

    Parameters
    ----------
    broker_adapter
        Concrete ``BrokerAdapter`` used to place exit orders.
    db_path
        DuckDB file path. Defaults to ``config.DUCKDB_PATH``.
    exit_time_check_interval
        Seconds between periodic exit-time checks.
    """

    def __init__(
        self,
        broker_adapter: BrokerAdapter,
        db_path: Path | str | None = None,
        exit_time_check_interval: float = 1.0,
    ) -> None:
        self.broker = broker_adapter
        self.db_path = Path(db_path) if db_path else Path(DUCKDB_PATH)
        self.exit_time_check_interval = float(exit_time_check_interval)

        # Runtime state
        self._open_trades: dict[str, Trade] = {}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._shutdown_event = asyncio.Event()
        self._started = False

        # Ensure schema exists synchronously at construction time.
        self._ensure_schema()
        self.broker.register_fill_callback(self.on_exit_filled)

    # ------------------------------------------------------------------
    # Schema / persistence
    # ------------------------------------------------------------------
    def _ensure_schema(self) -> None:
        """Create the trade_history table if it does not exist."""
        schema = f"""
        CREATE TABLE IF NOT EXISTS trade_history (
            trade_id TEXT PRIMARY KEY,
            broker_order_id TEXT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_time TIMESTAMP NOT NULL,
            entry_price DOUBLE NOT NULL,
            sl DOUBLE,
            tp DOUBLE,
            status TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            passive_qty INTEGER NOT NULL DEFAULT 0,
            bullbear_qty INTEGER NOT NULL DEFAULT 0,
            trade_category TEXT,
            strategy TEXT,
            exit_price DOUBLE,
            exit_time TIMESTAMP,
            return_pct DOUBLE,
            pnl DOUBLE,
            result TEXT,
            exit_reason TEXT,
            duration_seconds INTEGER,
            exit_sent BOOLEAN DEFAULT FALSE,
            exit_order_id TEXT
        )
        """
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(schema)

    def _with_connection(self) -> duckdb.DuckDBPyConnection:
        """Open a new short-lived DuckDB connection."""
        return duckdb.connect(str(self.db_path))

    async def _execute(
        self,
        func: Callable[[duckdb.DuckDBPyConnection], Any],
    ) -> Any:
        """Run a synchronous DuckDB operation under an async lock."""
        async with self._lock:
            return await asyncio.to_thread(self._run_in_connection, func)

    def _run_in_connection(
        self,
        func: Callable[[duckdb.DuckDBPyConnection], Any],
    ) -> Any:
        """Synchronous helper that opens a connection, runs func, closes it."""
        with self._with_connection() as conn:
            return func(conn)

    # ------------------------------------------------------------------
    # Public lifecycle hooks
    # ------------------------------------------------------------------
    async def start(self) -> None:
        """Start the monitor and resume any open trades from DuckDB."""
        if self._started:
            return
        self._started = True

        # Restart recovery: load all OPEN trades from DB.
        await self._recover_open_trades()

        # Start background tasks.
        self._tasks.add(asyncio.create_task(self._exit_time_monitor(), name="exit-time-monitor"))
        log.info("Trade Lifecycle Monitor started; %d open trades recovered", len(self._open_trades))

    async def stop(self) -> None:
        """Graceful shutdown. Background tasks are cancelled and awaited."""
        self._shutdown_event.set()
        if self._tasks:
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
        log.info("Trade Lifecycle Monitor stopped")

    async def on_entry_filled(self, trade_info: dict[str, Any]) -> Trade:
        """Called by the Execution Engine / broker when the entry order fills.

        Immediately inserts the trade into DuckDB with status OPEN and begins
        monitoring.
        """
        start = datetime.now(timezone.utc)

        trade = Trade(
            trade_id=str(trade_info["trade_id"]),
            broker_order_id=str(trade_info["broker_order_id"]),
            symbol=str(trade_info["symbol"]),
            side=str(trade_info["side"]).upper(),
            entry_price=float(trade_info["entry_price"]),
            entry_time=self._normalize_dt(trade_info["entry_time"]),
            sl=float(trade_info["sl"]),
            tp=float(trade_info["tp"]),
            quantity=int(trade_info["quantity"]),
            passive_qty=int(trade_info.get("passive_qty", 0)),
            bullbear_qty=int(trade_info.get("bullbear_qty", 0)),
            trade_category=str(trade_info.get("trade_category", "")),
            strategy=str(trade_info.get("strategy", "")),
            exit_time=self._normalize_time(trade_info["exit_time"]),
        )

        await self._execute(lambda conn: self._insert_open_trade(conn, trade))
        self._open_trades[trade.trade_id] = trade

        elapsed = (datetime.now(timezone.utc) - start).total_seconds()
        log.info(
            "TRADE_OPEN | trade_id=%s symbol=%s side=%s qty=%s entry=%s sl=%s tp=%s category=%s time=%.4fs",
            trade.trade_id,
            trade.symbol,
            trade.side,
            trade.quantity,
            trade.entry_price,
            trade.sl,
            trade.tp,
            trade.trade_category,
            elapsed,
        )
        return trade

    async def on_tick(self, symbol: str, price: float, timestamp: datetime | None = None) -> None:
        """Called by the tick feed for every new tick.

        Evaluates SL and TP for all open trades of the given symbol.
        """
        if not self._open_trades:
            return

        now = timestamp or datetime.now(timezone.utc)
        trades = [t for t in self._open_trades.values() if t.symbol == symbol and not t.exit_sent]

        for trade in trades:
            reason = self._check_sl_tp(trade, price)
            if reason:
                log.info(
                    "TICK_TRIGGER | trade_id=%s symbol=%s price=%s reason=%s",
                    trade.trade_id,
                    symbol,
                    price,
                    reason,
                )
                await self._trigger_exit(trade, reason)

    async def on_manual_exit(
        self,
        trade_id: str,
        exit_price: float,
        exit_time: datetime | None = None,
    ) -> None:
        """Called by the broker when a position is closed manually."""
        trade = self._open_trades.get(trade_id)
        if trade is None:
            log.warning("Manual exit received for unknown/already-closed trade %s", trade_id)
            return
        if trade.exit_sent:
            log.info("Manual exit ignored for %s: exit already sent", trade_id)
            return

        trade.exit_sent = True
        trade.exit_reason = EXIT_REASON_MANUAL_EXIT
        await self._close_trade(trade, exit_price, exit_time or datetime.now(timezone.utc))

    async def on_exit_filled(
        self,
        trade_id: str,
        exit_price: float,
        exit_time: datetime,
        exit_reason: str,
    ) -> None:
        """Called by the broker adapter when the exit order is filled."""
        trade = self._open_trades.get(trade_id)
        if trade is None:
            log.warning("Exit fill received for unknown/already-closed trade %s", trade_id)
            return

        # Defensive: fill may arrive after a manual exit already closed it.
        if trade.exit_sent and trade.exit_reason and trade.exit_reason != exit_reason:
            log.info(
                "Exit fill for %s ignored; trade already closed with reason=%s",
                trade_id,
                trade.exit_reason,
            )
            return

        await self._close_trade(trade, exit_price, exit_time)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    async def _recover_open_trades(self) -> None:
        """Load all OPEN trades from DuckDB on startup."""
        rows = await self._execute(
            lambda conn: conn.execute(
                "SELECT * FROM trade_history WHERE status = ?", (OPEN_STATUS,)
            ).fetchdf().to_dict("records")
        )

        for row in rows:
            try:
                trade = Trade(
                    trade_id=str(row["trade_id"]),
                    broker_order_id=str(row["broker_order_id"]),
                    symbol=str(row["symbol"]),
                    side=str(row["side"]).upper(),
                    entry_price=float(row["entry_price"]),
                    entry_time=self._normalize_dt(row["entry_time"]),
                    sl=float(row["sl"]),
                    tp=float(row["tp"]),
                    quantity=int(row["quantity"]),
                    passive_qty=int(row["passive_qty"]),
                    bullbear_qty=int(row["bullbear_qty"]),
                    trade_category=str(row["trade_category"]),
                    strategy=str(row["strategy"]),
                    exit_time=self._normalize_time(row["exit_time"]),
                    exit_sent=bool(row.get("exit_sent", False)),
                    exit_order_id=row.get("exit_order_id"),
                )
                self._open_trades[trade.trade_id] = trade
            except Exception as exc:
                log.exception("Failed to recover trade row %s: %s", row, exc)

        log.info("Recovered %d OPEN trades from DuckDB", len(self._open_trades))

    def _insert_open_trade(self, conn: duckdb.DuckDBPyConnection, trade: Trade) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO trade_history
            (trade_id, broker_order_id, symbol, side, entry_time, entry_price,
             sl, tp, status, quantity, passive_qty, bullbear_qty, trade_category,
             strategy, exit_time, exit_sent)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.broker_order_id,
                trade.symbol,
                trade.side,
                trade.entry_time,
                trade.entry_price,
                trade.sl,
                trade.tp,
                OPEN_STATUS,
                trade.quantity,
                trade.passive_qty,
                trade.bullbear_qty,
                trade.trade_category,
                trade.strategy,
                self._time_to_dt(trade.exit_time, trade.entry_time),
                False,
            ),
        )

    def _check_sl_tp(self, trade: Trade, price: float) -> str | None:
        """Return the exit reason if SL or TP is hit, else None."""
        if trade.exit_sent:
            return None

        if trade.side == "BUY":
            if price >= trade.tp:
                return EXIT_REASON_TARGET
            if price <= trade.sl:
                return EXIT_REASON_STOPLOSS
        else:  # SELL
            if price <= trade.tp:
                return EXIT_REASON_TARGET
            if price >= trade.sl:
                return EXIT_REASON_STOPLOSS
        return None

    async def _trigger_exit(self, trade: Trade, reason: str) -> None:
        """Mark exit as sent and ask the broker adapter to place the exit order."""
        if trade.exit_sent:
            return

        trade.exit_sent = True
        trade.exit_reason = reason

        try:
            exit_order_id = await self.broker.place_exit_order(trade, reason)
            trade.exit_order_id = exit_order_id
            log.info(
                "EXIT_ORDER_SENT | trade_id=%s reason=%s exit_order_id=%s",
                trade.trade_id,
                reason,
                exit_order_id,
            )
            # Persist the exit_sent flag so duplicate ticks cannot re-trigger.
            await self._execute(
                lambda conn: conn.execute(
                    "UPDATE trade_history SET exit_sent = TRUE, exit_order_id = ? WHERE trade_id = ?",
                    (exit_order_id, trade.trade_id),
                )
            )
        except Exception as exc:
            log.exception("EXIT_ORDER_FAILED | trade_id=%s reason=%s", trade.trade_id, reason)
            # Allow retry on next tick / time check by resetting exit_sent.
            trade.exit_sent = False
            trade.exit_reason = None

    async def _close_trade(
        self,
        trade: Trade,
        exit_price: float,
        exit_time: datetime,
    ) -> None:
        """Compute metrics, update DuckDB, and remove trade from monitoring."""
        start = datetime.now(timezone.utc)

        return_pct = self._compute_return_pct(trade, exit_price)
        pnl = self._compute_pnl(trade, exit_price)
        result = self._derive_result(trade, pnl)
        duration = int((exit_time - trade.entry_time).total_seconds())

        # Use the stored exit reason if available, otherwise derive from PnL.
        exit_reason = trade.exit_reason or self._derive_reason_from_result(result)

        await self._execute(
            lambda conn: conn.execute(
                """
                UPDATE trade_history
                SET status = ?,
                    exit_price = ?,
                    exit_time = ?,
                    return_pct = ?,
                    pnl = ?,
                    result = ?,
                    exit_reason = ?,
                    duration_seconds = ?,
                    exit_sent = TRUE
                WHERE trade_id = ?
                """,
                (
                    COMPLETED_STATUS,
                    exit_price,
                    exit_time,
                    return_pct,
                    pnl,
                    result,
                    exit_reason,
                    duration,
                    trade.trade_id,
                ),
            )
        )

        self._open_trades.pop(trade.trade_id, None)
        elapsed = (datetime.now(timezone.utc) - start).total_seconds()
        log.info(
            "TRADE_CLOSED | trade_id=%s symbol=%s side=%s exit=%s reason=%s "
            "result=%s return=%.4f%% pnl=%.2f duration=%ss time=%.4fs",
            trade.trade_id,
            trade.symbol,
            trade.side,
            exit_price,
            exit_reason,
            result,
            return_pct,
            pnl,
            duration,
            elapsed,
        )

    async def _exit_time_monitor(self) -> None:
        """Background task that checks exit_time for all open trades."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=self.exit_time_check_interval,
                )
            except asyncio.TimeoutError:
                pass

            if self._shutdown_event.is_set():
                break

            now = datetime.now(timezone.utc)
            for trade in list(self._open_trades.values()):
                if trade.exit_sent:
                    continue
                if self._time_exit_reached(trade, now):
                    log.info(
                        "TIME_EXIT | trade_id=%s current_time=%s exit_time=%s",
                        trade.trade_id,
                        now.time(),
                        trade.exit_time,
                    )
                    await self._trigger_exit(trade, EXIT_REASON_TIME_EXIT)

    def _time_exit_reached(self, trade: Trade, now: datetime) -> bool:
        """Check whether the strategy's time-of-day exit has been reached."""
        if trade.exit_sent:
            return False
        current_time = now.time()
        # Same-day exit if current time >= exit time.
        if now.date() == trade.entry_time.date():
            return current_time >= trade.exit_time
        # Next-day or later: exit time has passed on a subsequent session.
        return now.date() > trade.entry_time.date()

    # ------------------------------------------------------------------
    # Calculation utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_return_pct(trade: Trade, exit_price: float) -> float:
        if trade.entry_price == 0 or not math.isfinite(exit_price):
            return 0.0
        if trade.side == "BUY":
            return ((exit_price - trade.entry_price) / trade.entry_price) * 100.0
        return ((trade.entry_price - exit_price) / trade.entry_price) * 100.0

    @staticmethod
    def _compute_pnl(trade: Trade, exit_price: float) -> float:
        if trade.side == "BUY":
            return (exit_price - trade.entry_price) * trade.quantity
        return (trade.entry_price - exit_price) * trade.quantity

    @staticmethod
    def _derive_result(trade: Trade, pnl: float) -> str:
        # If a specific reason already set the semantic, honour it.
        if trade.exit_reason == EXIT_REASON_TARGET:
            return WIN_RESULT
        if trade.exit_reason == EXIT_REASON_STOPLOSS:
            return LOSS_RESULT
        # Time exit / manual exit are decided by PnL sign.
        return WIN_RESULT if pnl >= 0 else LOSS_RESULT

    @staticmethod
    def _derive_reason_from_result(result: str) -> str:
        return EXIT_REASON_TARGET if result == WIN_RESULT else EXIT_REASON_STOPLOSS

    # ------------------------------------------------------------------
    # Time normalizers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_dt(value: Any) -> datetime:
        dt = pd.to_datetime(value)
        if isinstance(dt, datetime):
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        raise TypeError(f"Cannot normalize datetime from {value!r}")

    @staticmethod
    def _normalize_time(value: Any) -> time:
        if isinstance(value, time):
            return value
        if isinstance(value, datetime):
            return value.time()
        if isinstance(value, str):
            parts = value.replace(".", ":").split(":")
            hour = int(parts[0])
            minute = int(parts[1]) if len(parts) > 1 else 0
            second = int(parts[2]) if len(parts) > 2 else 0
            return time(hour, minute, second)
        raise TypeError(f"Cannot normalize time from {value!r}")

    @staticmethod
    def _time_to_dt(t: time, reference: datetime) -> datetime:
        """Convert a time-of-day into a datetime on the reference date."""
        return datetime.combine(reference.date(), t).replace(tzinfo=reference.tzinfo)
