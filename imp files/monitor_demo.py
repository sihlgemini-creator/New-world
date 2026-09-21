"""Demo script for the Trade Lifecycle Monitoring Engine.

Simulates:
1. A trade entry being confirmed by the broker.
2. Live ticks arriving.
3. TP/SL detection.
4. Broker exit fill.
5. DuckDB update.
6. Rolling Position Sizing Engine reading the completed trade.

Run with:
    python monitor_demo.py
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
from datetime import datetime, time, timezone
from pathlib import Path

import duckdb
import pandas as pd

from mock_broker_adapter import MockBrokerAdapter
from rolling_position_sizing_engine import get_position_size
from trade_lifecycle_monitoring_engine import TradeLifecycleMonitor

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("MonitorDemo")


async def main() -> None:
    # Use a temporary DuckDB so the demo is self-contained and repeatable.
    db_path = Path(tempfile.gettempdir()) / "monitor_demo.duckdb"
    if db_path.exists():
        db_path.unlink()
    log.info("Using temporary DuckDB: %s", db_path)

    broker = MockBrokerAdapter(fill_delay=0.5, slippage=0.05)
    monitor = TradeLifecycleMonitor(
        broker_adapter=broker,
        db_path=db_path,
        exit_time_check_interval=1.0,
    )

    await monitor.start()

    # Simulate an entry fill from the broker.
    entry_time = datetime.now(timezone.utc)
    trade_info = {
        "trade_id": "T10054",
        "broker_order_id": "BO-10054",
        "symbol": "NIFTY",
        "side": "BUY",
        "entry_price": 251.45,
        "entry_time": entry_time,
        "sl": 248.80,
        "tp": 258.30,
        "quantity": 565,
        "passive_qty": 325,
        "bullbear_qty": 240,
        "trade_category": "PASSIVE_BULLBEAR",
        "strategy": "TestStrategy",
        "exit_time": time(15, 15),  # strategy time exit
    }

    await monitor.on_entry_filled(trade_info)
    log.info("Trade entry recorded; feeding ticks...")

    # Simulate ticks moving up toward TP.
    prices = [252.0, 253.5, 255.0, 256.0, 257.5, 258.35, 259.0]
    for price in prices:
        await monitor.on_tick("NIFTY", price)
        await asyncio.sleep(0.2)

    # Give the mock broker time to report the fill.
    await asyncio.sleep(1.0)

    # Inspect the DuckDB state.
    with duckdb.connect(str(db_path)) as conn:
        df = conn.execute("SELECT * FROM trade_history").fetchdf()
        print("\n--- DuckDB trade_history ---")
        print(df.to_string(index=False))

    # Demonstrate that the Rolling Position Sizing Engine can now read this trade.
    # Temporarily point the rolling engine's DB path at the same temp DB used by
    # the monitor so the completed trade is visible.
    log.info("\nRolling Position Sizing Engine reads the completed trade...")
    import rolling_position_sizing_engine as rps
    original_rps_db_path = rps.DUCKDB_PATH
    rps.DUCKDB_PATH = db_path
    try:
        qty = get_position_size()
        log.info("Next position size: %s", qty)
    finally:
        rps.DUCKDB_PATH = original_rps_db_path

    await monitor.stop()
    log.info("Demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
