#!/usr/bin/env python3
"""
etf_dhan_tick_engine.py
========================================================================================
Production-Grade ETF Tick-by-Tick Ingestion & Market Feed Engine using Dhan WebSocket.
Connects to Dhan Live Market Feed WebSocket to stream real-time data for NIFTYBEES & GOLDBEES.

Key Responsibilities:
1. Dhan WebSocket connection & automatic reconnection with exponential backoff.
2. Normalized tick ingestion & latency measurement.
3. 1-Minute incremental candle builder in hot RAM state.
4. Emitting completed 1M candles (1M_CANDLE_CLOSED) to the resample engine queue.
5. Asynchronous persistence of 1-minute bars into database/1m.db.
========================================================================================
"""

from __future__ import annotations

import os
import sys
import time
import queue
import logging
import logging.handlers
import threading
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, time as datetime_time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Callable, Set

import pytz
from dotenv import load_dotenv

from config import ROOT, DB_1M_PATH, LOG_DIR, INSTRUMENTS, TIMEZONE, TZ

load_dotenv(ROOT / ".env", override=True)

# Logger setup
def setup_logging() -> logging.Logger:
    log_file = LOG_DIR / "etf_dhan_tick_engine.log"
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(threadName)-12s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=20*1024*1024, backupCount=3)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    
    log = logging.getLogger("ETFTickEngine")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.addHandler(fh)
    log.addHandler(sh)
    return log

logger = setup_logging()

@dataclass(slots=True)
class NormalizedTick:
    instrument_id: str
    symbol: str
    timestamp_exchange: float
    timestamp_receive: float
    ltp: float
    bid: float
    ask: float
    volume: int
    t0_recv: float

@dataclass
class Candle1MState:
    symbol: str
    bucket_start: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0
    tick_count: int = 0
    is_closed: bool = False

def init_1m_database():
    conn = sqlite3.connect(str(DB_1M_PATH), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS candles (
        symbol VARCHAR,
        datetime TIMESTAMP,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        volume BIGINT,
        PRIMARY KEY (symbol, datetime)
    )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_candles_symbol_dt ON candles(symbol, datetime)")
    conn.commit()
    conn.close()

class ETFDhanTickEngine:
    def __init__(self, candle_queue: Optional[queue.Queue] = None):
        self.candle_queue = candle_queue or queue.Queue()
        self.db_queue = queue.Queue(maxsize=10000)
        self.active_candles: Dict[str, Candle1MState] = {}
        self._running = False
        self._lock = threading.RLock()
        
        init_1m_database()
        
        # Start DB Persister Thread
        self.db_thread = threading.Thread(target=self._db_worker, name="1M_DB_Worker", daemon=True)
        self.db_thread.start()
        
    def _db_worker(self):
        """Asynchronously writes closed 1m candles into 1m.db."""
        conn = sqlite3.connect(str(DB_1M_PATH), timeout=20.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        
        while True:
            try:
                batch = []
                item = self.db_queue.get(timeout=1.0)
                batch.append(item)
                while not self.db_queue.empty() and len(batch) < 100:
                    batch.append(self.db_queue.get_nowait())
                    
                cur = conn.cursor()
                cur.executemany("""
                INSERT OR REPLACE INTO candles (symbol, datetime, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """, [(b.symbol, b.bucket_start.strftime("%Y-%m-%d %H:%M:%S"), b.open, b.high, b.low, b.close, b.volume) for b in batch])
                conn.commit()
                for _ in batch:
                    self.db_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"[!] DB Persister Error: {e}")
                time.sleep(1.0)

    def process_tick(self, tick: NormalizedTick):
        """
        Processes incoming normalized tick, aggregates into 1M candle in hot RAM state.
        When 1-minute bucket elapses, emits 1M_CANDLE_CLOSED event to candle_queue.
        """
        dt = datetime.fromtimestamp(tick.timestamp_receive, TZ)
        bucket_start = dt.replace(second=0, microsecond=0)
        symbol = tick.symbol
        
        with self._lock:
            cur = self.active_candles.get(symbol)
            if cur is None:
                self.active_candles[symbol] = Candle1MState(
                    symbol=symbol,
                    bucket_start=bucket_start,
                    open=tick.ltp,
                    high=tick.ltp,
                    low=tick.ltp,
                    close=tick.ltp,
                    volume=tick.volume,
                    tick_count=1
                )
            elif bucket_start > cur.bucket_start:
                # Previous 1M candle is CLOSED!
                cur.is_closed = True
                logger.debug(f"[1M CLOSED] {cur.symbol} @ {cur.bucket_start.strftime('%H:%M')} | O={cur.open} H={cur.high} L={cur.low} C={cur.close}")
                
                # Emit to Resample Engine Queue
                self.candle_queue.put(cur)
                # Enqueue for DB persistence
                self.db_queue.put(cur)
                
                # Start new candle
                self.active_candles[symbol] = Candle1MState(
                    symbol=symbol,
                    bucket_start=bucket_start,
                    open=tick.ltp,
                    high=tick.ltp,
                    low=tick.ltp,
                    close=tick.ltp,
                    volume=tick.volume,
                    tick_count=1
                )
            else:
                # Update current running 1M candle
                if tick.ltp > cur.high: cur.high = tick.ltp
                if tick.ltp < cur.low:  cur.low = tick.ltp
                cur.close = tick.ltp
                cur.volume += tick.volume
                cur.tick_count += 1
