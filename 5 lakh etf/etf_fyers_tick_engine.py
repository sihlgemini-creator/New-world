"""
etf_fyers_tick_engine.py
========================================================================================
Production-Grade ETF Tick-by-Tick Ingestion & Market Feed Engine using Fyers WebSocket.
Streams real-time market data for NSE:NIFTYBEES-EQ and NSE:GOLDBEES-EQ.

Key Responsibilities:
1. Fyers WebSocket v3 connection & automatic reconnection.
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
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any

import pytz
from dotenv import load_dotenv

from config import ROOT, DB_1M_PATH, LOG_DIR, FYERS_INSTRUMENTS, TZ

load_dotenv(ROOT / ".env", override=True)

FYERS_APP_ID = os.getenv("FYERS_APP_ID", "").strip()
FYERS_ACCESS_TOKEN = os.getenv("FYERS_ACCESS_TOKEN", "").strip()

def setup_logging() -> logging.Logger:
    log_file = LOG_DIR / "etf_fyers_tick_engine.log"
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(threadName)-12s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=20*1024*1024, backupCount=3)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    
    log = logging.getLogger("ETFFyersTickEngine")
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
    volume: int
    bid: float = 0.0
    ask: float = 0.0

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

class ETFFyersTickEngine:
    def __init__(self, candle_queue: Optional[queue.Queue] = None):
        self.candle_queue = candle_queue or queue.Queue()
        self.db_queue = queue.Queue(maxsize=10000)
        self.active_candles: Dict[str, Candle1MState] = {}
        self._running = False
        self._lock = threading.RLock()
        self.ws = None
        
        # Symbol map: e.g. "NSE:NIFTYBEES-EQ" -> "NIFTYBEES"
        self.symbol_map = {
            v["symbol"]: k for k, v in FYERS_INSTRUMENTS.items()
        }
        
        init_1m_database()
        
        # Start DB Persister Thread
        self.db_thread = threading.Thread(target=self._db_worker, name="1M_Fyers_DB_Worker", daemon=True)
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
                # Previous 1M candle is CLOSED
                cur.is_closed = True
                logger.info(f"[1M CLOSED] {cur.symbol} @ {cur.bucket_start.strftime('%H:%M')} | O={cur.open} H={cur.high} L={cur.low} C={cur.close} V={cur.volume}")
                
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

    def on_message(self, message: Any):
        """Callback for Fyers WebSocket tick messages."""
        try:
            # Fyers data socket can deliver a dict or list of dicts
            ticks = message if isinstance(message, list) else [message]
            t_recv = time.time()
            
            for t in ticks:
                if not isinstance(t, dict):
                    continue
                fyers_sym = t.get("symbol")
                ltp = t.get("ltp")
                if not fyers_sym or ltp is None:
                    continue
                
                canonical_sym = self.symbol_map.get(fyers_sym, fyers_sym)
                vol = t.get("vol_traded_today", 0) or t.get("volume", 0)
                
                tick = NormalizedTick(
                    instrument_id=fyers_sym,
                    symbol=canonical_sym,
                    timestamp_exchange=t.get("exch_feed_time", t_recv),
                    timestamp_receive=t_recv,
                    ltp=float(ltp),
                    volume=int(vol),
                    bid=float(t.get("bid", 0.0) or 0.0),
                    ask=float(t.get("ask", 0.0) or 0.0)
                )
                self.process_tick(tick)
        except Exception as e:
            logger.error(f"[!] Error parsing Fyers WebSocket tick: {e}", exc_info=True)

    def on_error(self, message: Any):
        logger.error(f"[!] Fyers WebSocket Error: {message}")

    def on_close(self, message: Any):
        logger.warning(f"[!] Fyers WebSocket Connection Closed: {message}")

    def on_open(self):
        logger.info("[+] Fyers WebSocket Connected. Subscribing to symbols...")
        symbols = [v["symbol"] for v in FYERS_INSTRUMENTS.values()]
        if self.ws:
            self.ws.subscribe(symbols=symbols, data_type="SymbolUpdate")
            logger.info(f"[+] Subscribed to Fyers symbols: {symbols}")


    def start(self):
        """Starts Fyers WebSocket client."""
        self._running = True
        app_id = os.getenv("FYERS_APP_ID", "").strip()
        token = os.getenv("FYERS_ACCESS_TOKEN", "").strip()
        
        if not (app_id and token):
            logger.warning("[!] FYERS_APP_ID or FYERS_ACCESS_TOKEN not found in .env. Fyers Tick Engine initialized in passive/standby mode.")
            return

        try:
            from fyers_apiv3.FyersWebsocket import data_ws
            auth_token = f"{app_id}:{token}" if ":" not in token else token
            
            self.ws = data_ws.FyersDataSocket(
                access_token=auth_token,
                log_path=str(LOG_DIR),
                litemode=False,
                write_to_file=False,
                reconnect=True,
                on_connect=self.on_open,
                on_close=self.on_close,
                on_error=self.on_error,
                on_message=self.on_message
            )
            
            t = threading.Thread(target=self.ws.connect, name="Fyers_WS_Thread", daemon=True)
            t.start()
            logger.info("[+] Fyers Data Socket connection thread launched.")
        except Exception as e:
            logger.error(f"[!] Failed to initialize Fyers WebSocket: {e}", exc_info=True)

    def stop(self):
        self._running = False
        if self.ws:
            try:
                self.ws.close_connection()
            except Exception:
                pass
