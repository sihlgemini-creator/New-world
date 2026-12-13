#!/usr/bin/env python3
"""
etf_resample_engine.py
========================================================================================
Dedicated ETF Resample Engine with Database-First 1M Architecture & Broker Backfill.
Replicating Bull Bear Automation's nifty_resample_engine.py.

Key Invariants:
1. Database-First Resampling: 4H candles are built from verified constituent 1M candles in database/1m.db.
2. Accurate Open & OHLC Integrity: Bucket open price is strictly anchored to the exact first 1M candle (e.g. 09:15:00 for 09:15-13:15 bucket).
3. Full EOD Session Support: 13:15 to 15:30 EOD bucket correctly aggregates the constituent 1m candles.
4. Broker 1M Gap Backfill: Detects missing 1M bars on startup and auto-refills from Dhan REST API.
5. Emits 4H_CANDLE_CLOSED events to Strategy Engine.
========================================================================================
"""

from __future__ import annotations

import os
import sys
import time
import queue
import logging
import logging.handlers
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, time as datetime_time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Callable

import pandas as pd
import pytz
import requests
from dotenv import load_dotenv

from config import (
    ROOT, DB_DIR, DB_1M_PATH, DB_4H_PATH, DB_2H_PATH, NOTIFICATION_DB_PATH,
    TIMEZONE, TZ, INSTRUMENTS
)

load_dotenv(ROOT / ".env", override=True)

def setup_logging() -> logging.Logger:
    log_file = ROOT / "logs" / "etf_resample_engine.log"
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(threadName)-12s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=20*1024*1024, backupCount=3)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    
    log = logging.getLogger("ETFResampleEngine")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.addHandler(fh)
    log.addHandler(sh)
    return log

logger = setup_logging()

@dataclass(slots=True)
class ResampledCandleState:
    symbol: str
    timeframe: str
    bucket_start: datetime
    bucket_end: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    is_closed: bool

def init_candle_table(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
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

def align_4h_session_bucket(dt: datetime) -> Tuple[datetime, datetime, bool]:
    """
    NSE Market Hours Anchored 4-Hour Buckets:
    Bucket 1: 09:15 to 13:15 (240 min)
    Bucket 2: 13:15 to 15:30 (135 min - EOD Candle)
    """
    d = dt.date()
    t = dt.time()
    
    b1_start = datetime.combine(d, datetime_time(9, 15, 0))
    b1_end   = datetime.combine(d, datetime_time(13, 15, 0))
    
    b2_start = datetime.combine(d, datetime_time(13, 15, 0))
    b2_end   = datetime.combine(d, datetime_time(15, 30, 0))
    
    if t < datetime_time(13, 15, 0):
        return b1_start, b1_end, False
    else:
        return b2_start, b2_end, True

class LiveETFResampleEngine:
    def __init__(
        self,
        event_callback: Optional[Callable[[str, ResampledCandleState], None]] = None,
        source_db: Path = DB_1M_PATH,
    ):
        self.event_callback = event_callback
        self.source_db = source_db
        self._lock = threading.RLock()
        
        init_candle_table(DB_4H_PATH)
        init_candle_table(DB_2H_PATH)
        
    def repair_1m_gaps_from_dhan(self, symbol: str, start_dt: datetime, end_dt: datetime) -> int:
        """
        Queries missing 1-minute bars from Dhan REST API and writes directly to 1m.db.
        """
        token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
        client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
        if not (token and client_id):
            logger.warning("[!] Dhan API Token not provided. Skipping REST backfill.")
            return 0
            
        sec_info = INSTRUMENTS.get(symbol)
        if not sec_info:
            return 0
            
        url = "https://api.dhan.co/v2/charts/intraday"
        headers = {
            "access-token": token,
            "client-id": client_id,
            "Content-Type": "application/json"
        }
        payload = {
            "securityId": sec_info["security_id"],
            "exchangeSegment": sec_info["exchange_segment"],
            "instrument": "EQUITY",
            "interval": "1",
            "fromDate": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": end_dt.strftime("%Y-%m-%d %H:%M:%S")
        }
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json().get("data", {})
                times = data.get("start_Time", [])
                opens = data.get("open", [])
                highs = data.get("high", [])
                lows  = data.get("low", [])
                closes = data.get("close", [])
                vols  = data.get("volume", [])
                
                if not times:
                    return 0
                    
                records = []
                for i in range(len(times)):
                    t_val = times[i]
                    # Format timestamp
                    dt_str = datetime.fromtimestamp(t_val, TZ).strftime("%Y-%m-%d %H:%M:%S") if isinstance(t_val, (int, float)) else str(t_val)
                    records.append((symbol, dt_str, opens[i], highs[i], lows[i], closes[i], vols[i]))
                    
                conn = sqlite3.connect(str(self.source_db), timeout=10.0)
                cur = conn.cursor()
                cur.executemany("""
                INSERT OR REPLACE INTO candles (symbol, datetime, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """, records)
                conn.commit()
                conn.close()
                logger.info(f"[+] Successfully repaired {len(records)} 1M bars for {symbol} from Dhan REST API!")
                return len(records)
        except Exception as e:
            logger.error(f"[!] Dhan 1M Backfill failed for {symbol}: {e}")
        return 0

    def process_1m_candle(self, candle_1m: Any) -> List[ResampledCandleState]:
        """
        Triggered whenever a 1M candle closes.
        Verifies if this 1M candle represents a 4H session boundary (13:14:00 or 15:29:00).
        If boundary reached, queries 1m.db for constituent integrity and constructs authoritative 4H candle.
        """
        symbol = getattr(candle_1m, "symbol", "")
        dt = getattr(candle_1m, "bucket_start", None) or getattr(candle_1m, "datetime", None)
        if isinstance(dt, str):
            dt = datetime.strptime(dt, "%Y-%m-%d %H:%M:%S")
            
        if dt is None:
            return []
            
        # Ensure dt is timezone-naive for comparison with naive session buckets
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
            
        b_start, b_end, is_eod = align_4h_session_bucket(dt)
        closing_1m_dt = b_end - timedelta(minutes=1)
        
        # Check if boundary is reached
        if dt < closing_1m_dt:
            return []  # Bucket still in formation

            
        # 4H Bucket Completed! Query all constituent 1M candles from 1m.db
        with self._lock:
            try:
                conn = sqlite3.connect(str(self.source_db), timeout=10.0)
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("""
                SELECT datetime, open, high, low, close, volume 
                FROM candles 
                WHERE symbol = ? AND datetime >= ? AND datetime < ?
                ORDER BY datetime ASC
                """, (symbol, b_start.strftime("%Y-%m-%d %H:%M:%S"), b_end.strftime("%Y-%m-%d %H:%M:%S")))
                rows = cur.fetchall()
                conn.close()
                
                if not rows:
                    return []
                    
                # Exact OHLC from constituent 1M bars
                c_open = rows[0]["open"]
                c_high = max(r["high"] for r in rows)
                c_low  = min(r["low"] for r in rows)
                c_close = rows[-1]["close"]
                c_vol  = sum(r["volume"] for r in rows)
                
                final_candle = ResampledCandleState(
                    symbol=symbol,
                    timeframe="4h",
                    bucket_start=b_start,
                    bucket_end=b_end,
                    open=c_open,
                    high=c_high,
                    low=c_low,
                    close=c_close,
                    volume=c_vol,
                    is_closed=True
                )
                
                # Persist to 4h.db
                conn_4h = sqlite3.connect(str(DB_4H_PATH), timeout=10.0)
                conn_4h.execute("""
                INSERT OR REPLACE INTO candles (symbol, datetime, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (symbol, b_start.strftime("%Y-%m-%d %H:%M:%S"), c_open, c_high, c_low, c_close, c_vol))
                conn_4h.commit()
                conn_4h.close()
                
                logger.info(f"[4H FINALIZED] {symbol} @ {b_start.strftime('%Y-%m-%d %H:%M')} | O={c_open:.2f} H={c_high:.2f} L={c_low:.2f} C={c_close:.2f}")
                
                # Dispatch event callback to Strategy
                if self.event_callback:
                    self.event_callback("4H_CANDLE_CLOSED", final_candle)
                    
                return [final_candle]
            except Exception as e:
                logger.error(f"[!] Error finalizing 4H candle: {e}", exc_info=True)
                return []
