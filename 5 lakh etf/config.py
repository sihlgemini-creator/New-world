#!/usr/bin/env python3
"""
config.py
========================================================================================
Institutional-Grade Configuration for 5 Lakh ETF Live Automation System.
Replicating the exact production architecture of Bull Bear Automation.
========================================================================================
"""

from pathlib import Path
from dataclasses import dataclass
import pytz

ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT / "database"
LOG_DIR = ROOT / "logs"

DB_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Timezone
TIMEZONE = "Asia/Kolkata"
TZ = pytz.timezone(TIMEZONE)

# ---------------------------------------------------------------------------
# DATABASE PATHS (DATABASE-FIRST ARCHITECTURE)
# ---------------------------------------------------------------------------
DB_1M_PATH = DB_DIR / "1m.db"
DB_4H_PATH = DB_DIR / "4h.db"
DB_2H_PATH = DB_DIR / "2h.db"
DB_STATE_PATH = DB_DIR / "etf_live_state.json"
NOTIFICATION_DB_PATH = DB_DIR / "candle_notifications.db"

# Signal Logger Outputs
EXCEL_SIGNAL_LOG = ROOT / "ETF_Live_Signals_Master.xlsx"
CSV_TICK_LOG = ROOT / "ETF_Live_Ticks.csv"

# ---------------------------------------------------------------------------
# CAPITAL & ALLOCATION (2 LAKH PORTFOLIO)
# ---------------------------------------------------------------------------
INITIAL_CAPITAL = 200000.0  # ₹2,00,000
MAX_ALLOCATION_PCT = 1.0    # 100% allocation to winning ETF (Priority 1: NIFTY, Priority 2: GOLD, 0: CASH)
SLIPPAGE_TOLERANCE = 0.0010  # 0.10% friction per trade


# ---------------------------------------------------------------------------
# DHAN INSTRUMENT IDENTIFIERS (NSE EQUITY ETFS)
# ---------------------------------------------------------------------------
DHAN_NIFTYBEES_SEC_ID = "10599"  # NIFTYBEES-EQ
DHAN_GOLDBEES_SEC_ID  = "14428"  # GOLDBEES-EQ
EXCHANGE_SEGMENT = "NSE_EQ"

INSTRUMENTS = {
    "NIFTYBEES": {
        "security_id": DHAN_NIFTYBEES_SEC_ID,
        "exchange_segment": EXCHANGE_SEGMENT,
        "symbol": "NIFTYBEES"
    },
    "GOLDBEES": {
        "security_id": DHAN_GOLDBEES_SEC_ID,
        "exchange_segment": EXCHANGE_SEGMENT,
        "symbol": "GOLDBEES"
    }
}

# ---------------------------------------------------------------------------
# FYERS INSTRUMENT IDENTIFIERS (NSE EQUITY ETFS)
# ---------------------------------------------------------------------------
FYERS_NIFTYBEES_SYMBOL = "NSE:NIFTYBEES-EQ"
FYERS_GOLDBEES_SYMBOL  = "NSE:GOLDBEES-EQ"

FYERS_INSTRUMENTS = {
    "NIFTYBEES": {
        "symbol": FYERS_NIFTYBEES_SYMBOL,
        "name": "NIFTYBEES"
    },
    "GOLDBEES": {
        "symbol": FYERS_GOLDBEES_SYMBOL,
        "name": "GOLDBEES"
    }
}


# ---------------------------------------------------------------------------
# STRATEGY PARAMETERS (EXACT RANK 37615 4-HOUR PRODUCTION LOGIC)
# ---------------------------------------------------------------------------
TIMEFRAME_MINUTES = 240  # 4-Hour (240-Min)
NIFTY_ST_LENGTH = 12
NIFTY_ST_MULTIPLIER = 2.2

GOLD_ST_LENGTH = 40
GOLD_ST_MULTIPLIER = 2.0

NIFTY_TAKE_PROFIT = 0.08  # 8.0%
GOLD_TAKE_PROFIT  = 0.12  # 12.0%

INITIAL_STOP_LOSS = None  # None (Pure Trend & TSL base)
TSL_ACTIVATION    = 0.08  # 8.0% Run-up from entry
TSL_TRAIL_DROP    = 0.04  # 4.0% Drop from highest peak

# Session Boundaries
MARKET_OPEN_TIME = (9, 15)
MARKET_CLOSE_TIME = (15, 30)
