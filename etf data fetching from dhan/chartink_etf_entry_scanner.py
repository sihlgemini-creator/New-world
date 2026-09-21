#!/usr/bin/env python3
"""
===============================================================================
CHARTINK SUPERTREND GREEN + SMA ETF ENTRY SCANNER & EXECUTION ENGINE
===============================================================================
Updated Chartink Scanner (3 Conditions — Supertrend Already Green):

Chartink Conditions (Evaluated on Latest Completed Daily Candle - Day N):
-------------------------------------------------------------------------
Condition 1 : Daily Close > Daily Supertrend(10,3)           [Supertrend Already Green]
Condition 2 : Daily Close > Daily SMA(50) on Daily Close      [Price > SMA50]
Condition 3 : Daily Volume > Daily SMA(8) on Daily Volume     [Volume > Volume SMA8]

Signal Formula (Day N):
-----------------------
signal = Condition 1 AND Condition 2 AND Condition 3

Completed Daily Candle Handling (Asia/Kolkata IST):
----------------------------------------------------
- Regular NSE Market Session: 09:15 IST to 15:30 IST.
- If current IST time < 15:30 IST on today's date, today's candle is INCOMPLETE.
  The scanner dynamically excludes it from signal evaluation.
- After 15:30 IST or on past trading dates / weekends, candles are COMPLETED.

Trade Execution Logic (Day N+1):
-------------------------------
- Signal Candle (Day N) Close is ONLY used for signal generation.
- Trade Entry occurs at the OPEN price of the NEXT Daily candle (Day N+1 Open):
    entry_date  = df["Date"].iloc[i + 1]
    entry_price = df["Open"].iloc[i + 1]   <-- NOT Signal Candle Close!

Target ETF Universe:
- NIFTYBEES, GOLDBEES, SILVERBEES, INFRABEES, PHARMABEES, BANKBEES, MODEFENCE, MID150BEES, SMALLCAP
===============================================================================
"""

import os
import sys
import json
import logging
from datetime import datetime, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import numpy as np

# Standard Python 3.9+ timezone handling
try:
    from zoneinfo import ZoneInfo
    INDIA_TZ = ZoneInfo("Asia/Kolkata")
except ImportError:
    import pytz
    INDIA_TZ = pytz.timezone("Asia/Kolkata")

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")


# =============================================================================
# SYMBOL ALIAS MAPPING & SECTORAL ETF UNIVERSE
# =============================================================================
SYMBOL_MAP = {
    # Sectoral ETFs
    "AUTOBEES": "AUTOBEES",          # Auto Sector
    "CONSUMBEES": "CONSUMBEES",      # Consumer Sector
    "ITBEES": "ITBEES",              # IT / Tech Sector
    "PHARMABEES": "PHARMABEES",      # Pharma / Healthcare Sector
    "BANKBEES": "BANKNIFTY1",        # Bank BeES stored as BANKNIFTY1 in Dhan dataset
    "BANKNIFTY1": "BANKNIFTY1",
    "PSUBNKBEES": "PSUBNKBEES",      # PSU Bank Sector
    "DEFENCEBEES": "MODEFENCE",      # Defence Sector
    "MODEFENCE": "MODEFENCE",
    "GROWWDEFNC": "GROWWDEFNC",
    "INFRABEES": "INFRABEES",        # Infrastructure Sector
    "GROWWMETAL": "GROWWMETAL",      # Metal Sector
    "METAL": "GROWWMETAL",
    "MOREALTY": "MOREALTY",          # Realty Sector
    # Broad Market & Commodity ETFs
    "NIFTYBEES": "NIFTYBEES",        # Nifty 50
    "JUNIORBEES": "JUNIORBEES",      # Nifty Next 50
    "MID150BEES": "MID150BEES",      # Midcap 150
    "SMALLCAPBEES": "SMALLCAP",      # Smallcap 250
    "SMALLCAP": "SMALLCAP",
    "MOSMALL250": "MOSMALL250",
    "GOLDBEES": "GOLDBEES",          # Gold
    "SILVERBEES": "SILVERBEES",      # Silver
}

DEFAULT_TARGET_UNIVERSE = [
    # Sectoral ETFs
    "AUTOBEES",
    "CONSUMBEES",
    "ITBEES",
    "PHARMABEES",
    "BANKBEES",
    "PSUBNKBEES",
    "MODEFENCE",
    "INFRABEES",
    "GROWWMETAL",
    "MOREALTY",
    # Broad Market & Commodities
    "NIFTYBEES",
    "JUNIORBEES",
    "MID150BEES",
    "SMALLCAP",
    "GOLDBEES",
    "SILVERBEES",
]

STATE_FILE = Path("./dhan_etf_daily_data/scanner_signal_state.json")


# =============================================================================
# STEP 1: DATA LOADING & COMPLETED CANDLE FILTERING
# =============================================================================

def get_daily_data(symbol: str, data_dir: str = "./dhan_etf_daily_data") -> pd.DataFrame:
    """
    Fetch Daily OHLCV data for a symbol from Parquet or CSV.
    Validates required columns, converts datatypes, and sorts chronologically.
    """
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    parquet_path = os.path.join(data_dir, f"{actual_symbol}_daily.parquet")
    csv_path = os.path.join(data_dir, f"{actual_symbol}_daily.csv")

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"Data file not found for symbol '{symbol}' (mapped to '{actual_symbol}') in '{data_dir}'"
        )

    # Standardize column headers to Title case
    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Data for '{symbol}' missing required column '{col}'")

    # Format Date & Sort chronologically ascending
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # Numeric conversion
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Clean missing values
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)
    return df


def remove_incomplete_daily_candle(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Dynamically inspects the dataset against the current Indian Market Session (Asia/Kolkata).
    Excludes the latest row ONLY if it represents today's currently-forming candle during 09:15 - 15:30 IST.
    """
    if df.empty:
        return df, {"valid": False, "reason": "DataFrame is empty"}

    df_clean = df.copy()
    now_ist = datetime.now(INDIA_TZ)
    current_ist_date = now_ist.date()
    current_ist_time = now_ist.time()
    market_close_time = time(15, 30)

    latest_row = df_clean.iloc[-1]
    latest_candle_date = latest_row["Date"].date()

    is_today = (latest_candle_date == current_ist_date)
    is_during_market = is_today and (current_ist_time < market_close_time)

    session_info = {
        "current_ist_time": now_ist.strftime("%Y-%m-%d %H:%M:%S %z"),
        "latest_raw_candle_date": str(latest_candle_date),
        "is_today_candle": is_today,
        "is_during_market_hours": is_during_market,
        "latest_candle_completed": not is_during_market,
        "candle_action": "REMOVED (Incomplete forming candle)" if is_during_market else "KEPT (Completed candle)"
    }

    if is_during_market:
        df_clean = df_clean.iloc[:-1].reset_index(drop=True)

    if len(df_clean) >= 2:
        session_info["latest_completed_candle_date"] = str(df_clean.iloc[-1]["Date"].strftime("%Y-%m-%d"))
        session_info["previous_completed_candle_date"] = str(df_clean.iloc[-2]["Date"].strftime("%Y-%m-%d"))
    else:
        session_info["latest_completed_candle_date"] = None
        session_info["previous_completed_candle_date"] = None

    return df_clean, session_info


# =============================================================================
# STEP 2: TECHNICAL INDICATOR COMPUTATION
# =============================================================================

def calculate_supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """
    Calculate exact Supertrend(10,3) using standard Wilder's ATR.
    """
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    if n < period:
        df["Supertrend"] = np.nan
        df["Supertrend_Direction"] = np.nan
        return df

    # 1. True Range
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # 2. ATR(10) Wilder's Smoothing
    atr = np.zeros(n)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    # 3. Basic Bands
    hl2 = (high + low) / 2.0
    basic_ub = hl2 + (multiplier * atr)
    basic_lb = hl2 - (multiplier * atr)

    # 4 & 5. Final Bands & Supertrend Iteration
    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.zeros(n)  # +1 = Bullish, -1 = Bearish

    for i in range(n):
        if i < period - 1:
            final_ub[i] = np.nan
            final_lb[i] = np.nan
            supertrend[i] = np.nan
            direction[i] = np.nan
            continue

        if i == period - 1:
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            if close[i] > final_ub[i]:
                direction[i] = 1
                supertrend[i] = final_lb[i]
            else:
                direction[i] = -1
                supertrend[i] = final_ub[i]
            continue

        # Final Upper Band Propagation
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        # Final Lower Band Propagation
        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        # Trend & Supertrend Assignment
        if direction[i - 1] == 1:
            if close[i] < final_lb[i]:
                direction[i] = -1
                supertrend[i] = final_ub[i]
            else:
                direction[i] = 1
                supertrend[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                direction[i] = 1
                supertrend[i] = final_lb[i]
            else:
                direction[i] = -1
                supertrend[i] = final_ub[i]

    df["Supertrend"] = supertrend
    df["Supertrend_Direction"] = direction
    return df


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all required indicators on Daily OHLCV DataFrame:
    - Supertrend(10, 3)
    - 50-period SMA of Daily Close
    - 16-period SMA of Daily Volume
    """
    df = df.copy()
    df = calculate_supertrend(df, period=10, multiplier=3.0)
    df["Close_SMA50"] = df["Close"].rolling(window=50).mean()
    df["Volume_SMA16"] = df["Volume"].rolling(window=16).mean()
    return df


# =============================================================================
# STEP 3: CONDITION EVALUATION LOGIC (3 CONDITIONS — SUPERTREND ALREADY GREEN)
# =============================================================================

def check_conditions(df_completed: pd.DataFrame) -> Dict[str, Any]:
    """
    Evaluates the 3 Chartink conditions on the latest COMPLETED daily candle (Day N):
    1. Daily Close > Daily Supertrend(10,3) (Supertrend Already Green)
    2. Daily Close > Daily SMA(50)
    3. Daily Volume > Daily SMA(16)
    """
    if len(df_completed) < 50:
        return {
            "valid": False,
            "error": "Insufficient completed historical candles (< 50 bars)",
            "final_signal": False,
        }

    curr_row = df_completed.iloc[-1]

    signal_date = curr_row["Date"].strftime("%Y-%m-%d")
    curr_close = float(curr_row["Close"])
    curr_supertrend = float(curr_row["Supertrend"])

    curr_sma50 = float(curr_row["Close_SMA50"])
    curr_volume = float(curr_row["Volume"])
    curr_volume_sma16 = float(curr_row["Volume_SMA16"])

    if any(np.isnan([curr_close, curr_supertrend, curr_sma50, curr_volume, curr_volume_sma16])):
        return {
            "valid": False,
            "error": "NaN values present in indicator output",
            "final_signal": False,
        }

    # Condition 1: Daily Close > Daily Supertrend(10,3) [Supertrend Already Green]
    cond1 = bool(curr_close > curr_supertrend)

    # Condition 2: Daily Close > Daily SMA(50)
    cond2 = bool(curr_close > curr_sma50)

    # Condition 3: Daily Volume > Daily SMA(16)
    cond3 = bool(curr_volume > curr_volume_sma16)

    # Final Signal: ALL THREE MUST BE TRUE
    final_signal = cond1 and cond2 and cond3

    execution_info = {
        "signal_date": signal_date,
        "signal_close": curr_close,
        "entry_status": "NO SIGNAL",
        "entry_date": None,
        "entry_price_type": "Day N+1 OPEN",
        "entry_price": None,
        "actionable_instruction": "N/A"
    }

    if final_signal:
        execution_info["entry_status"] = "ACTIONABLE — ENTRY AT NEXT SESSION OPEN"
        execution_info["actionable_instruction"] = (
            f"BUY at Market OPEN on the next trading session following completed signal candle {signal_date}."
        )

    return {
        "valid": True,
        "date": signal_date,
        "curr_close": curr_close,
        "curr_supertrend": curr_supertrend,
        "curr_sma50": curr_sma50,
        "curr_volume": curr_volume,
        "curr_volume_sma16": curr_volume_sma16,
        "cond1": cond1,
        "cond2": cond2,
        "cond3": cond3,
        "final_signal": final_signal,
        "execution": execution_info
    }


# =============================================================================
# STEP 4: STATE MANAGEMENT & DEDUPLICATION
# =============================================================================

def load_signal_state() -> Dict[str, str]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_signal_state(state: Dict[str, str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


# =============================================================================
# STEP 5: SCANNER ENGINE FOR SINGLE SYMBOL & UNIVERSE
# =============================================================================

def scan_stock(
    symbol: str, data_dir: str = "./dhan_etf_daily_data", debug: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Scans a single ETF symbol against the 3 Chartink criteria.
    """
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    try:
        raw_df = get_daily_data(symbol, data_dir=data_dir)
        completed_df, session_info = remove_incomplete_daily_candle(raw_df)
        completed_df = calculate_indicators(completed_df)
        
        res = check_conditions(completed_df)
        res["symbol"] = symbol
        res["actual_symbol"] = actual_symbol
        res["session_info"] = session_info

        state = load_signal_state()
        last_sig_date = state.get(symbol.upper())
        res["is_duplicate"] = (last_sig_date == res.get("date")) if res.get("final_signal") else False

        if debug:
            print("\n" + "=" * 70)
            print(f"DEBUG LIVE SCAN REPORT: {symbol} (Mapped File: {actual_symbol}_daily)")
            print("=" * 70)
            print(f"Current IST Time            : {session_info['current_ist_time']}")
            print(f"Latest Raw Candle Date      : {session_info['latest_raw_candle_date']}")
            print(f"Latest Candle Completed?    : {session_info['latest_candle_completed']} ({session_info['candle_action']})")
            print(f"Latest Completed Candle Date: {session_info.get('latest_completed_candle_date')}")
            print(f"Previous Completed Candle   : {session_info.get('previous_completed_candle_date')}")
            print("-" * 70)

            if not res.get("valid", False):
                print(f"Status                      : INVALID ({res.get('error')})")
            else:
                print(f"Signal Evaluated On Date    : {res['date']}")
                print(f"Signal Candle Close (Day N) : INR {res['curr_close']:.2f}")
                print(f"Signal Supertrend (Day N)   : INR {res['curr_supertrend']:.2f}")
                print(f"SMA50 (Close)               : INR {res['curr_sma50']:.2f}")
                print(f"Current Volume              : {res['curr_volume']:,.0f}")
                print(f"Volume SMA16                : {res['curr_volume_sma16']:,.0f}")
                print("-" * 70)
                print(f"Condition 1 (Close > Supertrend)             : {res['cond1']}")
                print(f"Condition 2 (Close > Close SMA50)            : {res['cond2']}")
                print(f"Condition 3 (Current Volume > Volume SMA16)  : {res['cond3']}")
                print("-" * 70)
                print(f"FINAL SIGNAL (Completed Candle)             : {'TRUE *** SIGNAL GENERATED ***' if res['final_signal'] else 'FALSE'}")
                if res['final_signal']:
                    print(f"DUPLICATE CHECK                             : {'ALREADY ALERTED (Skipped)' if res['is_duplicate'] else 'NEW SIGNAL (Recorded)'}")
                print("-" * 70)
                print(f"TRADE EXECUTION LOGIC (Day N+1 Open):")
                print(f"Status                      : {res['execution']['entry_status']}")
                print(f"Instruction                 : {res['execution']['actionable_instruction']}")
            print("=" * 70)

        return res

    except Exception as e:
        if debug:
            print(f"Error scanning '{symbol}': {e}")
        return None


def scan_universe(
    symbols: List[str] = None,
    data_dir: str = "./dhan_etf_daily_data",
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    Executes Chartink entry scanner across the given ETF universe for LIVE Signals.
    """
    if symbols is None:
        symbols = DEFAULT_TARGET_UNIVERSE

    passed_stocks = []
    state = load_signal_state()

    print("\n" + "#" * 70)
    print(f"STARTING CHARTINK ETF LIVE ENTRY SCANNER (SUPERTREND ALREADY GREEN)")
    print(f"Target Universe ({len(symbols)} symbols): {', '.join(symbols)}")
    print(f"Data Directory  : '{data_dir}'")
    print("#" * 70)

    for sym in symbols:
        res = scan_stock(sym, data_dir=data_dir, debug=debug)
        if res and res.get("valid", False) and res["final_signal"]:
            passed_stocks.append(res)
            state[sym.upper()] = res["date"]

    save_signal_state(state)

    print("\n" + "=" * 70)
    print(f"LIVE SCAN SUMMARY — PASSED STOCKS WITH ACTIONABLE SIGNALS: {len(passed_stocks)} / {len(symbols)}")
    print("=" * 70)

    if not passed_stocks:
        print("No ETFs triggered a signal on the latest completed daily candle.")
    else:
        for p in passed_stocks:
            print(f"\n[+] SYMBOL PASSED SCANNER: {p['symbol']} ({p['actual_symbol']})")
            print(f"    Signal Candle Date   : {p['date']} (COMPLETED Daily Candle)")
            print(f"    Signal Candle Close  : INR {p['curr_close']:.2f}")
            print(f"    Signal Supertrend    : INR {p['curr_supertrend']:.2f}")
            print(f"    SMA50                : INR {p['curr_sma50']:.2f}")
            print(f"    Current Volume       : {p['curr_volume']:,.0f}")
            print(f"    Volume SMA16         : {p['curr_volume_sma16']:,.0f}")
            print(f"    Condition 1          : {p['cond1']} (Close > Supertrend Green)")
            print(f"    Condition 2          : {p['cond2']} (Close > SMA50)")
            print(f"    Condition 3          : {p['cond3']} (Volume > Volume SMA16)")
            print(f"    FINAL SIGNAL         : TRUE")
            print(f"    --> TRADE EXECUTION  : {p['execution']['actionable_instruction']}")
            print(f"    --> ENTRY PRICE TYPE : Day N+1 Market OPEN (DO NOT BUY AT SIGNAL CLOSE)")

    return passed_stocks


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import argparse
    from dhan_etf_trader import execute_scanner_signals

    parser = argparse.ArgumentParser(description="Chartink ETF Entry Scanner & Order Execution Engine")
    parser.add_argument("--debug", action="store_true", help="Display full debug breakdown for every ETF")
    parser.add_argument("--data-dir", type=str, default="./dhan_etf_daily_data", help="Path to daily data directory")
    parser.add_argument("--paper-trade", action="store_true", help="Simulate paper trading order placement for passed signals")
    parser.add_argument("--live-trade", action="store_true", help="Execute REAL LIVE BUY orders via Dhan V2 API for passed signals")
    parser.add_argument("--allocation", type=float, default=10000.0, help="Capital allocation per ETF order in INR (Default: 10000)")
    args = parser.parse_args()

    passed = scan_universe(symbols=DEFAULT_TARGET_UNIVERSE, data_dir=args.data_dir, debug=args.debug)

    if args.paper_trade or args.live_trade:
        execute_scanner_signals(
            passed_signals=passed,
            live_trade=args.live_trade,
            allocation_amount=args.allocation
        )

