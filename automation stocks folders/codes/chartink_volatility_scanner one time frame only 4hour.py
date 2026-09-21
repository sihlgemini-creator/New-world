import os
import sys
import time
import logging
import warnings
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from tqdm import tqdm
from tabulate import tabulate
import duckdb

warnings.filterwarnings("ignore")

# Add parent directory to path to ensure importing from codes works
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codes import config
from codes.engine import load_symbols, load_stock_data

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ChartinkScanner")

# ─────────────────────────────────────────────────────────────────────────────
# 2. CONFIGURATION SECTION
# ─────────────────────────────────────────────────────────────────────────────
TIMEFRAME = "4H"
ENABLE_RANKING = os.getenv("ENABLE_RANKING", "False").lower() == "true"
PERSIST_NON_LIVE_RESULTS = os.getenv("PERSIST_NON_LIVE_RESULTS", "False").lower() == "true"

scan_date_env = os.getenv("SCAN_DATE", None)
if scan_date_env is not None:
    scan_date_env = scan_date_env.strip()
    if not scan_date_env:
        scan_date_env = None

CONFIG = {
    "OUTPUT_FILE": "scanner_results.xlsx",
    "MAX_WORKERS": 16,            # Number of threads for parallel processing
    "MIN_CANDLES_REQUIRED": 61,   # Minimum candles required for SMA60 + shift(1)
    "SCAN_HISTORICAL": os.getenv("SCAN_HISTORICAL", "True").lower() == "true",
    "START_DATE": "2021-01-01",    # Starting date for scan
    "SCAN_DATE": scan_date_env,
    "SCAN_DATE_RESOLVED": None,
    "TOP_N_RANK": 20,
    "LIVE_TARGET_TIMESTAMP": None  # Populated globally for live mode synchronization
}

MARKET_DB_PATH = config.SQL_DATABASE_PATH
SCANNER_DB_PATH = os.path.join(os.path.dirname(config.SQL_DATABASE_PATH), "live_scanner.duckdb")

# ─────────────────────────────────────────────────────────────────────────────
# 3. TECHNICAL INDICATORS & CONDITIONS (FULLY VECTORIZED)
# ─────────────────────────────────────────────────────────────────────────────
def calculate_indicators(df_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all technical indicators on a daily/4H OHLCV DataFrame in a fully vectorized manner.
    """
    df = df_daily.copy()
    
    # 1. Candle Range
    df['range'] = df['high'] - df['low']
    
    # 2. Volatility Expansion: max range of the previous 7 candles
    df['prev_7_ranges_max'] = df['range'].shift(1).rolling(7).max()
    df['cond_vol_exp'] = df['range'] > df['prev_7_ranges_max']
    
    # 3. Candle Strength: Close > Open AND Close > Previous Close
    df['cond_daily_strength'] = (df['close'] > df['open']) & (df['close'] > df['close'].shift(1))
    
    # 4. Volume Filter: Previous Candle Volume > 10,000
    df['cond_volume_filter'] = df['volume'].shift(1) > 10000
    
    # 5. Trend Filter: SMA20 > SMA40 AND SMA40 > SMA60
    df['sma20'] = df['close'].rolling(20).mean()
    df['sma40'] = df['close'].rolling(40).mean()
    df['sma60'] = df['close'].rolling(60).mean()
    df['cond_trend_filter'] = (df['sma20'] > df['sma40']) & (df['sma40'] > df['sma60'])
    
    # 6. Volume Expansion: Current Volume > Previous Volume * 1.25
    df['cond_volume_exp'] = df['volume'] > df['volume'].shift(1) * 1.25
    
    # Master Signal: True only when all 5 conditions are satisfied
    df['signal'] = (
        df['cond_vol_exp'] &
        df['cond_daily_strength'] &
        df['cond_volume_filter'] &
        df['cond_trend_filter'] &
        df['cond_volume_exp']
    )
    
    # 7. Ranking Indicators (dynamic percentile ranks across stocks)
    df['range_exp_ratio'] = df['range'] / df['prev_7_ranges_max'].replace(0, np.nan)
    df['range_exp_ratio'] = df['range_exp_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    df['vol_exp_ratio'] = df['volume'] / df['volume'].shift(1).replace(0, np.nan)
    df['vol_exp_ratio'] = df['vol_exp_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    df['mom_20_ratio'] = (df['close'] - df['close'].shift(20)) / df['close'].shift(20).replace(0, np.nan)
    df['mom_20_ratio'] = df['mom_20_ratio'].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    df['range_exp_pct'] = (df['range'] / df['range'].shift(1).replace(0, np.nan) - 1.0) * 100.0
    df['range_exp_pct'] = df['range_exp_pct'].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    df['vol_exp_pct'] = (df['vol_exp_ratio'] - 1.0) * 100.0
    
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 4. SINGLE SYMBOL SCANNER ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def scan_single_symbol(symbol: str) -> dict:
    """
    Reads 4H/1D candles for a single stock from the SQL database using load_stock_data(),
    validates data structure, calculates technical indicators, and returns candidate dictionary.
    """
    try:
        # Load from DuckDB SQL database.
        # Live mode reads a warm-up limit to avoid fetching/scanning the entire database history.
        limit_val = 80 if not CONFIG.get("SCAN_HISTORICAL", False) and not CONFIG.get("SCAN_DATE") else None
        df_daily = load_stock_data(symbol, TIMEFRAME.lower(), limit=limit_val)
        if df_daily.empty:
            return {"status": "MISSING_TARGET_CANDLE", "signals": [], "expected": CONFIG.get("LIVE_TARGET_TIMESTAMP"), "actual": None}
            
        # Standardize column headers to lowercase
        df_daily.columns = [c.lower() for c in df_daily.columns]
        
        # 1. Ensure index is DatetimeIndex
        if not isinstance(df_daily.index, pd.DatetimeIndex):
            df_daily.index = pd.to_datetime(df_daily.index, errors='coerce')
            
        # Remove invalid timestamps (NaT)
        df_daily = df_daily[df_daily.index.notnull()]
        
        # 2. Sort oldest to newest
        df_daily.sort_index(inplace=True)
        
        # 3. Remove duplicate timestamps with keep='last'
        df_daily = df_daily[~df_daily.index.duplicated(keep='last')]
        
        # 4. Confirm all required columns exist
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [c for c in required_cols if c not in df_daily.columns]
        if missing_cols:
            logger.warning(f"[{symbol}] INVALID_DATA: Missing columns {missing_cols}")
            return {"status": "INVALID_DATA", "signals": []}
            
        # 5. Convert open/high/low/close/volume to numeric
        for c in required_cols:
            df_daily[c] = pd.to_numeric(df_daily[c], errors='coerce')
            
        # 6. Remove rows with NaN in required OHLCV fields
        df_daily.dropna(subset=required_cols, inplace=True)
        
        # 7. Reject structurally invalid candles
        invalid_mask = (
            (df_daily['high'] < df_daily['low']) |
            (df_daily['high'] < df_daily['open']) |
            (df_daily['high'] < df_daily['close']) |
            (df_daily['low'] > df_daily['open']) |
            (df_daily['low'] > df_daily['close'])
        )
        
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            df_daily = df_daily[~invalid_mask]
            
        # 8. Verify minimum candles required
        if len(df_daily) < CONFIG["MIN_CANDLES_REQUIRED"]:
            logger.warning(f"[{symbol}] INSUFFICIENT VALID HISTORY: {len(df_daily)} valid candles found, minimum {CONFIG['MIN_CANDLES_REQUIRED']} required.")
            return {"status": "INSUFFICIENT_HISTORY", "signals": []}
            
        # Run vectorized indicator script
        df_indicators = calculate_indicators(df_daily)
        
        results = []
        start_date = pd.to_datetime(CONFIG.get("START_DATE", "2021-01-01"))
        resolved_date_ts = CONFIG.get("SCAN_DATE_RESOLVED")
        
        # Format dates
        date_fmt = '%Y-%m-%d %H:%M' if TIMEFRAME != "1D" else '%Y-%m-%d'
        
        # Helper to construct matching dict
        def make_dict(date, row, idx):
            prev_close = float(df_indicators['close'].iloc[idx-1]) if idx > 0 else 0.0
            prev_volume = float(df_indicators['volume'].iloc[idx-1]) if idx > 0 else 0.0
            bar_label = date.strftime(date_fmt)
            return {
                'Symbol': symbol,
                'Date': bar_label,
                'Open': float(row['open']),
                'High': float(row['high']),
                'Low': float(row['low']),
                'Close': float(row['close']),
                'Volume': int(row['volume']),
                'SMA20': float(row['sma20']),
                'SMA40': float(row['sma40']),
                'SMA60': float(row['sma60']),
                # Original ranking fields (LOCKED names expected by rank calculator)
                'range_exp_ratio': float(row['range_exp_ratio']),
                'vol_exp_ratio': float(row['vol_exp_ratio']),
                'mom_20_ratio': float(row['mom_20_ratio']),
                # Audit columns
                'range_value': float(row['range']),
                'previous_7_range_max': float(row['prev_7_ranges_max']),
                'range_expansion_ratio': float(row['range_exp_ratio']),
                'volume_expansion_ratio': float(row['vol_exp_ratio']),
                'previous_close': prev_close,
                'previous_volume': prev_volume,
                'source_candle_timestamp': date,
                'Range Expansion %': float(row['range_exp_pct']),
                'Volume Expansion %': float(row['vol_exp_pct']),
                "Today's Range": float(row['range'])
            }

        if resolved_date_ts is not None:
            scan_date_str = CONFIG.get("SCAN_DATE")
            # If manual date was date-only (no time component), replicate original date filtering
            has_time = " " in scan_date_str.strip() or ":" in scan_date_str.strip() if scan_date_str and scan_date_str != "LATEST" else True
            
            if has_time or TIMEFRAME == "1D":
                mask = df_indicators.index == resolved_date_ts
            else:
                mask = df_indicators.index.normalize() == resolved_date_ts.normalize()
                
            matched = df_indicators[mask]
            for date, row in matched[matched['signal']].iterrows():
                idx = df_indicators.index.get_loc(date)
                results.append(make_dict(date, row, idx))
                
            if matched.empty and not (has_time or TIMEFRAME == "1D"):
                return {
                    "status": "MISSING_TARGET_CANDLE",
                    "signals": [],
                    "expected": resolved_date_ts,
                    "actual": df_indicators.index[-1] if not df_indicators.empty else None
                }
        elif CONFIG.get("SCAN_HISTORICAL", False):
            # Mode A (Historical)
            df_signals = df_indicators[(df_indicators.index >= start_date) & df_indicators['signal']]
            for date, row in df_signals.iterrows():
                idx = df_indicators.index.get_loc(date)
                results.append(make_dict(date, row, idx))
        else:
            # Mode D (Normal Live Mode)
            target_ts = CONFIG.get("LIVE_TARGET_TIMESTAMP")
            if target_ts is None:
                raise ValueError("Global target timestamp is not set in live mode.")
                
            if target_ts in df_indicators.index:
                row = df_indicators.loc[target_ts]
                if row['signal']:
                    idx = df_indicators.index.get_loc(target_ts)
                    results.append(make_dict(target_ts, row, idx))
            else:
                return {
                    "status": "MISSING_TARGET_CANDLE",
                    "signals": [],
                    "expected": target_ts,
                    "actual": df_indicators.index[-1] if not df_indicators.empty else None
                }
                
        return {"status": "SUCCESS", "signals": results}
    except Exception as e:
        logger.error(f"Error scanning symbol {symbol}: {type(e).__name__} - {str(e)}")
        return {"status": "FAILED", "signals": [], "error": f"{type(e).__name__}: {str(e)}"}

# ─────────────────────────────────────────────────────────────────────────────
# 5. MULTI-THREADED SCANNER ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def run_scanner(symbols: list) -> pd.DataFrame:
    """
    Scans all symbols using ThreadPoolExecutor, filters candidates, and returns matches.
    """
    logger.info("Scanning stock tables in DuckDB database...")
    
    # Resolve scan date settings
    scan_date_str = CONFIG.get("SCAN_DATE")
    if scan_date_str == "LATEST":
        # Resolve 'LATEST' scan date from database system metadata
        conn = None
        try:
            conn = duckdb.connect(MARKET_DB_PATH, read_only=True)
            res = conn.execute("SELECT MAX(latest_4h_timestamp) FROM system_metadata.stock_tables;").fetchone()
            resolved_date = res[0] if (res and res[0]) else None
        except Exception as e:
            raise ValueError(f"Failed to query global latest completed 4H timestamp from database: {e}")
        finally:
            if conn is not None:
                conn.close()
        
        if resolved_date is None:
            raise ValueError("GLOBAL LATEST COMPLETED TIMESTAMP CANNOT BE DETERMINED! STOPPING SCANNER.")
            
        logger.info(f"Resolved 'LATEST' scan date to: {resolved_date}")
        CONFIG["SCAN_DATE_RESOLVED"] = pd.to_datetime(resolved_date)
    elif scan_date_str:
        CONFIG["SCAN_DATE_RESOLVED"] = pd.to_datetime(scan_date_str)
        logger.info(f"Scan date configured to: {CONFIG['SCAN_DATE_RESOLVED']}")
    else:
        CONFIG["SCAN_DATE_RESOLVED"] = None
        
    matched_stocks = []
    
    total_symbols = len(symbols)
    successfully_loaded = 0
    exact_target_candle_found = 0
    missing_target_candle = 0
    insufficient_history = 0
    invalid_data = 0
    failed_with_errors = 0
    
    workers = CONFIG["MAX_WORKERS"]
    logger.info(f"Spawning ThreadPoolExecutor with {workers} workers...")
    
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(scan_single_symbol, sym): sym for sym in symbols}
        with tqdm(total=len(symbols), desc="Scanning Stocks", unit="symbol") as pbar:
            for future in as_completed(futures):
                res = future.result()
                status = res["status"]
                signals = res.get("signals", [])
                
                if status == "SUCCESS":
                    successfully_loaded += 1
                    target_ts = CONFIG.get("LIVE_TARGET_TIMESTAMP") or CONFIG.get("SCAN_DATE_RESOLVED")
                    if target_ts is not None:
                        exact_target_candle_found += 1
                    matched_stocks.extend(signals)
                elif status == "MISSING_TARGET_CANDLE":
                    successfully_loaded += 1
                    missing_target_candle += 1
                    # Log missing target candle
                    expected_ts = res.get("expected")
                    actual_ts = res.get("actual")
                    symbol_failed = futures[future]
                    logger.info(f"MISSING TARGET 4H CANDLE - Symbol: {symbol_failed}, Expected: {expected_ts}, Actual latest: {actual_ts}")
                elif status == "INSUFFICIENT_HISTORY":
                    insufficient_history += 1
                elif status == "INVALID_DATA":
                    invalid_data += 1
                elif status == "FAILED":
                    failed_with_errors += 1
                    
                pbar.update(1)
                
    elapsed = time.time() - start_time
    logger.info(f"Scan complete in {elapsed:.2f} seconds.")
    
    # Print summary table
    print("\n" + "=" * 50)
    print("  SCANNER EXECUTION SUMMARY")
    print("=" * 50)
    print(f"Total symbols:              {total_symbols}")
    print(f"Successfully loaded:        {successfully_loaded}")
    print(f"Exact target candle found:  {exact_target_candle_found}")
    print(f"Missing target candle:      {missing_target_candle}")
    print(f"Insufficient history:       {insufficient_history}")
    print(f"Invalid data:               {invalid_data}")
    print(f"Failed with errors:         {failed_with_errors}")
    print(f"Signals found:              {len(matched_stocks)}")
    print("=" * 50 + "\n")
    
    if not matched_stocks:
        return pd.DataFrame()
        
    df_results = pd.DataFrame(matched_stocks)
    return df_results

# ─────────────────────────────────────────────────────────────────────────────
# 6. DUCKDB SCHEMA MIGRATION UTILITY
# ─────────────────────────────────────────────────────────────────────────────
def migrate_scanner_tables_schema(conn):
    """
    Safely adds missing scoring audit columns to DuckDB tables if they do not exist.
    """
    existing_cols_signals = [col[1].lower() for col in conn.execute("PRAGMA table_info(live_scanner_signals);").fetchall()]
    
    new_cols = {
        'range_score': 'DOUBLE',
        'volume_score': 'DOUBLE',
        'momentum_score': 'DOUBLE',
        'rank_score': 'DOUBLE',
        'final_rank': 'INTEGER'
    }
    
    for col_name, col_type in new_cols.items():
        if col_name.lower() not in existing_cols_signals:
            conn.execute(f"ALTER TABLE live_scanner_signals ADD COLUMN {col_name} {col_type};")
            logger.info(f"Migrated live_scanner_signals: added column {col_name} ({col_type})")
            
    existing_cols_current = [col[1].lower() for col in conn.execute("PRAGMA table_info(current_live_matches);").fetchall()]
    for col_name, col_type in new_cols.items():
        if col_name.lower() not in existing_cols_current:
            conn.execute(f"ALTER TABLE current_live_matches ADD COLUMN {col_name} {col_type};")
            logger.info(f"Migrated current_live_matches: added column {col_name} ({col_type})")

# ─────────────────────────────────────────────────────────────────────────────
# 7. DUCKDB SCANNER DATABASE WRITER (WITH TRANSACTIONS & DUPLICATE PROTECTION)
# ─────────────────────────────────────────────────────────────────────────────
def save_matches_to_scanner_db(df_matches: pd.DataFrame, scan_time: datetime, latest_candle_time: datetime, stocks_scanned: int, mode: str):
    """
    Saves finalized matched stocks to the live scanner database using transaction safety
    and explicit column target mappings.
    Only NORMAL_LIVE mode updates current_live_matches and scanner_state.
    """
    os.makedirs(os.path.dirname(SCANNER_DB_PATH), exist_ok=True)
    
    conn = None
    try:
        conn = duckdb.connect(SCANNER_DB_PATH)
        conn.execute("BEGIN TRANSACTION;")
        # Self-healing drop if column layout is mismatch/stale
        try:
            cols_cur = [col[1].lower() for col in conn.execute("PRAGMA table_info(current_live_matches);").fetchall()]
            if cols_cur and "timeframe" not in cols_cur:
                conn.execute("DROP TABLE current_live_matches;")
                logger.info("Dropped legacy current_live_matches to rebuild with correct schema.")
        except Exception as e:
            logger.warning(f"Error checking current_live_matches schema: {e}")
            
        try:
            cols_sig = [col[1].lower() for col in conn.execute("PRAGMA table_info(live_scanner_signals);").fetchall()]
            if cols_sig and "timeframe" not in cols_sig:
                conn.execute("ALTER TABLE live_scanner_signals ADD COLUMN timeframe VARCHAR;")
                logger.info("Migrated live_scanner_signals: added column timeframe (VARCHAR)")
        except Exception as e:
            logger.warning(f"Error checking live_scanner_signals schema: {e}")

        # 1. Ensure table exists (original base columns + scoring columns)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS live_scanner_signals (
            symbol VARCHAR,
            signal_timestamp TIMESTAMP,
            timeframe VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume DOUBLE,
            sma20 DOUBLE,
            sma40 DOUBLE,
            sma60 DOUBLE,
            scan_timestamp TIMESTAMP,
            range_value DOUBLE,
            previous_7_range_max DOUBLE,
            range_expansion_ratio DOUBLE,
            volume_expansion_ratio DOUBLE,
            previous_close DOUBLE,
            previous_volume DOUBLE,
            source_candle_timestamp TIMESTAMP,
            range_score DOUBLE,
            volume_score DOUBLE,
            momentum_score DOUBLE,
            rank_score DOUBLE,
            final_rank INTEGER,
            PRIMARY KEY (symbol, signal_timestamp, timeframe)
        );
        """)
        
        # Ensure current_live_matches exists
        conn.execute("""
        CREATE TABLE IF NOT EXISTS current_live_matches (
            symbol VARCHAR,
            signal_timestamp TIMESTAMP,
            timeframe VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume DOUBLE,
            sma20 DOUBLE,
            sma40 DOUBLE,
            sma60 DOUBLE,
            scan_timestamp TIMESTAMP,
            range_value DOUBLE,
            previous_7_range_max DOUBLE,
            range_expansion_ratio DOUBLE,
            volume_expansion_ratio DOUBLE,
            previous_close DOUBLE,
            previous_volume DOUBLE,
            source_candle_timestamp TIMESTAMP,
            range_score DOUBLE,
            volume_score DOUBLE,
            momentum_score DOUBLE,
            rank_score DOUBLE,
            final_rank INTEGER
        );
        """)
        
        # Ensure scanner_state table exists
        conn.execute("""
        CREATE TABLE IF NOT EXISTS scanner_state (
            scanner_name VARCHAR PRIMARY KEY,
            timeframe VARCHAR,
            last_processed_candle TIMESTAMP,
            last_scan_timestamp TIMESTAMP,
            status VARCHAR,
            stocks_scanned INTEGER,
            signals_found INTEGER
        );
        """)
        
        # Run table schema migrations
        migrate_scanner_tables_schema(conn)
        
        if not df_matches.empty:
            rows_to_insert = []
            for _, r in df_matches.iterrows():
                signal_ts = pd.to_datetime(r['Date'])
                
                rows_to_insert.append({
                    'symbol': r['Symbol'],
                    'signal_timestamp': signal_ts,
                    'timeframe': TIMEFRAME,
                    'open': float(r['Open']),
                    'high': float(r['High']),
                    'low': float(r['Low']),
                    'close': float(r['Close']),
                    'volume': float(r['Volume']),
                    'sma20': float(r['SMA20']),
                    'sma40': float(r['SMA40']),
                    'sma60': float(r['SMA60']),
                    'scan_timestamp': scan_time,
                    'range_value': float(r['range_value']),
                    'previous_7_range_max': float(r['previous_7_range_max']),
                    'range_expansion_ratio': float(r['range_expansion_ratio']),
                    'volume_expansion_ratio': float(r['volume_expansion_ratio']),
                    'previous_close': float(r['previous_close']),
                    'previous_volume': float(r['previous_volume']),
                    'source_candle_timestamp': signal_ts,
                    'range_score': float(r['range_score']) if pd.notnull(r.get('range_score')) else None,
                    'volume_score': float(r['volume_score']) if pd.notnull(r.get('volume_score')) else None,
                    'momentum_score': float(r['momentum_score']) if pd.notnull(r.get('momentum_score')) else None,
                    'rank_score': float(r['Rank Score']) if pd.notnull(r.get('Rank Score')) else None,
                    'final_rank': int(r['final_rank']) if pd.notnull(r.get('final_rank')) else None
                })
                
            # Fetch existing keys from live_scanner_signals to do anti-join
            unique_dates = list({row['signal_timestamp'] for row in rows_to_insert})
            if unique_dates:
                placeholders = ",".join(["?"] * len(unique_dates))
                existing_rows = conn.execute(
                    f"SELECT symbol, signal_timestamp, timeframe FROM live_scanner_signals WHERE signal_timestamp IN ({placeholders})",
                    unique_dates
                ).fetchall()
                existing_keys = {(r[0], r[1], r[2]) for r in existing_rows}
            else:
                existing_keys = set()
                
            # Filter rows that do not exist
            new_rows = [
                row for row in rows_to_insert 
                if (row['symbol'], row['signal_timestamp'], row['timeframe']) not in existing_keys
            ]
            
            cols = [
                'symbol', 'signal_timestamp', 'timeframe', 'open', 'high', 'low', 'close', 'volume',
                'sma20', 'sma40', 'sma60', 'scan_timestamp', 'range_value', 'previous_7_range_max',
                'range_expansion_ratio', 'volume_expansion_ratio', 'previous_close', 'previous_volume',
                'source_candle_timestamp', 'range_score', 'volume_score', 'momentum_score', 'rank_score', 'final_rank'
            ]
            col_list_str = ", ".join(cols)
            
            # Insert new signals
            if new_rows:
                df_new = pd.DataFrame(new_rows)
                conn.execute(f"INSERT INTO live_scanner_signals ({col_list_str}) SELECT {col_list_str} FROM df_new;")
                logger.info(f"Appended {len(new_rows)} new unique signals to live_scanner_signals.")
            else:
                logger.info("No new unique signals to append (all matched rows already exist).")
                
            # Refresh current_live_matches only if in NORMAL_LIVE mode
            if mode == "NORMAL_LIVE":
                if latest_candle_time is not None:
                    latest_candle_ts = pd.to_datetime(latest_candle_time)
                    current_matches = [row for row in rows_to_insert if row['signal_timestamp'] == latest_candle_ts]
                else:
                    current_matches = []
                    
                conn.execute("DELETE FROM current_live_matches;")
                if current_matches:
                    df_curr = pd.DataFrame(current_matches)
                    conn.execute(f"INSERT INTO current_live_matches ({col_list_str}) SELECT {col_list_str} FROM df_curr;")
                    logger.info(f"[Live] Refreshed current_live_matches with {len(current_matches)} matches from {latest_candle_time}.")
                else:
                    logger.info("[Live] Cleared current_live_matches (no matches found for latest completed candle).")
        else:
            if mode == "NORMAL_LIVE":
                # Clear current_live_matches if no matches found
                conn.execute("DELETE FROM current_live_matches;")
                logger.info("[Live] Cleared current_live_matches (no matches found).")
            
        # Update scanner_state only if in NORMAL_LIVE mode
        if mode == "NORMAL_LIVE":
            if latest_candle_time is None:
                raise ValueError("latest_candle_time timestamp is mandatory in NORMAL_LIVE mode and cannot be null!")
                
            conn.execute("""
                INSERT INTO scanner_state (
                    scanner_name, timeframe, last_processed_candle, last_scan_timestamp, status, stocks_scanned, signals_found
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (scanner_name) DO UPDATE SET
                    timeframe = EXCLUDED.timeframe,
                    last_processed_candle = EXCLUDED.last_processed_candle,
                    last_scan_timestamp = EXCLUDED.last_scan_timestamp,
                    status = EXCLUDED.status,
                    stocks_scanned = EXCLUDED.stocks_scanned,
                    signals_found = EXCLUDED.signals_found;
            """, [
                "volatility_expansion_4h", TIMEFRAME, latest_candle_time, scan_time, "SUCCESS", stocks_scanned, len(df_matches)
            ])
            logger.info(f"[Live] Updated scanner_state with last_processed_candle = {latest_candle_time}")
            
        conn.execute("COMMIT;")
    except Exception as e:
        if conn is not None:
            conn.execute("ROLLBACK;")
        logger.error(f"Transaction failed, changes rolled back: {e}")
        raise e
    finally:
        if conn is not None:
            conn.close()

# ─────────────────────────────────────────────────────────────────────────────
# 8. STYLED EXCEL EXPORT (PREMIUM INSTITUTIONAL STYLING)
# ─────────────────────────────────────────────────────────────────────────────
def save_and_style_excel(df: pd.DataFrame, output_path: str):
    """
    Saves the final DataFrame to Excel and applies a stunning, professional dark slate
    styling using openpyxl. Supports exporting empty sheets with styled headers.
    """
    logger.info(f"Exporting results to Excel: {output_path}")
    
    success = False
    current_path = output_path
    
    for attempt in range(1, 6):
        try:
            # Write to Excel
            df.to_excel(current_path, index=False)
            
            # Load workbook for styling
            wb = openpyxl.load_workbook(current_path)
            ws = wb.active
            ws.title = "Scanner Matches"
            
            header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
            alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
            normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
            
            header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
            data_font = Font(name="Segoe UI", size=10, color="1E293B")
            
            align_center = Alignment(horizontal="center", vertical="center")
            align_right = Alignment(horizontal="right", vertical="center")
            
            thin_border_side = Side(style='thin', color='E2E8F0')
            cell_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
            
            ws.freeze_panes = "A2"
            ws.row_dimensions[1].height = 28
            
            max_col = ws.max_column
            headers = [ws.cell(1, c).value for c in range(1, max_col + 1)]
            
            # Style Header Row
            for col_idx in range(1, max_col + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = align_center
                cell.border = cell_border
                
            # Style Data Rows
            for row_idx in range(2, ws.max_row + 1):
                ws.row_dimensions[row_idx].height = 20
                row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
                
                for col_idx in range(1, max_col + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.fill = row_fill
                    cell.font = data_font
                    cell.border = cell_border
                    
                    col_name = headers[col_idx - 1]
                    
                    # Formats and alignments
                    if col_name in ['Symbol', 'Date']:
                        cell.alignment = align_center
                    elif col_name in ['Open', 'High', 'Low', 'Close', "Today's Range", 'SMA20', 'SMA40', 'SMA60', 'range_value', 'previous_7_range_max', 'range_expansion_ratio', 'volume_expansion_ratio', 'previous_close', 'previous_volume']:
                        cell.alignment = align_right
                        cell.number_format = '#,##0.00'
                    elif col_name in ['Volume']:
                        cell.alignment = align_right
                        cell.number_format = '#,##0'
                    elif col_name in ['Range Expansion %', 'Volume Expansion %']:
                        cell.alignment = align_right
                        cell.number_format = '+0.00%;-0.00%;0.00%'
                        if isinstance(cell.value, (int, float)):
                            cell.value = cell.value / 100.0
                            
            # Auto-adjust column widths
            for col in ws.columns:
                max_len = 0
                col_letter = get_column_letter(col[0].column)
                for cell in col:
                    val = str(cell.value or '')
                    if isinstance(cell.value, float):
                        val = f"{cell.value:.2f}"
                    elif isinstance(cell.value, int):
                        val = f"{cell.value:,}"
                    max_len = max(max_len, len(val))
                ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
                
            wb.save(current_path)
            wb.close()
            logger.info("Excel formatting and save completed successfully.")
            success = True
            break
        except Exception as e:
            logger.warning(f"[Attempt {attempt}/5] File {current_path} is locked: {e}")
            if attempt < 5:
                time.sleep(3)
                
    if not success:
        fallback_path = output_path.replace(".xlsx", f"_fallback_{int(time.time())}.xlsx")
        logger.error(f"Fallback saving to: {fallback_path}")
        try:
            df.to_excel(fallback_path, index=False)
            wb = openpyxl.load_workbook(fallback_path)
            ws = wb.active
            for col_idx in range(1, ws.max_column + 1):
                ws.cell(row=1, column=col_idx).font = Font(bold=True)
            wb.save(fallback_path)
            wb.close()
        except Exception as fallback_err:
            logger.error(f"Fallback save failed: {fallback_err}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. SCORING & FINALIZATION SERVICE
# ─────────────────────────────────────────────────────────────────────────────
def finalize_scanner_results(df_candidates: pd.DataFrame, mode: str, enable_ranking: bool) -> pd.DataFrame:
    """
    Receives all matching candidates, calculates ranks dynamically (if enabled),
    applies sorting and Top-N restrictions, and returns the final result.
    """
    if df_candidates.empty:
        return pd.DataFrame()
        
    df_results = df_candidates.copy()
    
    # Initialize ranking columns
    df_results['range_score'] = np.nan
    df_results['volume_score'] = np.nan
    df_results['momentum_score'] = np.nan
    df_results['Rank Score'] = np.nan
    df_results['final_rank'] = np.nan
    
    if enable_ranking:
        # Calculate percentile-based ranking scores dynamically across matches
        df_results['range_score'] = df_results['range_exp_ratio'].rank(pct=True)
        df_results['volume_score'] = df_results['vol_exp_ratio'].rank(pct=True)
        df_results['momentum_score'] = df_results['mom_20_ratio'].rank(pct=True)
        
        # Rank Score formula: 40% range + 30% volume + 30% momentum percentile ranks
        df_results['Rank Score'] = (
            0.40 * df_results['range_score'] +
            0.30 * df_results['volume_score'] +
            0.30 * df_results['momentum_score']
        )
        
        # Sort highest to lowest by Rank Score
        df_results.sort_values(by='Rank Score', ascending=False, inplace=True)
        df_results.reset_index(drop=True, inplace=True)
        
        # Add final_rank index position
        df_results['final_rank'] = df_results.index + 1
        
        # Keep Top N if not historical and not scanning a specific date/LATEST
        if mode in ["BACKTEST_HISTORICAL", "MANUAL_DATE", "LATEST_TEST"]:
            df_top_n = df_results.copy()
        else:
            df_top_n = df_results.head(CONFIG["TOP_N_RANK"]).copy()
    else:
        # No sorting by rank score, sort by Date and Symbol for clean sequence
        if 'Date' in df_results.columns:
            df_results.sort_values(by=['Date', 'Symbol'], ascending=[True, True], inplace=True)
            df_results.reset_index(drop=True, inplace=True)
        df_top_n = df_results.copy()
        
    return df_top_n

# ─────────────────────────────────────────────────────────────────────────────
# 10. MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # 0. Startup Banner
    logger.info("TIMESTAMP CONVENTION: timezone-naive local time (Kolkata)")
    
    # Determine latest completed candle from market_data.duckdb
    if not os.path.exists(MARKET_DB_PATH):
        raise FileNotFoundError(f"Market database file '{MARKET_DB_PATH}' does not exist! Please check configuration.")
        
    conn_m = None
    try:
        conn_m = duckdb.connect(MARKET_DB_PATH, read_only=True)
        res = conn_m.execute("SELECT MAX(latest_4h_timestamp) FROM system_metadata.stock_tables;").fetchone()
        latest_completed = res[0] if res else None
    except Exception as e:
        raise RuntimeError(f"Failed to query global latest completed 4H timestamp from database: {e}")
    finally:
        if conn_m is not None:
            conn_m.close()
        
    if latest_completed is None:
        raise ValueError("GLOBAL LATEST COMPLETED TIMESTAMP CANNOT BE DETERMINED! STOPPING SCANNER.")
        
    # Resolve Mode
    scan_historical = CONFIG.get("SCAN_HISTORICAL", True)
    scan_date = CONFIG.get("SCAN_DATE")
    
    if scan_historical and scan_date is None:
        mode = "BACKTEST_HISTORICAL"
    elif scan_date == "LATEST":
        mode = "LATEST_TEST"
    elif scan_date is not None:
        mode = "MANUAL_DATE"
    else:
        mode = "NORMAL_LIVE"
        
    # Set Live target globally
    CONFIG["LIVE_TARGET_TIMESTAMP"] = pd.to_datetime(latest_completed).tz_localize(None)
        
    # Query last processed candle from live_scanner.duckdb
    last_processed = None
    if os.path.exists(SCANNER_DB_PATH):
        conn_s = None
        try:
            conn_s = duckdb.connect(SCANNER_DB_PATH, read_only=True)
            row = conn_s.execute("SELECT last_processed_candle FROM scanner_state WHERE scanner_name = 'volatility_expansion_4h';").fetchone()
            last_processed = row[0] if row else None
        except Exception as e:
            logger.warning(f"Failed to read scanner state: {e}")
        finally:
            if conn_s is not None:
                conn_s.close()
                
    # Format naive Timestamps for logging comparison
    last_processed_ts = pd.to_datetime(last_processed).tz_localize(None) if last_processed is not None else None
    
    # ── STARTUP BANNER ──────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  CHARTINK STRATEGY REPLICA SCANNER  |  VOLATILITY & MOMENTUM EXPANSION")
    print(f"  EXECUTION MODE        : {mode}")
    print(f"  TIMEFRAME             : {TIMEFRAME}")
    print(f"  LIVE TARGET TIMESTAMP : {CONFIG['LIVE_TARGET_TIMESTAMP']}")
    print(f"  LAST PROCESSED CANDLE : {last_processed_ts}")
    print(f"  RANKING ENABLED       : {ENABLE_RANKING}")
    print(f"  TOP_N_RANK            : {CONFIG['TOP_N_RANK']}")
    print("=" * 80 + "\n")
            
    # Check if we should bypass scanning (only NORMAL_LIVE mode skips)
    if mode == "NORMAL_LIVE" and last_processed_ts is not None:
        if CONFIG["LIVE_TARGET_TIMESTAMP"] <= last_processed_ts:
            logger.info("NO NEW COMPLETED 4H CANDLE — SCAN SKIPPED")
            return
            
    # 4. Run the scanner
    symbols = load_symbols()
    df_candidates = run_scanner(symbols)
    
    # Finalize candidates through same-result selection (scoring, ranking, Top-N)
    df_final = finalize_scanner_results(df_candidates, mode=mode, enable_ranking=ENABLE_RANKING)
    
    # 5. Save matches to the live scanner database (only if NORMAL_LIVE or PERSIST_NON_LIVE_RESULTS is True)
    scan_time = datetime.now()
    if mode == "NORMAL_LIVE" or PERSIST_NON_LIVE_RESULTS:
        save_matches_to_scanner_db(df_final, scan_time, latest_completed, len(symbols), mode=mode)
    else:
        logger.info("Non-live mode: skipping database write (PERSIST_NON_LIVE_RESULTS is False).")
        
    # Style and export final result to Excel
    if ENABLE_RANKING:
        cols_to_keep = [
            'Symbol', 'Date', 'Close', 'Volume', "Today's Range",
            'Range Expansion %', 'Volume Expansion %', 'SMA20', 'SMA40', 'SMA60'
        ]
    else:
        cols_to_keep = [
            'Symbol', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'SMA20', 'SMA40', 'SMA60'
        ]
        
    if df_final.empty:
        df_excel_ready = pd.DataFrame(columns=cols_to_keep)
    else:
        df_excel_ready = df_final[cols_to_keep].copy()
        
    # Log final Ranked/Chronological console table
    display_limit = len(df_excel_ready)
    if ENABLE_RANKING:
        logger.info("\n" + "=" * 85 + "\n" + f"  DISPLAYING TOP MATCHES (Sorted by Rank Score) (Total {display_limit})" + "\n" + "=" * 85)
    else:
        logger.info("\n" + "=" * 85 + "\n" + f"  DISPLAYING ALL MATCHES (Chronological) (Total {display_limit})" + "\n" + "=" * 85)
    
    print_df = df_excel_ready.head(display_limit).copy()
    if 'Open' in print_df.columns:
        print_df['Open'] = print_df['Open'].apply(lambda x: f"{x:,.2f}")
    if 'High' in print_df.columns:
        print_df['High'] = print_df['High'].apply(lambda x: f"{x:,.2f}")
    if 'Low' in print_df.columns:
        print_df['Low'] = print_df['Low'].apply(lambda x: f"{x:,.2f}")
    if 'Close' in print_df.columns:
        print_df['Close'] = print_df['Close'].apply(lambda x: f"{x:,.2f}")
    if 'Volume' in print_df.columns:
        print_df['Volume'] = print_df['Volume'].apply(lambda x: f"{x:,}")
    
    print(tabulate(print_df, headers='keys', tablefmt='psql', showindex=False))
    print("=" * 85 + "\n")
    
    save_and_style_excel(df_excel_ready, CONFIG["OUTPUT_FILE"])
    logger.info(f"Process complete! Output results (Total {len(df_excel_ready)} rows) saved in: {CONFIG['OUTPUT_FILE']}")

if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        logger.error(f"Global execution failed: {err}")
        sys.exit(1)
