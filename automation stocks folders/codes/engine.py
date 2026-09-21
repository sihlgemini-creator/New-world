import os
import sys
import yfinance as yf
import pandas as pd
from datetime import datetime
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import requests
from codes import config

class SQLReadError(Exception):
    pass

def empty_ohlcv_dataframe() -> pd.DataFrame:
    df = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])
    df.index = pd.DatetimeIndex([], name='Datetime')
    return df

def table_exists(conn, schema: str, table_name: str) -> bool:
    """
    Checks if a table exists in the given schema.
    """
    query = """
        SELECT COUNT(*) 
        FROM information_schema.tables 
        WHERE LOWER(table_schema) = LOWER(?) 
          AND LOWER(table_name) = LOWER(?);
    """
    res = conn.execute(query, [schema, table_name]).fetchone()
    return res[0] > 0 if res else False


# ─────────────────────────────────────────────────────────────────────────────
# 1. STATE TRACKING
# ─────────────────────────────────────────────────────────────────────────────
def load_state() -> dict:
    if os.path.exists(config.STATE_FILE):
        try:
            with open(config.STATE_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "backfill_completed": False,
        "last_run_time": None
    }

def save_state(state: dict):
    os.makedirs(os.path.dirname(config.STATE_FILE), exist_ok=True)
    try:
        with open(config.STATE_FILE, 'w') as f:
            json.dump(state, f, indent=4)
    except Exception as e:
        print(f"Error saving engine state: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATABASE INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────
def initialize_database(conn=None):
    """
    Consolidates database schema & metadata table setup.
    If conn is provided, uses it. Otherwise, opens a connection, executes, and closes it.
    """
    import duckdb
    os.makedirs(os.path.dirname(config.SQL_DATABASE_PATH), exist_ok=True)
    should_close = False
    if conn is None:
        conn = duckdb.connect(config.SQL_DATABASE_PATH)
        should_close = True
        
    conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{config.MASTER_15M_SCHEMA}";')
    conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{config.TARGET_4H_SCHEMA}";')
    conn.execute('CREATE SCHEMA IF NOT EXISTS "system_metadata";')
    
    conn.execute("""
    CREATE TABLE IF NOT EXISTS system_metadata.stock_tables (
        symbol VARCHAR PRIMARY KEY,
        master_15m_table VARCHAR,
        tf_4h_table VARCHAR,
        last_15m_update TIMESTAMP,
        last_4h_conversion TIMESTAMP,
        "15m_row_count" BIGINT,
        "4h_row_count" BIGINT,
        latest_15m_timestamp TIMESTAMP,
        latest_4h_timestamp TIMESTAMP,
        status_15m VARCHAR,
        last_error_15m VARCHAR,
        status_4h VARCHAR,
        last_error_4h VARCHAR
    );
    """)
    if should_close:
        conn.close()

def update_stock_metadata_15m(conn, symbol: str, status: str, error_msg: str = "", 
                              row_count: int = 0, latest_timestamp: datetime = None, did_write: bool = False):
    """
    Centralizes 15m metadata updates to avoid duplicated SQL INSERT/ON CONFLICT statements.
    If did_write is True, updates last_15m_update timestamp.
    Writes None to tf_4h_table to prevent pretending it already exists.
    """
    if status == "FAILED":
        conn.execute("""
            INSERT INTO system_metadata.stock_tables (
                symbol, status_15m, last_error_15m
            ) VALUES (?, ?, ?)
            ON CONFLICT (symbol) DO UPDATE SET
                status_15m = EXCLUDED.status_15m,
                last_error_15m = EXCLUDED.last_error_15m;
        """, [symbol, "FAILED", error_msg])
        return

    # Success case: row_count and latest_timestamp are passed directly
    # If did_write is True, we set last_15m_update to now
    last_15m_up = datetime.now() if did_write else None
    
    if did_write:
        conn.execute("""
            INSERT INTO system_metadata.stock_tables (
                symbol, master_15m_table, tf_4h_table, last_15m_update, last_4h_conversion,
                "15m_row_count", "4h_row_count", latest_15m_timestamp, latest_4h_timestamp,
                status_15m, last_error_15m, status_4h, last_error_4h
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol) DO UPDATE SET
                master_15m_table = EXCLUDED.master_15m_table,
                last_15m_update = EXCLUDED.last_15m_update,
                "15m_row_count" = EXCLUDED."15m_row_count",
                latest_15m_timestamp = EXCLUDED.latest_15m_timestamp,
                status_15m = EXCLUDED.status_15m,
                last_error_15m = EXCLUDED.last_error_15m;
        """, [
            symbol, symbol, None, last_15m_up, None,
            row_count, 0, latest_timestamp, None,
            "SUCCESS", "", "N/A", ""
        ])
    else:
        conn.execute("""
            INSERT INTO system_metadata.stock_tables (
                symbol, master_15m_table, tf_4h_table,
                "15m_row_count", "4h_row_count", latest_15m_timestamp, latest_4h_timestamp,
                status_15m, last_error_15m, status_4h, last_error_4h
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol) DO UPDATE SET
                master_15m_table = EXCLUDED.master_15m_table,
                "15m_row_count" = EXCLUDED."15m_row_count",
                latest_15m_timestamp = EXCLUDED.latest_15m_timestamp,
                status_15m = EXCLUDED.status_15m,
                last_error_15m = EXCLUDED.last_error_15m;
        """, [
            symbol, symbol, None,
            row_count, 0, latest_timestamp, None,
            "SUCCESS", "", "N/A", ""
        ])

# ─────────────────────────────────────────────────────────────────────────────
# 3. SYMBOL LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_symbols() -> list:
    """
    Loads symbols from Excel or CSV. Downloads from NSE if not found,
    and fails clearly if all loading strategies fail.
    """
    # 1. Try reading from config.SYMBOLS_FILE_XLSX
    if os.path.exists(config.SYMBOLS_FILE_XLSX):
        try:
            df = pd.read_excel(config.SYMBOLS_FILE_XLSX)
            if 'Symbol' in df.columns:
                symbols = df['Symbol'].dropna().astype(str).str.strip().tolist()
                if symbols:
                    print(f"Loaded {len(symbols)} symbols from Excel: {config.SYMBOLS_FILE_XLSX}")
                    return symbols
        except Exception as e:
            print(f"Error reading Excel symbol file: {e}")

    # 2. Try reading from config.SYMBOLS_FILE_CSV
    if os.path.exists(config.SYMBOLS_FILE_CSV):
        try:
            df = pd.read_csv(config.SYMBOLS_FILE_CSV)
            if 'Symbol' in df.columns:
                symbols = df['Symbol'].dropna().astype(str).str.strip().tolist()
                if symbols:
                    print(f"Loaded {len(symbols)} symbols from CSV: {config.SYMBOLS_FILE_CSV}")
                    return symbols
        except Exception as e:
            print(f"Error reading CSV symbol file: {e}")

    # 3. Fallback: Download from NSE
    print("Symbols file not found locally. Attempting to download official Nifty 500 list from NSE...")
    try:
        url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/100.0.0.0 Safari/537.36'
        }
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code == 200:
            from io import StringIO
            df = pd.read_csv(StringIO(r.text))
            if 'Symbol' in df.columns:
                symbols = df['Symbol'].dropna().astype(str).str.strip().tolist()
                if symbols:
                    df[['Symbol']].to_csv(config.SYMBOLS_FILE_CSV, index=False)
                    print(f"Successfully downloaded and cached {len(symbols)} Nifty 500 symbols from NSE.")
                    return symbols
    except Exception as e:
        print(f"Failed to download Nifty 500 list from NSE: {e}")

    raise FileNotFoundError("Could not load symbols: local Excel/CSV files missing and download from NSE failed.")

# ─────────────────────────────────────────────────────────────────────────────
# 4. DATA QUALITY VALIDATION & NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────
def validate_15m_data(df: pd.DataFrame) -> bool:
    """
    Authoritative validation function for 15m OHLCV data.
    Raises ValueError with clear message if any validation checks fail.
    """
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index is not a DatetimeIndex.")
    if df.index.isnull().any():
        raise ValueError("Datetime index contains NaT values.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Datetime index is not sorted in ascending order.")
    if not df.index.is_unique:
        raise ValueError("Datetime index contains duplicate timestamps.")
        
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' is missing.")
        if df[col].isnull().any():
            raise ValueError(f"Column '{col}' contains NaN values.")
            
    # Value constraints
    if (df['Open'] <= 0).any():
        raise ValueError("Open price contains non-positive values.")
    if (df['High'] <= 0).any():
        raise ValueError("High price contains non-positive values.")
    if (df['Low'] <= 0).any():
        raise ValueError("Low price contains non-positive values.")
    if (df['Close'] <= 0).any():
        raise ValueError("Close price contains non-positive values.")
    if (df['Volume'] < 0).any():
        raise ValueError("Volume contains negative values.")
        
    # High/Low/Open/Close boundaries
    if (df['High'] < df['Open']).any():
        raise ValueError("High is less than Open in one or more candles.")
    if (df['High'] < df['Close']).any():
        raise ValueError("High is less than Close in one or more candles.")
    if (df['High'] < df['Low']).any():
        raise ValueError("High is less than Low in one or more candles.")
    if (df['Low'] > df['Open']).any():
        raise ValueError("Low is greater than Open in one or more candles.")
    if (df['Low'] > df['Close']).any():
        raise ValueError("Low is greater than Close in one or more candles.")
        
    return True

def normalize_ohlc_discrepancies(df: pd.DataFrame) -> tuple:
    """
    Explicitly corrects rounding or technical high/low discrepancies
    where High is less than Open/Close or Low is greater than Open/Close.
    Returns (df_normalized, correction_count).
    """
    if df.empty:
        return df, 0
    df = df.copy()
    disc_high = (df['High'] < df['Open']) | (df['High'] < df['Close']) | (df['High'] < df['Low'])
    disc_low = (df['Low'] > df['Open']) | (df['Low'] > df['Close'])
    disc_mask = disc_high | disc_low
    corr_count = int(disc_mask.sum())
    
    if corr_count > 0:
        df.loc[disc_mask, 'High'] = df.loc[disc_mask, ['High', 'Open', 'Close']].max(axis=1)
        df.loc[disc_mask, 'Low'] = df.loc[disc_mask, ['Low', 'Open', 'Close']].min(axis=1)
        
    return df, corr_count

def prepare_incoming_15m_data(df_raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Cleans, standardizes DatetimeIndex, sorts, deduplicates, drops invalid/null rows,
    normalizes OHLC discrepancies, and validates raw incoming yfinance data.
    """
    if df_raw is None or df_raw.empty:
        raise ValueError("Incoming raw data is empty.")
        
    df = df_raw.copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert(config.TIMEZONE).tz_localize(None)
    df.index = df.index.astype('datetime64[ns]')
    df.index.name = 'Datetime'
    
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep='last')]
    df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'], inplace=True)
    
    df = df[(df['Open'] > 0) & 
            (df['High'] > 0) & 
            (df['Low'] > 0) & 
            (df['Close'] > 0) & 
            (df['Volume'] >= 0)]
            
    df, corr_count = normalize_ohlc_discrepancies(df)
    if corr_count > 0:
        print(f"[Normalization] [{symbol}] Corrected {corr_count} rounding discrepancies in incoming data.")
        
    if df.empty:
        raise ValueError("Cleaned incoming data is empty after filtering.")
        
    validate_15m_data(df)
    return df

def merge_final_master_state(df_old: pd.DataFrame, df_incoming: pd.DataFrame) -> pd.DataFrame:
    """
    Combines existing historical master state and new clean incoming data
    to form the final expected master state.
    Index values are deduplicated, keeping the latest incoming values.
    """
    if df_old.empty:
        return df_incoming
    if df_incoming.empty:
        return df_old
        
    df_combined = pd.concat([df_old, df_incoming])
    df_combined.sort_index(inplace=True)
    df_combined = df_combined[~df_combined.index.duplicated(keep='last')]
    return df_combined

# ─────────────────────────────────────────────────────────────────────────────
# 5. CHANGE DETECTION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def detect_data_changes(df_old: pd.DataFrame, df_new: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies only new timestamps or existing timestamps with changed OHLCV values.
    Returns a DataFrame of only the changed/new rows.
    """
    df_old = df_old.copy()
    df_new = df_new.copy()
    df_old.index = df_old.index.astype('datetime64[ns]')
    df_new.index = df_new.index.astype('datetime64[ns]')
    
    if df_new.empty:
        return pd.DataFrame()
    if df_old.empty:
        return df_new
        
    # Find new rows (timestamps in df_new that are not in df_old)
    new_index = df_new.index.difference(df_old.index)
    df_added = df_new.loc[new_index]
    
    # Find overlapping rows
    overlap_index = df_new.index.intersection(df_old.index)
    if overlap_index.empty:
        return df_added
        
    df_old_overlap = df_old.loc[overlap_index]
    df_new_overlap = df_new.loc[overlap_index]
    
    # Compare OHLCV columns with float tolerance check
    cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    changed_mask = pd.Series(False, index=overlap_index)
    for col in cols:
        if col in ['Open', 'High', 'Low', 'Close']:
            diff = (df_new_overlap[col] - df_old_overlap[col]).abs()
            changed_mask = changed_mask | (diff > 1e-6)
        else:
            changed_mask = changed_mask | (df_new_overlap[col] != df_old_overlap[col])
            
    df_changed = df_new_overlap[changed_mask]
    
    if df_added.empty and df_changed.empty:
        return pd.DataFrame()
        
    return pd.concat([df_added, df_changed]).sort_index()

# ─────────────────────────────────────────────────────────────────────────────
# 6. DuckDB DATA ACCESS INTERFACE
# ─────────────────────────────────────────────────────────────────────────────
def get_quoted_table_name(schema: str, symbol: str) -> str:
    """
    Produces a safe, quoted table name identifier to avoid SQL injections and
    handle symbols with special characters (like M&M).
    """
    clean_schema = schema.strip().replace('"', '""')
    clean_symbol = symbol.strip().upper().replace('"', '""')
    return f'"{clean_schema}"."{clean_symbol}"'

def read_master_15m_sql(symbol: str) -> pd.DataFrame:
    """
    Reads existing 15m master data from the SQL table if it exists.
    Distinguishes database/table not found from actual SQL errors (which are raised).
    """
    import duckdb
    table_quoted = get_quoted_table_name(config.MASTER_15M_SCHEMA, symbol)
    
    # Case A: Database file does not exist
    if not os.path.exists(config.SQL_DATABASE_PATH):
        return empty_ohlcv_dataframe()
        
    conn = None
    try:
        conn = duckdb.connect(config.SQL_DATABASE_PATH)
        # Case B: Table does not exist in schema
        if not table_exists(conn, config.MASTER_15M_SCHEMA, symbol):
            return empty_ohlcv_dataframe()
            
        # Case C: Table exists, try reading it.
        # If this fails, let the exception propagate
        df = conn.execute(f"SELECT Datetime, Open, High, Low, Close, Volume FROM {table_quoted} ORDER BY Datetime").df()
        
        if not df.empty:
            df['Datetime'] = pd.to_datetime(df['Datetime'])
            df.set_index('Datetime', inplace=True)
            df.index = df.index.astype('datetime64[ns]')
            return df
        else:
            return empty_ohlcv_dataframe()
    except Exception as e:
        raise SQLReadError(f"Failed to read stock table '{table_quoted}' due to SQL error: {e}")
    finally:
        if conn:
            conn.close()

def write_master_15m_sql(conn, symbol: str, df_changed: pd.DataFrame, final_row_count: int, final_latest_timestamp: datetime):
    """
    Atomically writes ONLY changed rows to the stock-specific SQL table under transaction.
    Updates only 15m metadata fields using ON CONFLICT DO UPDATE.
    Defensively validates all inputs before opening a transaction.
    """
    # 1. df_changed must not be None
    if df_changed is None:
        raise ValueError("df_changed cannot be None.")
        
    # 2. df_changed must not be empty for write
    if df_changed.empty:
        raise ValueError("df_changed cannot be empty for a write operation.")
        
    # 3. Final master metadata validations
    if final_row_count <= 0:
        raise ValueError("final_row_count must be positive.")
    if final_latest_timestamp is None:
        raise ValueError("final_latest_timestamp cannot be None.")
        
    # 4. Required OHLCV columns must exist
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in required_cols:
        if col not in df_changed.columns:
            raise ValueError(f"Required column '{col}' missing from df_changed.")
            
    # 5. Changed rows must pass validation
    validate_15m_data(df_changed)
    
    # Ready to write. Force index name to 'Datetime'
    table_quoted = get_quoted_table_name(config.MASTER_15M_SCHEMA, symbol)
    df_changed_copy = df_changed.copy()
    df_changed_copy.index.name = 'Datetime'
    
    # Begin transaction
    conn.execute("BEGIN TRANSACTION;")
    try:
        # Create table if not exists
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {table_quoted} (
                Datetime TIMESTAMP PRIMARY KEY, 
                Open DOUBLE, 
                High DOUBLE, 
                Low DOUBLE, 
                Close DOUBLE, 
                Volume DOUBLE
            );
        """)
        
        # Upsert only changed rows
        df_reset = df_changed_copy.reset_index()
        conn.execute(f"INSERT OR REPLACE INTO {table_quoted} SELECT Datetime, Open, High, Low, Close, Volume FROM df_reset;")
        
        # Update 15m metadata using centralized helper
        update_stock_metadata_15m(conn, symbol, "SUCCESS", row_count=final_row_count, latest_timestamp=final_latest_timestamp, did_write=True)
        
        conn.execute("COMMIT;")
    except Exception as e:
        conn.execute("ROLLBACK;")
        raise e

def load_stock_data(symbol: str, timeframe: str, limit: int = None, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    Authoritative function for downstream readers (models, scanners, backtesters)
    to query stock data directly from the DuckDB SQL database.
    """
    import duckdb
    
    # Strictly validate timeframe input
    tf_normalized = str(timeframe).strip().lower()
    if tf_normalized == '15m':
        schema = config.MASTER_15M_SCHEMA
    elif tf_normalized == '4h':
        schema = config.TARGET_4H_SCHEMA
    elif tf_normalized == '1h':
        schema = config.MASTER_15M_SCHEMA
    else:
        raise ValueError("Unsupported timeframe. Allowed values are: '15m', '4h', '1h'.")
        
    table = get_quoted_table_name(schema, symbol)
    
    # Case A: Database file does not exist
    if not os.path.exists(config.SQL_DATABASE_PATH):
        return empty_ohlcv_dataframe()
        
    conn = None
    try:
        conn = duckdb.connect(config.SQL_DATABASE_PATH, read_only=True)
        # Case B: Table does not exist
        if not table_exists(conn, schema, symbol):
            return empty_ohlcv_dataframe()
            
        # Case C: Table exists, perform query. If it fails, let exception propagate to raise SQLReadError.
        query = f"SELECT Datetime, Open, High, Low, Close, Volume FROM {table}"
        conditions = []
        params = []
        if start_date:
            conditions.append("Datetime >= ?")
            params.append(pd.to_datetime(start_date))
        if end_date:
            conditions.append("Datetime <= ?")
            params.append(pd.to_datetime(end_date))
            
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
            
        if limit:
            query_limit = limit * 5 if tf_normalized == '1h' else limit
            query += " ORDER BY Datetime DESC LIMIT ?"
            params.append(query_limit)
            df = conn.execute(query, params).df()
            df = df.iloc[::-1]
        else:
            query += " ORDER BY Datetime"
            df = conn.execute(query, params).df()
            
        if df.empty:
            return empty_ohlcv_dataframe()
            
        # Clean invalid zero or negative price entries (common in old historical data glitches)
        for col in ['Open', 'High', 'Low', 'Close']:
            if col in df.columns:
                df = df[df[col] > 0]
                
        if df.empty:
            return empty_ohlcv_dataframe()
            
        # Repair any mathematically corrupted OHLC relationship candles (e.g. High < Open or Low > Open)
        if all(c in df.columns for c in ['Open', 'High', 'Low', 'Close']):
            df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
            df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
            
        if tf_normalized == '1h':
            df['Datetime'] = pd.to_datetime(df['Datetime'])
            df.set_index('Datetime', inplace=True)
            from codes.resampler import resample_session_anchored
            df = resample_session_anchored(df, 60, partial_bar_mode=config.END_OF_DAY_PARTIAL_BAR_MODE)
            if limit:
                df = df.iloc[-limit:]
        else:
            df['Datetime'] = pd.to_datetime(df['Datetime'])
            df.set_index('Datetime', inplace=True)
            
        df.index = df.index.astype('datetime64[ns]')
        return df
    except Exception as e:
        raise SQLReadError(f"Failed to query stock data for '{table}' due to SQL error: {e}")
    finally:
        if conn:
            conn.close()

# ─────────────────────────────────────────────────────────────────────────────
# 7. CORE CONVERSION WORKER
# ─────────────────────────────────────────────────────────────────────────────
def process_single_stock(symbol: str, period: str) -> dict:
    """
    Worker task: downloads raw yfinance data, standardizes column headers and time zone,
    and returns a structured dict with the raw cleaned DataFrame.
    Does NOT open database connections or read/write to DuckDB.
    """
    symbol_ns = f"{symbol}.NS"
    status = "SUCCESS"
    error_msg = ""
    df_raw = pd.DataFrame()
    
    try:
        # Fetch from yfinance
        ticker = yf.Ticker(symbol_ns)
        df_new = ticker.history(period=period, interval=config.BASE_INTERVAL)
        if df_new.empty:
            df_new = yf.download(symbol_ns, period=period, interval=config.BASE_INTERVAL, progress=False)
            
        if df_new.empty:
            raise ValueError("yfinance download returned empty DataFrame.")
            
        # Localize index timezone
        if df_new.index.tz is not None:
            df_new.index = df_new.index.tz_convert('Asia/Kolkata').tz_localize(None)
            
        # Standardize column headers
        col_mapping = {col.lower(): col for col in df_new.columns}
        for col_name in ['Open', 'High', 'Low', 'Close', 'Volume']:
            mapped = col_mapping.get(col_name.lower())
            if mapped and mapped != col_name:
                df_new.rename(columns={mapped: col_name}, inplace=True)
                
        df_new = df_new[['Open', 'High', 'Low', 'Close', 'Volume']]
        df_raw = df_new
        
    except Exception as e:
        status = "FAILED"
        error_msg = str(e)
        
    return {
        'Symbol': symbol,
        'Status': status,
        'Error': error_msg,
        'df_raw': df_raw
    }

# ─────────────────────────────────────────────────────────────────────────────
# 8. REPORTS GENERATION
# ─────────────────────────────────────────────────────────────────────────────
def generate_reports(results: list):
    """
    Compiles failed_symbols.csv and freshness_report.csv by reading SQL metadata.
    """
    import duckdb
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    
    # 1. failed_symbols.csv
    failed_path = os.path.join(config.REPORTS_DIR, "failed_symbols.csv")
    failed_rows = []
    for r in results:
        if r['Status'] == "FAILED":
            failed_rows.append({
                'Symbol': r['Symbol'],
                'Stage': '15m Fetch/SQL',
                'Error_Message': r['Error'],
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
    df_failed = pd.DataFrame(failed_rows)
    if df_failed.empty:
        df_failed = pd.DataFrame(columns=['Symbol', 'Stage', 'Error_Message', 'Timestamp'])
    df_failed.to_csv(failed_path, index=False)
    
    # 2. freshness_report.csv
    freshness_path = os.path.join(config.REPORTS_DIR, "freshness_report.csv")
    freshness_rows = []
    
    master_size = 0.0
    if os.path.exists(config.SQL_DATABASE_PATH):
        try:
            master_size = os.path.getsize(config.SQL_DATABASE_PATH) / (1024.0 * 1024.0)  # Database size in MB
        except Exception:
            pass
            
    conn = None
    metadata_map = {}
    if os.path.exists(config.SQL_DATABASE_PATH):
        try:
            conn = duckdb.connect(config.SQL_DATABASE_PATH)
            df_meta = conn.execute('SELECT symbol, latest_15m_timestamp, last_15m_update, status_15m, last_error_15m FROM system_metadata.stock_tables').df()
            for idx, row in df_meta.iterrows():
                sym = row['symbol'].upper()
                metadata_map[sym] = {
                    'latest_15m': str(row['latest_15m_timestamp']) if row['latest_15m_timestamp'] else "N/A",
                    'last_updated': str(row['last_15m_update']) if row['last_15m_update'] else "N/A",
                    'status': str(row['status_15m']) if row['status_15m'] else "SUCCESS",
                    'error': str(row['last_error_15m']) if row['last_error_15m'] else ""
                }
        except Exception as e:
            print(f"[Warning] Failed to read metadata table for reports: {e}")
        finally:
            if conn:
                conn.close()
                
    for r in results:
        symbol = r['Symbol']
        sym_meta = metadata_map.get(symbol.upper(), {})
        
        m_latest = sym_meta.get('latest_15m', r.get('Latest_15m_Time', "N/A"))
        last_up = sym_meta.get('last_updated', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        status = sym_meta.get('status', r['Status'])
        error = sym_meta.get('error', r['Error'])
        
        freshness_rows.append({
            'Symbol': symbol,
            'Master_15m_Rows': r.get('Master_15m_Rows', 0),
            'Latest_15m_Time': m_latest,
            'Last_15m_Update': last_up,
            'Status': status,
            'Error': error
        })
        
    df_freshness = pd.DataFrame(freshness_rows)
    if df_freshness.empty:
        df_freshness = pd.DataFrame(columns=['Symbol', 'Master_15m_Rows', 'Latest_15m_Time', 'Last_15m_Update', 'Status', 'Error'])
    df_freshness.to_csv(freshness_path, index=False)
    
    print(f"Reports successfully updated in: {config.REPORTS_DIR}")
    if master_size > 0:
        print(f"Total Database File Size: {round(master_size, 2)} MB")

# ─────────────────────────────────────────────────────────────────────────────
# 9. RUN CYCLE (BACKFILL)
# ─────────────────────────────────────────────────────────────────────────────
def run_cycle(symbols: list, period: str, state_tracker: dict) -> list:
    """
    Executes a single cycle of downloads in parallel and writes to SQL sequentially.
    Processes in batches of 50.
    """
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting SQL data engine cycle for {len(symbols)} symbols. Period={period}...")
    results = []
    
    initialize_database()
    
    batch_size = 50
    batches = [symbols[i:i + batch_size] for i in range(0, len(symbols), batch_size)]
    
    import duckdb
    conn = duckdb.connect(config.SQL_DATABASE_PATH)
    try:
        for b_idx, batch in enumerate(batches):
            print(f"Processing batch {b_idx + 1}/{len(batches)} ({len(batch)} symbols)...")
            batch_raw = []
            
            # Parallel raw yfinance download (no SQL connections inside threads)
            with ThreadPoolExecutor(max_workers=config.MAX_CONVERSION_WORKERS) as executor:
                futures = {executor.submit(process_single_stock, sym, period): sym for sym in batch}
                for future in tqdm(as_completed(futures), total=len(batch), desc=f"Batch {b_idx+1} Fetch"):
                    sym = futures[future]
                    try:
                        res = future.result()
                        batch_raw.append(res)
                    except Exception as e:
                        print(f"[Error] Future task crashed unexpectedly for {sym}: {e}")
                        batch_raw.append({
                            'Symbol': sym,
                            'Status': 'FAILED',
                            'Error': f"Future crashed: {e}",
                            'df_raw': pd.DataFrame()
                        })
                    
            # Controlled Database Layer: Sequential read, validate, merge, detect changes, write
            for res in batch_raw:
                sym = res['Symbol']
                status = res['Status']
                df_raw = res.get('df_raw')
                
                outcome = {
                    'Symbol': sym,
                    'Master_15m_Rows': 0,
                    'Latest_15m_Time': "N/A",
                    'Status': "SUCCESS",
                    'Error': "",
                    'Updated': False
                }
                
                if status == "FAILED":
                    outcome['Status'] = "FAILED"
                    outcome['Error'] = res['Error']
                    results.append(outcome)
                    try:
                        update_stock_metadata_15m(conn, sym, "FAILED", error_msg=res['Error'])
                    except Exception:
                        pass
                    continue
                    
                try:
                    # 1. Safely read existing data
                    df_old = read_master_15m_sql(sym)
                    
                    # 2. Clean and normalize incoming data (validation happens inside)
                    df_incoming = prepare_incoming_15m_data(df_raw, sym)
                    
                    # 3. Detect changed rows (old vs incoming)
                    df_changed = detect_data_changes(df_old, df_incoming)
                    
                    # 4. Build final expected master state
                    df_final = merge_final_master_state(df_old, df_incoming)
                    df_final.index.name = 'Datetime'
                    
                    is_updated = not df_changed.empty
                    
                    # 5. Write only if there are changes
                    if is_updated:
                        write_master_15m_sql(conn, sym, df_changed, len(df_final), df_final.index[-1])
                        outcome['Updated'] = True
                    else:
                        update_stock_metadata_15m(conn, sym, "SUCCESS", row_count=len(df_final), latest_timestamp=df_final.index[-1], did_write=False)
                        
                    if not df_final.empty:
                        outcome['Master_15m_Rows'] = len(df_final)
                        outcome['Latest_15m_Time'] = df_final.index[-1].strftime('%Y-%m-%d %H:%M:%S')
                    
                except Exception as e:
                    outcome['Status'] = "FAILED"
                    outcome['Error'] = str(e)
                    outcome['Updated'] = False
                    
                    try:
                        update_stock_metadata_15m(conn, sym, "FAILED", error_msg=str(e))
                    except Exception:
                        pass
                        
                results.append(outcome)
    finally:
        conn.close()
        
    generate_reports(results)
    
    state_tracker["last_run_time"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    save_state(state_tracker)
    
    success_count = sum(1 for r in results if r['Status'] == "SUCCESS")
    failed_count = sum(1 for r in results if r['Status'] == "FAILED")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Cycle completed. Success: {success_count}, Failed: {failed_count}")
    return results

def clean_fetched_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw fetched dataframe, standardizes column headers and converts timezone.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    col_mapping = {col.lower(): col for col in df.columns}
    standard_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for sc in standard_cols:
        if sc.lower() not in col_mapping:
            return pd.DataFrame()
    df = df.copy()
    for sc in standard_cols:
        mapped = col_mapping[sc.lower()]
        if mapped != sc:
            df.rename(columns={mapped: sc}, inplace=True)
    df = df[standard_cols]
    if df.index.tz is not None:
        df.index = df.index.tz_convert(config.TIMEZONE).tz_localize(None)
    df.index.name = 'Datetime'
    return df

def fetch_symbols_batch(symbols_list: list, period: str = "5d") -> dict:
    if not symbols_list:
        return {}
    symbol_ns_list = [f"{s}.NS" for s in symbols_list]
    try:
        df_all = yf.download(symbol_ns_list, period=period, interval=config.BASE_INTERVAL, group_by="ticker", progress=False)
        
        batch_results = {}
        if len(symbol_ns_list) == 1:
            sym = symbols_list[0]
            df_clean = clean_fetched_raw(df_all)
            if not df_clean.empty:
                batch_results[sym] = df_clean
            return batch_results
            
        for sym in symbols_list:
            sym_ns = f"{sym}.NS"
            if isinstance(df_all.columns, pd.MultiIndex):
                if sym_ns in df_all.columns.levels[0]:
                    df_sym = df_all[sym_ns].dropna(how='all')
                    df_clean = clean_fetched_raw(df_sym)
                    if not df_clean.empty:
                        batch_results[sym] = df_clean
                elif sym_ns in df_all.columns.levels[1]:
                    df_sym = df_all.xs(sym_ns, axis=1, level=1).dropna(how='all')
                    df_clean = clean_fetched_raw(df_sym)
                    if not df_clean.empty:
                        batch_results[sym] = df_clean
            else:
                if sym_ns in df_all.columns:
                    df_sym = df_all[sym_ns].dropna(how='all')
                    df_clean = clean_fetched_raw(df_sym)
                    if not df_clean.empty:
                        batch_results[sym] = df_clean
        return batch_results
    except Exception as e:
        print(f"Batch fetch failed for {symbols_list[:3]}...: {e}")
        return {}

def run_live_cycle(symbols: list, cycle_close_time: datetime, state_tracker: dict) -> dict:
    """
    Executes exactly ONE live fetch attempt for the Nifty 500 stocks.
    Checks for genuinely new closed candles, updates the SQL database tables sequentially,
    and returns a structured dictionary of cycle outcomes.
    Processes in batches of 50.
    """
    from datetime import timedelta
    import time
    import duckdb
    
    start_cycle_time = time.time()
    
    # Console Output Header
    print("=" * 60)
    print("LIVE SQL FETCH CYCLE")
    print("====================")
    print(f"Cycle Close Time       : {cycle_close_time.strftime('%H:%M:%S')}")
    print(f"Expected Candle        : {(cycle_close_time - timedelta(minutes=config.BASE_INTERVAL_MINUTES)).strftime('%H:%M')}–{cycle_close_time.strftime('%H:%M')}")
    print(f"Stocks                 : {len(symbols)}")
    print("=" * 36)
    
    initialize_database()
    conn = duckdb.connect(config.SQL_DATABASE_PATH)
    
    batch_size = 50
    batches = [symbols[i:i + batch_size] for i in range(0, len(symbols), batch_size)]
    
    updated_symbols = []
    unchanged_symbols = []
    failed_symbols = []
    results = []
    
    try:
        for b_idx, batch in enumerate(batches):
            print(f"\nLive Fetch Batch {b_idx + 1}/{len(batches)} ({len(batch)} symbols)...")
            fetched_data = fetch_symbols_batch(batch)
            
            # Controlled Database Layer: Sequential read, validate, merge, detect changes, write
            for sym in batch:
                outcome = {
                    'Symbol': sym,
                    'Master_15m_Rows': 0,
                    'Latest_15m_Time': "N/A",
                    'Status': "SUCCESS",
                    'Error': "",
                    'Updated': False
                }
                
                if sym not in fetched_data or fetched_data[sym].empty:
                    failed_symbols.append({"Symbol": sym, "Error": "Fetch returned no data or failed in this cycle."})
                    outcome['Status'] = "FAILED"
                    outcome['Error'] = "Fetch returned no data or failed in this cycle."
                    results.append(outcome)
                    try:
                        update_stock_metadata_15m(conn, sym, "FAILED", error_msg="Fetch returned no data or failed in this cycle.")
                    except Exception:
                        pass
                    continue
                    
                try:
                    df_raw = fetched_data[sym]
                    
                    # Forming candle protection
                    df_raw = df_raw[df_raw.index + pd.Timedelta(minutes=config.BASE_INTERVAL_MINUTES) <= cycle_close_time]
                    
                    if df_raw.empty:
                        raise ValueError("No closed candle data left after forming candle protection.")
                        
                    # Read existing SQL master table safely (propagates real errors)
                    df_old = read_master_15m_sql(sym)
                    
                    # Clean and normalize incoming data (validation happens inside)
                    df_incoming = prepare_incoming_15m_data(df_raw, sym)
                    
                    # Detect changed rows (old vs incoming)
                    df_changed = detect_data_changes(df_old, df_incoming)
                    
                    # Build final expected master state
                    df_final = merge_final_master_state(df_old, df_incoming)
                    df_final.index.name = 'Datetime'
                    
                    is_updated = not df_changed.empty
                    
                    if is_updated:
                        write_master_15m_sql(conn, sym, df_changed, len(df_final), df_final.index[-1])
                        updated_symbols.append(sym)
                        outcome['Updated'] = True
                    else:
                        unchanged_symbols.append(sym)
                        update_stock_metadata_15m(conn, sym, "SUCCESS", row_count=len(df_final), latest_timestamp=df_final.index[-1], did_write=False)
                        
                    if not df_final.empty:
                        outcome['Master_15m_Rows'] = len(df_final)
                        outcome['Latest_15m_Time'] = df_final.index[-1].strftime('%Y-%m-%d %H:%M:%S')
                        
                except Exception as e:
                    failed_symbols.append({"Symbol": sym, "Error": str(e)})
                    outcome['Status'] = "FAILED"
                    outcome['Error'] = str(e)
                    outcome['Updated'] = False
                    
                    try:
                        update_stock_metadata_15m(conn, sym, "FAILED", error_msg=str(e))
                    except Exception:
                        pass
                        
                results.append(outcome)
    finally:
        conn.close()
        
    generate_reports(results)
    
    state_tracker["last_run_time"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    save_state(state_tracker)
    
    print(f"\nFinal Updated Stocks  : {len(updated_symbols)}")
    print(f"Final Unchanged Stocks: {len(unchanged_symbols)}")
    print(f"Final Failed Stocks   : {len(failed_symbols)}")
    
    elapsed = time.time() - start_cycle_time
    print(f"\nLive cycle completed in {round(elapsed, 2)}s.")
    
    return {
        "updated_symbols": updated_symbols,
        "unchanged_symbols": unchanged_symbols,
        "failed_symbols": failed_symbols
    }
