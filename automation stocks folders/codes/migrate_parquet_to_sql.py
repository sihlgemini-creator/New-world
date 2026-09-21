import os
import sys
import glob
import pandas as pd
import duckdb
from datetime import datetime

# Add parent directory to path to import codes config/engine
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codes import config

def get_quoted_table_name(schema: str, symbol: str) -> str:
    clean_symbol = symbol.strip().upper().replace('"', '""')
    return f'{schema}."{clean_symbol}"'

def main():
    print("=" * 80)
    print("  PARQUET TO DUCKDB MIGRATION UTILITY")
    print("=" * 80)
    
    db_dir = os.path.dirname(config.SQL_DATABASE_PATH)
    os.makedirs(db_dir, exist_ok=True)
    print(f"Connecting to database at: {config.SQL_DATABASE_PATH}")
    
    conn = duckdb.connect(config.SQL_DATABASE_PATH)
    
    # Initialize schemas
    conn.execute("CREATE SCHEMA IF NOT EXISTS master_15m;")
    conn.execute("CREATE SCHEMA IF NOT EXISTS tf_4h;")
    conn.execute("CREATE SCHEMA IF NOT EXISTS system_metadata;")
    
    # Initialize metadata table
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
    
    # Find all 15m Parquet files in data/output_converted/15m
    source_15m_dir = os.path.join(config.BASE_DIR, "data", "output_converted", "15m")
    source_4h_dir = os.path.join(config.BASE_DIR, "data", "output_converted", "4h")
    
    parquet_pattern = os.path.join(source_15m_dir, "*_15m.parquet")
    parquet_files = glob.glob(parquet_pattern)
    symbols = [os.path.basename(f).replace("_15m.parquet", "") for f in parquet_files]
    
    if not symbols:
        print("No existing Parquet files found to migrate.")
        return
        
    print(f"Found {len(symbols)} stocks to migrate.")
    
    # Batch processing (batch size = 50)
    batch_size = 50
    batches = [symbols[i:i + batch_size] for i in range(0, len(symbols), batch_size)]
    
    total_migrated = 0
    total_failed = 0
    
    for b_idx, batch in enumerate(batches):
        print(f"\nProcessing batch {b_idx + 1}/{len(batches)} ({len(batch)} symbols)...")
        for sym in batch:
            try:
                parquet_15m_path = os.path.join(source_15m_dir, f"{sym}_15m.parquet")
                parquet_4h_path = os.path.join(source_4h_dir, f"{sym}_4h.parquet")
                
                # Quoted names
                m15_table = get_quoted_table_name("master_15m", sym)
                t4h_table = get_quoted_table_name("tf_4h", sym)
                
                df_15m = pd.read_parquet(parquet_15m_path)
                df_15m.index.name = 'Datetime'
                
                # Check for 4h parquet
                df_4h = pd.DataFrame()
                has_4h = False
                if os.path.exists(parquet_4h_path):
                    df_4h = pd.read_parquet(parquet_4h_path)
                    df_4h.index.name = 'Datetime'
                    has_4h = True
                
                # Start transaction for this stock
                conn.execute("BEGIN TRANSACTION;")
                
                # 1. Migrate 15m Table
                conn.execute(f"CREATE TABLE IF NOT EXISTS {m15_table} (Datetime TIMESTAMP PRIMARY KEY, Open DOUBLE, High DOUBLE, Low DOUBLE, Close DOUBLE, Volume DOUBLE);")
                conn.execute(f"DELETE FROM {m15_table};")
                
                # Register df_15m and insert
                df_15m_reset = df_15m.reset_index()
                conn.execute(f"INSERT INTO {m15_table} SELECT Datetime, Open, High, Low, Close, Volume FROM df_15m_reset;")
                
                # 2. Migrate 4h Table
                if has_4h:
                    conn.execute(f"CREATE TABLE IF NOT EXISTS {t4h_table} (Datetime TIMESTAMP PRIMARY KEY, Open DOUBLE, High DOUBLE, Low DOUBLE, Close DOUBLE, Volume DOUBLE);")
                    conn.execute(f"DELETE FROM {t4h_table};")
                    df_4h_reset = df_4h.reset_index()
                    conn.execute(f"INSERT INTO {t4h_table} SELECT Datetime, Open, High, Low, Close, Volume FROM df_4h_reset;")
                
                # Validate write
                db_15m = conn.execute(f"SELECT Datetime, Open, High, Low, Close, Volume FROM {m15_table} ORDER BY Datetime").df().set_index('Datetime')
                
                if len(db_15m) != len(df_15m):
                    raise ValueError(f"15m row count mismatch: Parquet has {len(df_15m)} rows, SQL table has {len(db_15m)} rows.")
                    
                df_15m.index = pd.to_datetime(df_15m.index)
                if df_15m.index.tz is not None:
                    df_15m.index = df_15m.index.tz_convert('Asia/Kolkata').tz_localize(None)
                df_15m.index = df_15m.index.astype('datetime64[ns]')
                
                db_15m.index = pd.to_datetime(db_15m.index)
                if db_15m.index.tz is not None:
                    db_15m.index = db_15m.index.tz_convert('Asia/Kolkata').tz_localize(None)
                db_15m.index = db_15m.index.astype('datetime64[ns]')
                
                if not db_15m.index.equals(df_15m.index):
                    raise ValueError("15m Datetime index mismatch.")
                    
                if not (db_15m['Close'].values == df_15m['Close'].values).all():
                    raise ValueError("15m pricing values mismatch.")
                
                if has_4h:
                    db_4h = conn.execute(f"SELECT Datetime, Open, High, Low, Close, Volume FROM {t4h_table} ORDER BY Datetime").df().set_index('Datetime')
                    if len(db_4h) != len(df_4h):
                        raise ValueError(f"4h row count mismatch: Parquet has {len(df_4h)} rows, SQL table has {len(db_4h)} rows.")
                
                # 3. Update system_metadata.stock_tables
                last_15m_up = datetime.now()
                last_4h_up = datetime.now() if has_4h else None
                m_15m_rows = len(df_15m)
                m_4h_rows = len(df_4h) if has_4h else 0
                lat_15m_ts = df_15m.index[-1]
                lat_4h_ts = df_4h.index[-1] if has_4h else None
                
                # Delete existing metadata row if exists
                conn.execute("DELETE FROM system_metadata.stock_tables WHERE symbol = ?;", [sym])
                
                # Insert new metadata row
                conn.execute("""
                INSERT INTO system_metadata.stock_tables (
                    symbol, master_15m_table, tf_4h_table, last_15m_update, last_4h_conversion,
                    "15m_row_count", "4h_row_count", latest_15m_timestamp, latest_4h_timestamp,
                    status_15m, last_error_15m, status_4h, last_error_4h
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, [
                    sym, sym, sym if has_4h else None, last_15m_up, last_4h_up,
                    m_15m_rows, m_4h_rows, lat_15m_ts, lat_4h_ts,
                    "SUCCESS", "", "SUCCESS" if has_4h else "N/A", ""
                ])
                
                conn.execute("COMMIT;")
                total_migrated += 1
                
            except Exception as e:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                print(f"[Error] Failed to migrate {sym}: {e}")
                total_failed += 1
                
    print(f"\nMigration completed. Successfully migrated: {total_migrated}, Failed: {total_failed}.")
    conn.close()

if __name__ == "__main__":
    main()
