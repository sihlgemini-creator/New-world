"""
backfill_historical_data.py
========================================================================================
Loads 2021-2026 historical ETF data into database/etf_candles.db
so the live system has immediate full historical context for SuperTrend periods.
========================================================================================
"""

import os
import sqlite3
import pandas as pd
from datetime import datetime
from config import CANDLE_DB_PATH
from etf_resample_engine import init_db

print("[*] Initializing Database...", flush=True)
init_db()

# Source file from clean 2H dataset or 4H data
src_parquet = r"d:\exit time option\merged_2h_etf_2021_2026_clean.parquet"
if os.path.exists(src_parquet):
    print(f"[*] Seeding historical data from {src_parquet}...", flush=True)
    df = pd.read_parquet(src_parquet)
    
    conn = sqlite3.connect(str(CANDLE_DB_PATH))
    cursor = conn.cursor()
    
    n_records = []
    g_records = []
    
    for idx, row in df.iterrows():
        ts_str = str(row['Datetime'])
        # NIFTYBEES
        n_records.append(('NIFTYBEES', ts_str, float(row['N_Open']), float(row['N_High']), float(row['N_Low']), float(row['N_Close']), 0.0, 1))
        # GOLDBEES
        g_records.append(('GOLDBEES', ts_str, float(row['G_Open']), float(row['G_High']), float(row['G_Low']), float(row['G_Close']), 0.0, 1))
        
    cursor.executemany("""
    INSERT OR REPLACE INTO candles_4h (symbol, timestamp, open, high, low, close, volume, is_closed)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, n_records)
    
    cursor.executemany("""
    INSERT OR REPLACE INTO candles_4h (symbol, timestamp, open, high, low, close, volume, is_closed)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, g_records)
    
    conn.commit()
    conn.close()
    print(f"[+] Successfully seeded {len(n_records)} NIFTYBEES & {len(g_records)} GOLDBEES 4H candles into database!")
else:
    print("[!] Parquet source not found, checking fallback...")
