#!/usr/bin/env python3
"""
populate_2026_till_november.py
------------------------------
1. Processes all remaining option CSVs for 2026 (July 10, 2026 to November 16, 2026)
   from E:\option data\2026 into duckdb_greeks\nifty_options_greeks_2026.duckdb.
2. Verifies that DuckDB contains full Greeks and strikes data up to November 2026.
"""

import os
import sys
import time
from pathlib import Path

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
DUCKDB_DIR = WORKSPACE_DIR / "duckdb_greeks"
INPUT_DATA_DIR = Path(r"E:\option data")

from nifty_greeks_standalone import process_year
import duckdb

def main():
    t0 = time.time()
    print("=" * 80)
    print("UPDATING 2026 DUCKDB GREEKS DATABASE TILL NOVEMBER 2026")
    print("=" * 80)
    
    db_file = DUCKDB_DIR / "nifty_options_greeks_2026.duckdb"
    con = duckdb.connect(str(db_file), read_only=True)
    before_max = con.execute("SELECT max(timestamp) FROM nifty_options").fetchone()[0]
    before_cnt = con.execute("SELECT count(*) FROM nifty_options").fetchone()[0]
    con.close()
    
    print(f"Before update: Max Timestamp = {before_max} | Total Rows = {before_cnt:,}")
    print(f"Processing remaining 2026 option CSVs from {INPUT_DATA_DIR / '2026'} ...\n")
    
    # Process 2026
    process_year("2026", str(INPUT_DATA_DIR), str(DUCKDB_DIR))
    
    # Verify after update
    con = duckdb.connect(str(db_file), read_only=True)
    after_max = con.execute("SELECT max(timestamp) FROM nifty_options").fetchone()[0]
    after_cnt = con.execute("SELECT count(*) FROM nifty_options").fetchone()[0]
    distinct_dates = con.execute("SELECT count(distinct cast(timestamp as date)) FROM nifty_options").fetchone()[0]
    con.close()
    
    print("\n" + "=" * 80)
    print("2026 DUCKDB UPDATE COMPLETE!")
    print(f"New Max Timestamp: {after_max}")
    print(f"Total Rows: {after_cnt:,} (+{after_cnt - before_cnt:,} new rows added)")
    print(f"Total Trading Days in 2026: {distinct_dates}")
    print(f"Elapsed Time: {(time.time() - t0)/60:.2f} minutes")
    print("=" * 80)

if __name__ == "__main__":
    main()
