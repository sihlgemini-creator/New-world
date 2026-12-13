#!/usr/bin/env python3
"""
run_complete_pipeline_2026.py
-----------------------------
1. Processes remaining year 2026 option CSVs into E:\strategy testing\20 min st optimization\duckdb_greeks\nifty_options_greeks_2026.duckdb.
2. Runs FVG 3-point credit spread decay simulation across ALL years 2021 to 2026.
3. Produces final multi-tab Excel workbook and consolidated CSV with all 2021-2026 trades.
"""

import time
import os
from pathlib import Path
from nifty_greeks_standalone import process_year
import process_fvg_3point_triggers

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
DUCKDB_DIR = WORKSPACE_DIR / "duckdb_greeks"
INPUT_DATA_DIR = Path(r"E:\option data")

def main():
    t0 = time.time()
    print("*" * 80)
    print("STEP 1: GENERATING NIFTY OPTIONS GREEKS FOR 2026")
    print("*" * 80)
    process_year("2026", str(INPUT_DATA_DIR), str(DUCKDB_DIR))
    print(f"\n2026 DuckDB generation finished in {(time.time() - t0)/60:.1f} mins.")

    print("\n" + "*" * 80)
    print("STEP 2: RUNNING FVG 3-POINT SPREAD DECAY BACKTEST FOR FULL 2021-2026")
    print("*" * 80)
    t1 = time.time()
    process_fvg_3point_triggers.main()
    print(f"\nFull 2021-2026 backtest completed in {(time.time() - t1):.1f}s.")
    print("*" * 80)
    print(f"PIPELINE COMPLETED IN TOTAL: {(time.time() - t0)/60:.1f} MINS")
    print("*" * 80)

if __name__ == '__main__':
    main()
