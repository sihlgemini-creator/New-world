import os
import sys
import time
import pandas as pd
from pathlib import Path

# Add workspace directory to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_validator.config import ValidationConfig
from data_validator.calendar import generate_expected_timestamps
from data_validator.checks import (
    check_duplicates, check_missing, check_timestamp_order,
    check_timeframe_consistency, check_ohlc_validation,
    check_volume_validation, check_nan_validation,
    check_gap_analysis, check_weekends, check_holidays
)
from data_validator.engine import load_parquet_data, validate_stock_timeframe_data, cross_compare_datasets

def benchmark():
    config = ValidationConfig()
    config.parquet_dir = PROJECT_ROOT / "data"
    config.parquet_dir_mapping = {"1m": "stock data"}
    
    t0 = time.time()
    df = load_parquet_data("LUPIN", "1m", config)
    print(f"Loaded DataFrame: {len(df):,} rows in {time.time() - t0:.2f}s")
    if df.empty:
        print("DataFrame is empty!")
        return
    
    # Standardize columns
    df.rename(columns={c: c.capitalize() for c in df.columns}, inplace=True)
    df.index.name = "Datetime"
    
    # Benchmarking each check
    checks = [
        ("Duplicates", lambda: check_duplicates(df, "LUPIN", "1m")),
        ("Timestamp Order", lambda: check_timestamp_order(df, "LUPIN", "1m")),
        ("Timeframe Consistency", lambda: check_timeframe_consistency(df, "LUPIN", "1m", config)),
        ("OHLC Validation", lambda: check_ohlc_validation(df, "LUPIN", "1m")),
        ("Volume Validation", lambda: check_volume_validation(df, "LUPIN", "1m")),
        ("NaN Validation", lambda: check_nan_validation(df, "LUPIN", "1m")),
        ("Weekends", lambda: check_weekends(df, "LUPIN", "1m", config)),
        ("Holidays", lambda: check_holidays(df, "LUPIN", "1m", config)),
    ]
    
    # Calendar generation
    t_start = time.time()
    expected_ts = generate_expected_timestamps(df.index.min(), df.index.max(), "1m", config)
    print(f"Calendar generation ({len(expected_ts):,} rows): {time.time() - t_start:.2f}s")
    
    checks.append(("Missing Candles", lambda: check_missing(df, "LUPIN", "1m", config, expected_ts)))
    checks.append(("Gap Analysis", lambda: check_gap_analysis(df, "LUPIN", "1m", config)))
    
    for name, fn in checks:
        t_start = time.time()
        try:
            res = fn()
            print(f"Check '{name}': {len(res):,} reports in {time.time() - t_start:.4f}s")
        except Exception as e:
            print(f"Check '{name}' failed: {e}")

if __name__ == "__main__":
    benchmark()
