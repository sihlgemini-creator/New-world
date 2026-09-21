import sys
import os
from pathlib import Path
import pandas as pd

# Add parent directory to path
parent = Path(__file__).resolve().parent.parent
if str(parent) not in sys.path:
    sys.path.insert(0, str(parent))

from data_validator.config import ValidationConfig
from data_validator.engine import load_duckdb_data
from data_validator.calendar import generate_expected_timestamps

config = ValidationConfig('validation_folders_config.json')

# Load the filtered data using engine's logic (which drops weekends and holidays)
df = load_duckdb_data('RELIANCE', '5m', config)

# expected timestamps
expected = generate_expected_timestamps(df.index.min(), df.index.max(), '5m', config)
missing = expected.difference(df.index)

print("Total expected (cleaned 2021+):", len(expected))
print("Total actual (cleaned 2021+):", len(df))
print("Total missing (cleaned 2021+):", len(missing))

print("\n--- Example 1: Interday / Entire Day missing (real data gap) ---")
for m in missing:
    idx = df.index.searchsorted(m)
    if idx > 0 and idx < len(df):
        b = df.index[idx-1]
        a = df.index[idx]
        if b.date() != m.date() and a.date() != m.date():
            print(f"No data for date: {m.date()} ({m.day_name()})")
            print(f"  Before: {b}")
            print(f"  Missing: {m}")
            print(f"  After:  {a}")
            break

print("\n--- Example 2: Intraday Gap (missing candle during active market) ---")
found = False
for m in missing:
    idx = df.index.searchsorted(m)
    if idx > 0 and idx < len(df):
        b = df.index[idx-1]
        a = df.index[idx]
        if b.date() == m.date() and a.date() == m.date():
            print(f"Intraday Gap Found!")
            print(f"  Before: {b}")
            print(f"  Missing: {m}")
            print(f"  After:  {a}")
            found = True
            break
if not found:
    print("No intraday missing candle found (all gaps are entire days).")
