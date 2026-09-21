import sys
import os
from pathlib import Path
import pandas as pd
import duckdb
from tqdm import tqdm

# Add parent directory to path
parent = Path(__file__).resolve().parent.parent
if str(parent) not in sys.path:
    sys.path.insert(0, str(parent))

from data_validator.config import ValidationConfig
from data_validator.engine import load_duckdb_data
from data_validator.calendar import generate_expected_timestamps

print("Initializing configuration and loading symbols...")
config = ValidationConfig('validation_folders_config.json')

# Connect to database to fetch distinct symbols
conn = duckdb.connect(r'e:\automation stocks folders\new data\5m.db', read_only=True)
symbols = sorted([r[0] for r in conn.execute("SELECT DISTINCT symbol FROM ohlcv").fetchall() if r[0]])
conn.close()

print(f"Found {len(symbols)} symbols. Starting missing candle analysis...")

missing_records = []

# Process each symbol
for sym in tqdm(symbols, desc="Analyzing symbols"):
    # Load data using engine's logic (filters out weekends, holidays, and applies start_date/end_date)
    df_sym = load_duckdb_data(sym, '5m', config)
    if df_sym.empty:
        continue
        
    # Generate expected grid
    expected = generate_expected_timestamps(df_sym.index.min(), df_sym.index.max(), '5m', config)
    
    # Compute missing timestamps
    missing_ts = expected.difference(df_sym.index)
    
    # Append to records
    for ts in missing_ts:
        missing_records.append({
            "Stock": sym,
            "Missing Timestamp": ts.strftime('%Y-%m-%d %H:%M:%S')
        })

print(f"Analysis completed. Found {len(missing_records)} total missing candles.")

# Write to CSV
reports_dir = Path("market_data/reports")
reports_dir.mkdir(parents=True, exist_ok=True)
csv_path = reports_dir / "all_stocks_missing_candles_clean.csv"

print(f"Writing to CSV at {csv_path}...")
df_out = pd.DataFrame(missing_records)
df_out.to_csv(csv_path, index=False)
print("CSV report generated successfully!")
