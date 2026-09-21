import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from codes.resampler import resample_session_anchored

base_dir = Path(r"e:\automation stocks folders\data\output_converted")
tfs = ["15m", "30m", "1h"]

# Find all stocks that have files in all 15m, 30m, and 1h directories
stocks_15m = {f.name.replace("_15m.parquet", "") for f in (base_dir / "15m").glob("*.parquet")}
stocks_30m = {f.name.replace("_30m.parquet", "") for f in (base_dir / "30m").glob("*.parquet")}
stocks_1h = {f.name.replace("_1h.parquet", "") for f in (base_dir / "1h").glob("*.parquet")}

common_stocks = sorted(list(stocks_15m.intersection(stocks_30m).intersection(stocks_1h)))
print(f"Found {len(common_stocks)} stocks present in all timeframes.")

def check_stock_integrity(symbol: str) -> dict:
    issues = []
    
    # Paths
    p15m = base_dir / "15m" / f"{symbol}_15m.parquet"
    p30m = base_dir / "30m" / f"{symbol}_30m.parquet"
    p1h = base_dir / "1h" / f"{symbol}_1h.parquet"
    
    try:
        # Load all dataframes
        df_15 = pd.read_parquet(p15m)
        df_30 = pd.read_parquet(p30m)
        df_1h = pd.read_parquet(p1h)
        
        # Standardize columns to capitalized
        for df in [df_15, df_30, df_1h]:
            df.columns = [c.capitalize() for c in df.columns]
            df.sort_index(inplace=True)
            
        # 1. Check basic mathematical OHLC rules for each file
        for tf, df in [("15m", df_15), ("30m", df_30), ("1h", df_1h)]:
            # Check duplicates
            if df.index.duplicated().any():
                issues.append(f"{tf}: Duplicate timestamps found")
            # Check sort
            if not df.index.is_monotonic_increasing:
                issues.append(f"{tf}: Timestamps not sorted")
            # Check nulls
            if df[['Open', 'High', 'Low', 'Close']].isnull().any().any():
                issues.append(f"{tf}: NaN/Null values in OHLC columns")
            # Check values <= 0
            if (df[['Open', 'High', 'Low', 'Close']] <= 0).any().any():
                issues.append(f"{tf}: Non-positive prices found")
            # Check math boundaries
            bad_high = (df['High'] < df['Open']) | (df['High'] < df['Close']) | (df['High'] < df['Low'])
            if bad_high.any():
                issues.append(f"{tf}: High is less than Open/Close/Low in {bad_high.sum()} candles")
            bad_low = (df['Low'] > df['Open']) | (df['Low'] > df['Close']) | (df['Low'] > df['High'])
            if bad_low.any():
                issues.append(f"{tf}: Low is greater than Open/Close/High in {bad_low.sum()} candles")

        # 2. Resample 15m and check mismatch with pre-converted 30m and 1h files
        # Resample to 30m
        df_30_resampled = resample_session_anchored(df_15, 30, partial_bar_mode="KEEP")
        df_30_resampled.columns = [c.capitalize() for c in df_30_resampled.columns]
        
        # Resample to 1h (60m)
        df_1h_resampled = resample_session_anchored(df_15, 60, partial_bar_mode="KEEP")
        df_1h_resampled.columns = [c.capitalize() for c in df_1h_resampled.columns]
        
        # Compare 30m
        # Align index
        common_idx_30 = df_30.index.intersection(df_30_resampled.index)
        if len(common_idx_30) == 0:
            issues.append("30m: Zero overlap in timestamps with resampled 15m")
        else:
            diff_idx = df_30.index.difference(df_30_resampled.index)
            if len(diff_idx) > 0:
                issues.append(f"30m: {len(diff_idx)} timestamps in file do not exist in resampled data")
            
            # Compare close prices on common index
            c_file = df_30.loc[common_idx_30, 'Close']
            c_res = df_30_resampled.loc[common_idx_30, 'Close']
            mismatch_mask = (c_file - c_res).abs() > 1e-5
            if mismatch_mask.any():
                issues.append(f"30m: Close price mismatch in {mismatch_mask.sum()} candles (Sample: {common_idx_30[mismatch_mask][:3].tolist()})")
                
        # Compare 1h
        common_idx_1h = df_1h.index.intersection(df_1h_resampled.index)
        if len(common_idx_1h) == 0:
            issues.append("1h: Zero overlap in timestamps with resampled 15m")
        else:
            diff_idx = df_1h.index.difference(df_1h_resampled.index)
            if len(diff_idx) > 0:
                issues.append(f"1h: {len(diff_idx)} timestamps in file do not exist in resampled data")
            
            # Compare close prices on common index
            c_file = df_1h.loc[common_idx_1h, 'Close']
            c_res = df_1h_resampled.loc[common_idx_1h, 'Close']
            mismatch_mask = (c_file - c_res).abs() > 1e-5
            if mismatch_mask.any():
                issues.append(f"1h: Close price mismatch in {mismatch_mask.sum()} candles (Sample: {common_idx_1h[mismatch_mask][:3].tolist()})")

    except Exception as e:
        issues.append(f"Process error: {e}")
        
    return {
        'Symbol': symbol,
        'Issues': issues
    }

def main():
    print("Starting data integrity checks across all common stocks...")
    results = []
    
    # We will process in parallel to check fast
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(check_stock_integrity, sym): sym for sym in common_stocks}
        for future in as_completed(futures):
            results.append(future.result())
            
    # Print summary
    stocks_with_issues = [r for r in results if len(r['Issues']) > 0]
    print(f"\n================ SUMMARY ================")
    print(f"Total stocks checked: {len(results)}")
    print(f"Stocks with issues: {len(stocks_with_issues)}")
    
    if len(stocks_with_issues) > 0:
        print("\nDetail of issues found:")
        for r in stocks_with_issues[:15]:
            print(f"\nStock: {r['Symbol']}")
            for issue in r['Issues']:
                print(f"  - {issue}")
        if len(stocks_with_issues) > 15:
            print(f"\n... and {len(stocks_with_issues) - 15} more stocks.")
    else:
        print("\nSUCCESS! No single tick/candle mismatches or mathematical discrepancies found in the data.")

if __name__ == "__main__":
    main()
