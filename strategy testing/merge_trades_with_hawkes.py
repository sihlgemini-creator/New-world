import pandas as pd
import numpy as np
import os
import time
import glob
import warnings

# Suppress harmless FutureWarning from all-NA DataFrame concatenation
warnings.filterwarnings("ignore", category=FutureWarning, message="The behavior of DataFrame concatenation with empty or all-NA entries")

def find_latest_hawkes_csv(output_dir):
    """Find the most recently modified Hawkes CSV in the output directory."""
    import glob
    candidates = glob.glob(os.path.join(output_dir, "backtest_hawkes_NIFTY_*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No backtest_hawkes_NIFTY_*.csv files found in {output_dir}")
    # Exclude temporary .tmp.csv files
    candidates = [p for p in candidates if not p.endswith(".tmp.csv")]
    return max(candidates, key=os.path.getmtime)

def merge_trades_with_hawkes():
    trades_path = r"E:\strategy testing\passive_single_entry_refined_output_20260818_182428.xlsx"
    output_path = r"E:\strategy testing\passive_trades_WITH_HAWKES.xlsx"
    
    # Auto-detect the latest Hawkes CSV by modification time
    hawkes_path = find_latest_hawkes_csv(r"E:\strategy testing")
    
    print(f"Loading Option Trades from: {trades_path}...")
    trades_df = pd.read_excel(trades_path, sheet_name="Backtest_Summary")
    
    print(f"Loading Hawkes Model Output from: {hawkes_path}...")
    hawkes_df = pd.read_csv(hawkes_path)
    
    # Store original row order of trades
    trades_df['_original_order'] = range(len(trades_df))
    
    # Identify trades with valid entry times vs NO_DATA rows
    valid_mask = trades_df['EntryTime'].notna()
    valid_trades = trades_df[valid_mask].copy()
    nodata_trades = trades_df[~valid_mask].copy()
    
    print(f"Valid trades: {len(valid_trades)}, NO_DATA trades: {len(nodata_trades)}")
    
    # Build proper Entry datetime from Date + EntryTime for valid trades
    valid_trades['Entry_Time_DT'] = pd.to_datetime(
        valid_trades['Date'].dt.strftime('%Y-%m-%d') + ' ' + valid_trades['EntryTime'].astype(str)
    )
    
    # Parse Hawkes Datetime
    hawkes_df['Datetime'] = pd.to_datetime(hawkes_df['datetime'])
    hawkes_df = hawkes_df.sort_values('Datetime')
    
    # Look-Ahead Bias Prevention Mapping:
    # A trade occurring at Entry_Time_DT uses the last completed 15-minute candle.
    # Completed candle start time <= Entry_Time_DT - 15 minutes.
    valid_trades['Merge_Time'] = valid_trades['Entry_Time_DT'] - pd.Timedelta(minutes=15)
    
    # Sort by merge key (required for merge_asof)
    trades_sorted = valid_trades.sort_values('Merge_Time')
    
    # Identify Hawkes columns to keep (avoid duplicate date/time columns)
    exclude_cols = {'date', 'time', 'datetime'}
    hawkes_cols_to_keep = [col for col in hawkes_df.columns if col.lower() not in exclude_cols]
    
    # Prepare Hawkes subset
    hawkes_subset = hawkes_df[['Datetime'] + hawkes_cols_to_keep]
    
    print("Performing merge_asof (look-ahead bias free)...")
    merged_sorted = pd.merge_asof(
        trades_sorted,
        hawkes_subset,
        left_on='Merge_Time',
        right_on='Datetime',
        direction='backward'
    )
    
    # Rename 'Datetime' to 'Hawkes_Timestamp_Used'
    merged_sorted = merged_sorted.rename(columns={'Datetime': 'Hawkes_Timestamp_Used'})
    
    # Add Hawkes_Timestamp_Used and feature columns to NO_DATA trades as NaN
    hawkes_feature_cols = [col for col in hawkes_cols_to_keep if col not in valid_trades.columns]
    for col in ['Hawkes_Timestamp_Used'] + hawkes_feature_cols:
        nodata_trades[col] = np.nan
    
    # Combine valid merged trades and NO_DATA trades
    nodata_trades = nodata_trades.reindex(columns=merged_sorted.columns)
    merged_all = pd.concat([merged_sorted, nodata_trades], ignore_index=True)
    
    # Restore original row order
    merged_df = merged_all.sort_values('_original_order').drop(columns=['_original_order', 'Merge_Time', 'Entry_Time_DT'])
    
    # Reorder columns: original trade columns first, then Hawkes timestamp, then Hawkes features
    original_trade_cols = [col for col in trades_df.columns if col not in ['_original_order']]
    final_cols = original_trade_cols + ['Hawkes_Timestamp_Used'] + hawkes_feature_cols
    merged_df = merged_df[final_cols]
    
    # Verification checks
    print("\n--- Running Verification Checks ---")
    check_rows = [
        ("2026-01-08 10:01:59", "2026-01-08 09:45:00"),
        ("2026-01-12 09:58:59", "2026-01-12 09:30:00"),
        ("2026-01-12 12:43:59", "2026-01-12 12:15:00"),
    ]
    for entry_t, expected_hawkes_t in check_rows:
        entry_time_only = entry_t.split(' ')[1]
        subset = merged_df[merged_df['EntryTime'] == entry_time_only]
        if subset.empty:
            print(f"No trade found with EntryTime: {entry_time_only}")
            continue
        actual_hawkes_t = subset.iloc[0]['Hawkes_Timestamp_Used']
        status = "PASS" if str(actual_hawkes_t) == expected_hawkes_t else "FAIL"
        print(f"Trade Entry: {entry_t} | Expected Hawkes: {expected_hawkes_t} | Actual Hawkes: {actual_hawkes_t} | Result: {status}")
    
    # Save the output file with lock-file handling
    print(f"\nSaving merged output to: {output_path}...")
    temp_path = output_path + ".tmp.xlsx"
    with pd.ExcelWriter(temp_path, engine='openpyxl') as writer:
        merged_df.to_excel(writer, sheet_name="Trades_With_Hawkes", index=False)
    
    if os.path.exists(output_path):
        success = False
        for attempt in range(5):
            try:
                os.remove(output_path)
                success = True
                break
            except PermissionError:
                print(f"[LOCK] Output file open: {output_path} (Attempt {attempt+1}/5)")
                time.sleep(2)
        
        if not success:
            fallback_path = output_path.replace(".xlsx", "_LATEST.xlsx")
            if os.path.exists(fallback_path):
                try: os.remove(fallback_path)
                except: pass
            os.rename(temp_path, fallback_path)
            print(f"[FALLBACK] Saved merged output to: {fallback_path}")
            return
    
    os.rename(temp_path, output_path)
    print("Done! File merged successfully.")

if __name__ == "__main__":
    merge_trades_with_hawkes()
