import pandas as pd
import numpy as np

def merge_trades_with_hawkes():
    trades_path = "vwap trdaes itm3 option .xlsx"
    hawkes_path = "backtest_hawkes_NIFTY_2021_2026_Dashboard_LATEST.xlsx"
    output_path = "vwap trdaes itm3 option_WITH_HAWKES.xlsx"
    
    print(f"Loading Option Trades from: {trades_path}...")
    trades_df = pd.read_excel(trades_path, sheet_name="Naked_ITM3_No_Momentum")
    
    print(f"Loading Hawkes Model Output from: {hawkes_path}...")
    hawkes_df = pd.read_excel(hawkes_path, sheet_name="Backtest_Signals")
    
    # Store original row order of trades
    trades_df['_original_order'] = range(len(trades_df))
    
    # Parse trade Entry_Time as datetime
    trades_df['Entry_Time_DT'] = pd.to_datetime(trades_df['Entry_Time'])
    
    # Parse Hawkes Datetime
    hawkes_df['Datetime'] = pd.to_datetime(hawkes_df['Datetime'])
    
    # 1. Look-Ahead Bias Prevention Mapping:
    # A trade occurring at Entry_Time_DT cannot use the candle currently in progress.
    # It must use the last completed 15-minute candle.
    # Completed candle end time <= Entry_Time_DT => Candle start time (Datetime) <= Entry_Time_DT - 15 minutes.
    trades_df['Merge_Time'] = trades_df['Entry_Time_DT'] - pd.Timedelta(minutes=15)
    
    # Sort both dataframes chronologically by the merge keys (required for merge_asof)
    trades_sorted = trades_df.sort_values('Merge_Time')
    hawkes_sorted = hawkes_df.sort_values('Datetime')
    
    # Automatically identify Hawkes columns to keep (avoid duplicate date/time columns)
    # The columns to exclude from Hawkes: 'date', 'time', 'Datetime' (or equivalents)
    exclude_cols = {'date', 'time', 'datetime'}
    hawkes_cols_to_keep = [col for col in hawkes_sorted.columns if col.lower() not in exclude_cols]
    
    # Let's perform the merge_asof
    # We want to match Merge_Time (trades) with Datetime (hawkes) matching direction='backward'
    # This means hawkes.Datetime <= trades.Merge_Time.
    # We also keep 'Datetime' column in the merge to rename it to 'Hawkes_Timestamp_Used'
    hawkes_subset = hawkes_sorted[['Datetime'] + hawkes_cols_to_keep]
    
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
    
    # Restore original row order of trades
    merged_df = merged_sorted.sort_values('_original_order').drop(columns=['_original_order', 'Merge_Time', 'Entry_Time_DT'])
    
    # Reorder columns to place Hawkes_Timestamp_Used immediately after original trade columns, then the rest of Hawkes columns.
    original_trade_cols = [col for col in trades_df.columns if col not in ['_original_order', 'Entry_Time_DT', 'Merge_Time']]
    hawkes_feature_cols = [col for col in hawkes_cols_to_keep if col not in original_trade_cols]
    
    final_cols = original_trade_cols + ['Hawkes_Timestamp_Used'] + hawkes_feature_cols
    merged_df = merged_df[final_cols]
    
    # Check manual verification examples
    print("\n--- Running Verification Checks ---")
    check_times = [
        ("2021-07-28 09:40:59", "2021-07-28 09:15:00"), # 09:40:59 entry time - 15m = 09:25:59 -> matches 09:15:00 candle
        ("2021-07-28 12:05:59", "2021-07-28 11:45:00"), # 12:05:59 entry time - 15m = 11:50:59 -> matches 11:45:00 candle
    ]
    
    for entry_t, expected_hawkes_t in check_times:
        subset = merged_df[merged_df['Entry_Time'] == entry_t]
        if not subset.empty:
            actual_hawkes_t = subset.iloc[0]['Hawkes_Timestamp_Used']
            status = "PASS" if str(actual_hawkes_t) == expected_hawkes_t else "FAIL"
            print(f"Trade Entry: {entry_t} | Expected Hawkes: {expected_hawkes_t} | Actual Hawkes: {actual_hawkes_t} | Result: {status}")
        else:
            print(f"No trade found with Entry_Time: {entry_t}")
            
    # Save the output file
    print(f"Saving merged output to: {output_path}...")
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        merged_df.to_excel(writer, sheet_name="Naked_ITM3_With_Hawkes", index=False)
    print("Done! File merged successfully.")

if __name__ == "__main__":
    merge_trades_with_hawkes()
