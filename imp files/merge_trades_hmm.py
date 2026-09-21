import pandas as pd
import numpy as np

def merge_trades_with_hmm():
    trades_path = "vwap trdaes itm3 option_WITH_HAWKES.xlsx"
    hmm_path = "nifty_15m_hmm_regimes.xlsx"
    output_path = "vwap trdaes itm3 option_WITH_HAWKES_AND_HMM.xlsx"
    
    print(f"Loading Option Trades (with Hawkes) from: {trades_path}...")
    trades_df = pd.read_excel(trades_path, sheet_name="Naked_ITM3_With_Hawkes")
    
    print(f"Loading HMM Regimes from: {hmm_path}...")
    hmm_df = pd.read_excel(hmm_path, sheet_name="Sheet1")
    
    # Store original row order
    trades_df['_original_order'] = range(len(trades_df))
    
    # Parse trade Entry_Time as datetime
    trades_df['Entry_Time_DT'] = pd.to_datetime(trades_df['Entry_Time'])
    
    # Parse HMM datetime
    hmm_df['datetime'] = pd.to_datetime(hmm_df['datetime'])
    
    # 1. Look-Ahead Bias Prevention Mapping:
    # A trade occurring at Entry_Time_DT cannot use the candle currently in progress.
    # It must use the last completed 15-minute candle.
    # Completed candle end time <= Entry_Time_DT => Candle start time (datetime) <= Entry_Time_DT - 15 minutes.
    trades_df['Merge_Time'] = trades_df['Entry_Time_DT'] - pd.Timedelta(minutes=15)
    
    # Sort both dataframes chronologically by the merge keys
    trades_sorted = trades_df.sort_values('Merge_Time')
    hmm_sorted = hmm_df.sort_values('datetime')
    
    # Automatically identify HMM columns to keep
    # The columns to exclude from HMM: 'symbol', 'open', 'high', 'low', 'close', 'datetime' (or equivalents)
    exclude_cols = {'symbol', 'open', 'high', 'low', 'close', 'datetime'}
    hmm_cols_to_keep = [col for col in hmm_sorted.columns if col.lower() not in exclude_cols]
    
    # We want to match Merge_Time (trades) with datetime (HMM) matching direction='backward'
    hmm_subset = hmm_sorted[['datetime'] + hmm_cols_to_keep]
    
    print("Performing merge_asof (look-ahead bias free)...")
    merged_sorted = pd.merge_asof(
        trades_sorted,
        hmm_subset,
        left_on='Merge_Time',
        right_on='datetime',
        direction='backward'
    )
    
    # Rename 'datetime' to 'HMM_Timestamp_Used'
    merged_sorted = merged_sorted.rename(columns={'datetime': 'HMM_Timestamp_Used'})
    
    # Restore original row order of trades
    merged_df = merged_sorted.sort_values('_original_order').drop(columns=['_original_order', 'Merge_Time', 'Entry_Time_DT'])
    
    # Reorder columns to place HMM_Timestamp_Used and HMM columns after Hawkes columns
    original_cols = list(trades_df.columns)
    original_cols.remove('_original_order')
    original_cols.remove('Entry_Time_DT')
    original_cols.remove('Merge_Time')
    
    final_cols = original_cols + ['HMM_Timestamp_Used'] + hmm_cols_to_keep
    merged_df = merged_df[final_cols]
    
    # Check manual verification examples
    print("\n--- Running Verification Checks ---")
    check_times = [
        ("2021-07-28 09:40:59", "2021-07-28 09:15:00"), 
        ("2021-07-28 12:05:59", "2021-07-28 11:45:00"), 
    ]
    
    for entry_t, expected_hmm_t in check_times:
        subset = merged_df[merged_df['Entry_Time'] == entry_t]
        if not subset.empty:
            actual_hmm_t = subset.iloc[0]['HMM_Timestamp_Used']
            status = "PASS" if str(actual_hmm_t) == expected_hmm_t else "FAIL"
            print(f"Trade Entry: {entry_t} | Expected HMM: {expected_hmm_t} | Actual HMM: {actual_hmm_t} | Result: {status}")
        else:
            print(f"No trade found with Entry_Time: {entry_t}")
            
    # Save the output file
    print(f"Saving merged output to: {output_path}...")
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        merged_df.to_excel(writer, sheet_name="Naked_ITM3_Hawkes_HMM", index=False)
    print("Done! File merged successfully.")

if __name__ == "__main__":
    merge_trades_with_hmm()
