import pandas as pd
import numpy as np

def merge_3m_trades():
    trades_path = "3 min option tardes itm 3.xlsx"
    hawkes_path = "backtest_hawkes_NIFTY_2021_2026_Dashboard_LATEST.xlsx"
    hmm_path = "nifty_15m_hmm_regimes.xlsx"
    output_path = "3 min option tardes itm 3_WITH_HAWKES_AND_HMM.xlsx"
    
    print(f"Loading Option Trades from: {trades_path}...")
    trades_df = pd.read_excel(trades_path, sheet_name="ITM3_3M_TSL")
    
    print(f"Loading Hawkes Model Output from: {hawkes_path}...")
    hawkes_df = pd.read_excel(hawkes_path, sheet_name="Backtest_Signals")
    
    print(f"Loading HMM Regimes from: {hmm_path}...")
    hmm_df = pd.read_excel(hmm_path, sheet_name="Sheet1")
    
    # Store original row order of trades
    trades_df['_original_order'] = range(len(trades_df))
    
    # Parse trade Entry_Time as datetime
    trades_df['Entry_Time_DT'] = pd.to_datetime(trades_df['Entry_Time'])
    
    # Parse Hawkes and HMM datetimes
    hawkes_df['Datetime'] = pd.to_datetime(hawkes_df['Datetime'])
    hmm_df['datetime'] = pd.to_datetime(hmm_df['datetime'])
    
    # 1. Look-Ahead Bias Prevention Mapping:
    # A trade occurring at Entry_Time_DT cannot use the candle currently in progress.
    # It must use the last completed 15-minute candle.
    # Completed candle end time <= Entry_Time_DT => Candle start time (Datetime) <= Entry_Time_DT - 15 minutes.
    trades_df['Merge_Time'] = trades_df['Entry_Time_DT'] - pd.Timedelta(minutes=15)
    
    # Sort dataframes chronologically by the merge keys
    trades_sorted = trades_df.sort_values('Merge_Time')
    hawkes_sorted = hawkes_df.sort_values('Datetime')
    hmm_sorted = hmm_df.sort_values('datetime')
    
    # Define Hawkes columns to keep (exclude date/time columns)
    exclude_hawkes_cols = {'date', 'time', 'datetime'}
    hawkes_cols_to_keep = [col for col in hawkes_sorted.columns if col.lower() not in exclude_hawkes_cols]
    
    # Perform Hawkes merge
    hawkes_subset = hawkes_sorted[['Datetime'] + hawkes_cols_to_keep]
    print("Performing Hawkes merge...")
    merged_sorted = pd.merge_asof(
        trades_sorted,
        hawkes_subset,
        left_on='Merge_Time',
        right_on='Datetime',
        direction='backward'
    )
    merged_sorted = merged_sorted.rename(columns={'Datetime': 'Hawkes_Timestamp_Used'})
    
    # Define HMM columns to keep (exclude symbol/ohlc/datetime)
    exclude_hmm_cols = {'symbol', 'open', 'high', 'low', 'close', 'datetime'}
    hmm_cols_to_keep = [col for col in hmm_sorted.columns if col.lower() not in exclude_hmm_cols]
    
    # Perform HMM merge
    hmm_subset = hmm_sorted[['datetime'] + hmm_cols_to_keep]
    print("Performing HMM merge...")
    merged_sorted = pd.merge_asof(
        merged_sorted,
        hmm_subset,
        left_on='Merge_Time',
        right_on='datetime',
        direction='backward'
    )
    merged_sorted = merged_sorted.rename(columns={'datetime': 'HMM_Timestamp_Used'})
    
    # Restore original row order
    merged_df = merged_sorted.sort_values('_original_order').drop(columns=['_original_order', 'Merge_Time', 'Entry_Time_DT'])
    
    # Organize columns nicely
    original_trade_cols = [col for col in trades_df.columns if col not in ['_original_order', 'Entry_Time_DT', 'Merge_Time']]
    
    final_cols = original_trade_cols + ['Hawkes_Timestamp_Used'] + hawkes_cols_to_keep + ['HMM_Timestamp_Used'] + hmm_cols_to_keep
    merged_df = merged_df[final_cols]
    
    # Verify mapping correctness with a quick example print
    print("\n--- Verification Sample ---")
    sample_df = merged_df.dropna(subset=['Hawkes_Timestamp_Used', 'HMM_Timestamp_Used']).head(2)
    for idx, row in sample_df.iterrows():
        print(f"Trade Entry: {row['Entry_Time']} | Hawkes Timestamp: {row['Hawkes_Timestamp_Used']} | HMM Timestamp: {row['HMM_Timestamp_Used']}")
        
    print(f"Saving merged output to: {output_path}...")
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        merged_df.to_excel(writer, sheet_name="ITM3_3M_TSL_Hawkes_HMM", index=False)
    print("Done! File merged successfully.")

if __name__ == "__main__":
    merge_3m_trades()
