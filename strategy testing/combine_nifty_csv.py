import pandas as pd
import os

def combine_nifty_csv():
    f1 = r"E:\strategy testing\NSE_NIFTY, 15 (1) (1).csv"
    f2 = r"E:\strategy testing\NSE_NIFTY, 15 (2) (1).csv"
    f3 = r"E:\strategy testing\NSE_NIFTY, 15 (3) (1).csv"
    output_path = r"E:\strategy testing\NSE_NIFTY_15M_COMBINED_LATEST.csv"
    
    print("Loading all CSV files...")
    dfs = []
    for i, f in enumerate([f1, f2, f3], 1):
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip().str.lower()
        df['_source_priority'] = i  # Higher number = newer file, should win on duplicates
        print(f"  File {i}: {len(df)} rows, columns: {[c for c in df.columns if c != '_source_priority']}")
        dfs.append(df)
    
    # Combine all dataframes
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined raw rows: {len(combined)}")
    
    # Create datetime column
    combined['datetime'] = pd.to_datetime(combined['date'] + ' ' + combined['time'], format='%d-%m-%Y %H:%M')
    
    # Sort by datetime, then by source priority so the newest file's row comes LAST
    combined = combined.sort_values(['datetime', '_source_priority'])
    
    # Drop duplicates by datetime, keeping the LAST occurrence (from the most recent file)
    combined = combined.drop_duplicates(subset='datetime', keep='last')
    print(f"Rows after removing duplicates: {len(combined)}")
    
    # Drop helper columns and reorder
    combined = combined[['date', 'time', 'open', 'high', 'low', 'close']]
    
    # Save
    combined.to_csv(output_path, index=False)
    print(f"Saved combined CSV to: {output_path}")
    print(f"Date range: {combined['date'].iloc[0]} {combined['time'].iloc[0]} to {combined['date'].iloc[-1]} {combined['time'].iloc[-1]}")

if __name__ == "__main__":
    combine_nifty_csv()
