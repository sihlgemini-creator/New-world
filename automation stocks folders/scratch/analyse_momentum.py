"""
================================================================================
  CHARTINK SCANNER STOCKS MOMENTUM ANALYZER
================================================================================
  Runs the scanner on all 536 stock files to:
  1. Identify which stocks trigger signals most frequently.
  2. Compute average momentum metrics (1-bar, 5-bar, 20-bar returns) at signal time.
================================================================================
"""

import os
import glob
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm
from tabulate import tabulate

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("MomentumAnalyzer")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
START_DATE = "2021-01-01"

def resample_session_anchored_c(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return pd.DataFrame()
    df_filtered = df[df.index.dayofweek < 5].between_time('09:15', '15:29')
    if df_filtered.empty: return pd.DataFrame()
    ohlcv = df_filtered.resample('1h', origin='start_day', offset='15min', label='left', closed='left').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        volume=('volume', 'sum')
    )
    ohlcv = ohlcv.between_time('09:15', '15:29')
    ohlcv = ohlcv[ohlcv['volume'] > 0]
    ohlcv.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)
    return ohlcv

def calculate_momentum_and_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Scanner Indicators
    df['range'] = df['high'] - df['low']
    df['prev_7_ranges_max'] = df['range'].shift(1).rolling(7).max()
    df['cond_vol_exp'] = df['range'] > df['prev_7_ranges_max']
    df['cond_strength'] = (df['close'] < df['open']) & (df['close'] < df['close'].shift(1))
    df['cond_volume_filter'] = df['volume'].shift(1) > 10000
    df['sma20'] = df['close'].rolling(20).mean()
    df['sma40'] = df['close'].rolling(40).mean()
    df['sma60'] = df['close'].rolling(60).mean()
    df['cond_trend_filter'] = (df['sma20'] < df['sma40']) & (df['sma40'] < df['sma60'])
    df['cond_volume_exp'] = df['volume'] > df['volume'].shift(1) * 1.25
    df['signal'] = df['cond_vol_exp'] & df['cond_strength'] & df['cond_volume_filter'] & df['cond_trend_filter'] & df['cond_volume_exp']
    
    # Momentum Metrics at signal time
    # 1. Return of the signal candle itself
    df['mom_1h_pct'] = (df['close'] - df['open']) / df['open'] * 100.0
    # 2. Cumulative return of the last 5 hours (5 candles) leading up to the signal
    df['mom_5h_pct'] = (df['close'] - df['close'].shift(5)) / df['close'].shift(5) * 100.0
    # 3. Cumulative return of the last 20 hours (20 candles) leading up to the signal
    df['mom_20h_pct'] = (df['close'] - df['close'].shift(20)) / df['close'].shift(20) * 100.0
    # 4. Volatility of the signal candle (range as % of price)
    df['vol_pct'] = (df['high'] - df['low']) / df['close'] * 100.0
    
    return df[df['signal']]

def process_file(file_path: str):
    symbol = os.path.splitext(os.path.basename(file_path))[0].split('_')[0]
    try:
        df_1m = pd.read_parquet(file_path)
        if df_1m.empty: return []
        df_1m.columns = [c.lower() for c in df_1m.columns]
        time_col = next((c for c in ['date', 'datetime', 'time', 'timestamp'] if c in df_1m.columns), None)
        if time_col:
            df_1m[time_col] = pd.to_datetime(df_1m[time_col], errors='coerce')
            df_1m.dropna(subset=[time_col], inplace=True)
            df_1m.set_index(time_col, inplace=True)
        df_1m.sort_index(inplace=True)
        df_1m = df_1m[~df_1m.index.duplicated(keep='last')]
        for c in ['open', 'high', 'low', 'close', 'volume']:
            if c in df_1m.columns: df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
        df_1m.dropna(subset=['open', 'high', 'low', 'close', 'volume'], inplace=True)
        
        df_1h = resample_session_anchored_c(df_1m)
        if len(df_1h) < 61: return []
        
        df_signals = calculate_momentum_and_signals(df_1h)
        df_signals = df_signals[df_signals.index >= pd.to_datetime(START_DATE)]
        
        if df_signals.empty: return []
        
        results = []
        for t, row in df_signals.iterrows():
            results.append({
                'Symbol': symbol,
                'Time': t,
                '1H Mom %': row['mom_1h_pct'],
                '5H Mom %': row['mom_5h_pct'],
                '20H Mom %': row['mom_20h_pct'],
                'Volatility %': row['vol_pct'],
                'Volume': row['volume']
            })
        return results
    except Exception:
        return []

def main():
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    log.info(f"Found {len(parquet_files)} stock files. Analyzing momentum at signal times...")
    
    all_results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_file, f): f for f in parquet_files}
        for future in tqdm(as_completed(futures), total=len(parquet_files), desc="Analyzing"):
            res = future.result()
            if res:
                all_results.extend(res)
                
    if not all_results:
        log.warning("No scanner signals found.")
        return
        
    df_all = pd.DataFrame(all_results)
    total_signals = len(df_all)
    log.info(f"Analyzed {total_signals:,} total scanner signals.")
    
    # 1. Top triggering stocks
    df_counts = df_all['Symbol'].value_counts().reset_index()
    df_counts.columns = ['Symbol', 'Signal Count']
    df_counts['% of Total'] = df_counts['Signal Count'] / total_signals * 100.0
    
    # 2. Average momentum of all triggering stocks
    avg_mom_1h = df_all['1H Mom %'].mean()
    avg_mom_5h = df_all['5H Mom %'].mean()
    avg_mom_20h = df_all['20H Mom %'].mean()
    avg_vol = df_all['Volatility %'].mean()
    
    print("\n" + "=" * 90)
    print("  CHARTINK SCANNER STOCKS: OVERALL AVERAGE MOMENTUM AT SIGNAL TIME")
    print("=" * 90)
    print(f"  Total Signals Analyzed      : {total_signals:,}")
    print(f"  Avg Signal Bar Return (1H)  : {avg_mom_1h:.2f}%  (Bearish entry candle)")
    print(f"  Avg 5-Hour Return (5H Mom)  : {avg_mom_5h:.2f}%  (Medium-term intraday momentum)")
    print(f"  Avg 20-Hour Return (20H Mom): {avg_mom_20h:.2f}%  (Longer-term trend momentum)")
    print(f"  Avg Candle Volatility (H-L) : {avg_vol:.2f}%  (Size of expansion bar)")
    print("=" * 90)
    
    print("\n" + "=" * 90)
    print("  TOP 20 MOST FREQUENTLY TRIGGERED STOCKS")
    print("=" * 90)
    print(tabulate(df_counts.head(20), headers='keys', tablefmt='psql', showindex=False))
    print("=" * 90 + "\n")
    
    # Save statistics report
    stats_file = r"e:\automation stocks folders\scanner_stocks_momentum_report.txt"
    with open(stats_file, 'w') as f:
        f.write("CHARTINK SCANNER STOCKS MOMENTUM REPORT\n")
        f.write("=======================================\n\n")
        f.write(f"Total Signals Analyzed      : {total_signals:,}\n")
        f.write(f"Avg Signal Bar Return (1H)  : {avg_mom_1h:.4f}%\n")
        f.write(f"Avg 5-Hour Return (5H Mom)  : {avg_mom_5h:.4f}%\n")
        f.write(f"Avg 20-Hour Return (20H Mom): {avg_mom_20h:.4f}%\n")
        f.write(f"Avg Candle Volatility (H-L) : {avg_vol:.4f}%\n\n")
        f.write("TOP 50 MOST FREQUENTLY TRIGGERED STOCKS:\n")
        f.write(tabulate(df_counts.head(50), headers='keys', tablefmt='grid', showindex=False))
    log.info(f"Saved stats report to: {stats_file}")

if __name__ == "__main__":
    main()
