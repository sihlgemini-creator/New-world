import os
import glob
import logging
import warnings
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("TradesExtractor")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
OUTPUT_CSV = r"e:\automation stocks folders\1H_fixed_1pct_backtest_trades.csv"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

def resample_to_1h(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.index.dayofweek < 5]
    df = df.between_time('09:15', '15:30')
    if df.empty:
        return df

    ohlcv = df.resample('1h', label='left', closed='left').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        volume=('volume', 'sum')
    )
    ohlcv = ohlcv.between_time('09:15', '15:30')
    ohlcv = ohlcv[ohlcv['volume'] > 0]
    ohlcv.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)
    return ohlcv

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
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
    
    df['signal'] = (
        df['cond_vol_exp'] &
        df['cond_strength'] &
        df['cond_volume_filter'] &
        df['cond_trend_filter'] &
        df['cond_volume_exp']
    )
    return df

def process_file(file_path: str) -> list:
    trades = []
    symbol = os.path.splitext(os.path.basename(file_path))[0].split('_')[0]
    
    try:
        df_1m = pd.read_parquet(file_path)
        if df_1m.empty:
            return []
            
        df_1m.columns = [c.lower() for c in df_1m.columns]
        time_col = None
        for col in ['date', 'datetime', 'time', 'timestamp']:
            if col in df_1m.columns:
                time_col = col
                break
                
        if time_col is not None:
            df_1m[time_col] = pd.to_datetime(df_1m[time_col], errors='coerce')
            df_1m.dropna(subset=[time_col], inplace=True)
            df_1m.set_index(time_col, inplace=True)
            
        df_1m.sort_index(inplace=True)
        df_1m = df_1m[~df_1m.index.duplicated(keep='last')]
        
        # Clean numeric
        for c in ['open', 'high', 'low', 'close', 'volume']:
            df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
        df_1m.dropna(subset=['open', 'high', 'low', 'close', 'volume'], inplace=True)
        
        m1_times = df_1m.index.to_numpy()
        m1_highs = df_1m['high'].to_numpy()
        m1_lows = df_1m['low'].to_numpy()
        m1_closes = df_1m['close'].to_numpy()
        
        # Resample to 1H
        df_1h = resample_to_1h(df_1m)
        if len(df_1h) < MIN_CANDLES_REQUIRED:
            return []
            
        df_ind = calculate_indicators(df_1h)
        signals = df_ind['signal'].to_numpy()
        tf_times = df_ind.index.to_numpy()
        tf_opens = df_ind['open'].to_numpy()
        
        start_dt = pd.to_datetime(START_DATE)
        
        for i in range(len(signals) - 1):
            if not signals[i]:
                continue
                
            sig_time = tf_times[i]
            entry_time = tf_times[i+1]
            entry_price = tf_opens[i+1]
            
            if pd.Timestamp(entry_time) < start_dt:
                continue
                
            idx_m1 = np.searchsorted(m1_times, entry_time)
            if idx_m1 >= len(m1_times):
                continue
                
            entry_day = pd.Timestamp(entry_time).normalize()
            exit_indices = []
            for j in range(idx_m1, len(m1_times)):
                t_val = pd.Timestamp(m1_times[j])
                if t_val.normalize() != entry_day:
                    break
                exit_indices.append(j)
                
            if not exit_indices:
                continue
                
            # Fixed 1.0% SL/TP
            sl_price = entry_price * 1.01
            tp_price = entry_price * 0.99
            
            exit_time = None
            exit_px = 0.0
            exit_reason = "EOD"
            
            for k in exit_indices:
                h = m1_highs[k]
                l = m1_lows[k]
                t = m1_times[k]
                
                hit_sl = (h >= sl_price)
                hit_tp = (l <= tp_price)
                
                if hit_sl and hit_tp:
                    exit_time = t
                    exit_px = sl_price
                    exit_reason = "SL"
                    break
                elif hit_sl:
                    exit_time = t
                    exit_px = sl_price
                    exit_reason = "SL"
                    break
                elif hit_tp:
                    exit_time = t
                    exit_px = tp_price
                    exit_reason = "TP"
                    break
                    
            if exit_time is None:
                last_k = exit_indices[-1]
                exit_time = m1_times[last_k]
                exit_px = m1_closes[last_k]
                exit_reason = "EOD"
                
            pnl_pct = (entry_price - exit_px) / entry_price * 100.0
            is_win = (pnl_pct > 0.0)
            
            trades.append({
                'Symbol': symbol,
                'Signal Time': pd.Timestamp(sig_time).strftime('%Y-%m-%d %H:%M'),
                'Entry Time': pd.Timestamp(entry_time).strftime('%Y-%m-%d %H:%M'),
                'Exit Time': pd.Timestamp(exit_time).strftime('%Y-%m-%d %H:%M'),
                'Entry Price': round(entry_price, 2),
                'Exit Price': round(exit_px, 2),
                'SL Price': round(sl_price, 2),
                'TP Price': round(tp_price, 2),
                'Exit Reason': exit_reason,
                'PnL %': round(pnl_pct, 4),
                'is_win': "WIN" if is_win else "LOSS"
            })
            
    except Exception as e:
        pass
        
    return trades

def main():
    log.info("Starting targeted 1H trade extraction...")
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files:
        log.error("No parquet files found!")
        return
        
    all_trades = []
    workers = os.cpu_count() or 4
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_file, f): f for f in parquet_files}
        for future in tqdm(as_completed(futures), total=len(parquet_files), desc="Extracting Trades"):
            res = future.result()
            if res:
                all_trades.extend(res)
                
    if all_trades:
        df = pd.DataFrame(all_trades)
        df.sort_values(by='Entry Time', ascending=False, inplace=True)
        df.to_csv(OUTPUT_CSV, index=False)
        log.info(f"Successfully extracted {len(df)} trades and saved to: {OUTPUT_CSV}")
    else:
        log.warning("No trades found.")

if __name__ == "__main__":
    main()
