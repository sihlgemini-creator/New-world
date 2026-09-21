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
log = logging.getLogger("Trades30mExtractor")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

def resample_to_30min(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.index.dayofweek < 5]
    df = df.between_time('09:15', '15:30')
    if df.empty:
        return df

    ohlcv = df.resample('30min', label='left', closed='left').agg(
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

def process_file(file_path: str) -> tuple:
    trades_a = [] # SL 3.5%, TP 2.0%
    trades_b = [] # SL 3.0%, TP 2.0%
    symbol = os.path.splitext(os.path.basename(file_path))[0].split('_')[0]
    
    try:
        df_1m = pd.read_parquet(file_path)
        if df_1m.empty:
            return [], []
            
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
        
        for c in ['open', 'high', 'low', 'close', 'volume']:
            df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
        df_1m.dropna(subset=['open', 'high', 'low', 'close', 'volume'], inplace=True)
        
        # Resample to 30m
        df_30m = resample_to_30min(df_1m)
        if len(df_30m) < MIN_CANDLES_REQUIRED:
            return [], []
            
        df_ind = calculate_indicators(df_30m)
        signals = df_ind['signal'].to_numpy()
        tf_times = df_ind.index.to_numpy()
        tf_opens = df_ind['open'].to_numpy()
        tf_highs = df_ind['high'].to_numpy()
        tf_lows = df_ind['low'].to_numpy()
        tf_closes = df_ind['close'].to_numpy()
        
        start_dt = pd.to_datetime(START_DATE)
        
        # We need to simulate positional trades (no EOD square-off)
        # Trades A: SL 3.5%, TP 2.0%
        # Trades B: SL 3.0%, TP 2.0%
        
        # Setup Simulation A
        last_exit_idx_a = -1
        for i in range(len(signals) - 1):
            if not signals[i] or i + 1 <= last_exit_idx_a:
                continue
                
            sig_time = tf_times[i]
            entry_time = tf_times[i+1]
            entry_price = tf_opens[i+1]
            entry_idx = i + 1
            
            if pd.Timestamp(entry_time) < start_dt:
                continue
                
            sl_price = entry_price * 1.035
            tp_price = entry_price * 0.98
            
            exit_time = None
            exit_px = 0.0
            exit_reason = "Open"
            exit_idx = len(tf_times) - 1
            
            for j in range(entry_idx, len(tf_times)):
                h = tf_highs[j]
                l = tf_lows[j]
                t = tf_times[j]
                
                hit_sl = (h >= sl_price)
                hit_tp = (l <= tp_price)
                
                if hit_sl and hit_tp:
                    exit_time = t
                    exit_px = sl_price
                    exit_reason = "SL"
                    exit_idx = j
                    break
                elif hit_sl:
                    exit_time = t
                    exit_px = sl_price
                    exit_reason = "SL"
                    exit_idx = j
                    break
                elif hit_tp:
                    exit_time = t
                    exit_px = tp_price
                    exit_reason = "TP"
                    exit_idx = j
                    break
                    
            if exit_time is None:
                exit_time = tf_times[-1]
                exit_px = tf_closes[-1]
                exit_reason = "Open/Forced Close"
                exit_idx = len(tf_times) - 1
                
            pnl_pct = (entry_price - exit_px) / entry_price * 100.0
            trades_a.append({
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
                'is_win': "WIN" if pnl_pct > 0.0 else "LOSS"
            })
            last_exit_idx_a = exit_idx
            
        # Setup Simulation B
        last_exit_idx_b = -1
        for i in range(len(signals) - 1):
            if not signals[i] or i + 1 <= last_exit_idx_b:
                continue
                
            sig_time = tf_times[i]
            entry_time = tf_times[i+1]
            entry_price = tf_opens[i+1]
            entry_idx = i + 1
            
            if pd.Timestamp(entry_time) < start_dt:
                continue
                
            sl_price = entry_price * 1.03
            tp_price = entry_price * 0.98
            
            exit_time = None
            exit_px = 0.0
            exit_reason = "Open"
            exit_idx = len(tf_times) - 1
            
            for j in range(entry_idx, len(tf_times)):
                h = tf_highs[j]
                l = tf_lows[j]
                t = tf_times[j]
                
                hit_sl = (h >= sl_price)
                hit_tp = (l <= tp_price)
                
                if hit_sl and hit_tp:
                    exit_time = t
                    exit_px = sl_price
                    exit_reason = "SL"
                    exit_idx = j
                    break
                elif hit_sl:
                    exit_time = t
                    exit_px = sl_price
                    exit_reason = "SL"
                    exit_idx = j
                    break
                elif hit_tp:
                    exit_time = t
                    exit_px = tp_price
                    exit_reason = "TP"
                    exit_idx = j
                    break
                    
            if exit_time is None:
                exit_time = tf_times[-1]
                exit_px = tf_closes[-1]
                exit_reason = "Open/Forced Close"
                exit_idx = len(tf_times) - 1
                
            pnl_pct = (entry_price - exit_px) / entry_price * 100.0
            trades_b.append({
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
                'is_win': "WIN" if pnl_pct > 0.0 else "LOSS"
            })
            last_exit_idx_b = exit_idx
            
    except Exception as e:
        pass
        
    return trades_a, trades_b

def main():
    log.info("Starting targeted 30min trades extraction...")
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files:
        log.error("No parquet files found!")
        return
        
    all_a = []
    all_b = []
    workers = os.cpu_count() or 4
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_file, f): f for f in parquet_files}
        for future in tqdm(as_completed(futures), total=len(parquet_files), desc="Extracting 30m Trades"):
            res_a, res_b = future.result()
            if res_a:
                all_a.extend(res_a)
            if res_b:
                all_b.extend(res_b)
                
    # Save Config A: SL 3.5% / TP 2.0%
    if all_a:
        df_a = pd.DataFrame(all_a)
        df_a.sort_values(by='Entry Time', ascending=False, inplace=True)
        csv_a = r"e:\automation stocks folders\30min_SL_3.5_TP_2.0_trades.csv"
        df_a.to_csv(csv_a, index=False)
        log.info(f"Saved {len(df_a)} trades for SL 3.5%/TP 2.0% to: {csv_a}")
        
    # Save Config B: SL 3.0% / TP 2.0%
    if all_b:
        df_b = pd.DataFrame(all_b)
        df_b.sort_values(by='Entry Time', ascending=False, inplace=True)
        csv_b = r"e:\automation stocks folders\30min_SL_3.0_TP_2.0_trades.csv"
        df_b.to_csv(csv_b, index=False)
        log.info(f"Saved {len(df_b)} trades for SL 3.0%/TP 2.0% to: {csv_b}")

if __name__ == "__main__":
    main()
