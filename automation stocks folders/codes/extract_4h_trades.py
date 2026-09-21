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
log = logging.getLogger("Trades4hExtractor")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

def resample_to_4h(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.index.dayofweek < 5]
    df = df.between_time('09:15', '15:30')
    if df.empty:
        return df

    ohlcv = df.resample('4h', label='left', closed='left').agg(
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
        
        for c in ['open', 'high', 'low', 'close', 'volume']:
            df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
        df_1m.dropna(subset=['open', 'high', 'low', 'close', 'volume'], inplace=True)
        
        # Resample to 4H
        df_4h = resample_to_4h(df_1m)
        if len(df_4h) < MIN_CANDLES_REQUIRED:
            return []
            
        df_ind = calculate_indicators(df_4h)
        signals = df_ind['signal'].to_numpy()
        tf_times = df_ind.index.to_numpy()
        tf_opens = df_ind['open'].to_numpy()
        tf_highs = df_ind['high'].to_numpy()
        tf_lows = df_ind['low'].to_numpy()
        tf_closes = df_ind['close'].to_numpy()
        
        start_dt = pd.to_datetime(START_DATE)
        
        # We simulate positional trades for:
        # 1. Fixed 1.0%
        # 2. Candle High-Based 1:1
        for i in range(len(signals) - 1):
            if not signals[i]:
                continue
                
            sig_time = tf_times[i]
            entry_time = tf_times[i+1]
            entry_price = tf_opens[i+1]
            sig_high = tf_highs[i]
            entry_idx = i + 1
            
            if pd.Timestamp(entry_time) < start_dt:
                continue
                
            # ── 1. Fixed 1% SL/TP ──
            sl_price_fixed = entry_price * 1.01
            tp_price_fixed = entry_price * 0.99
            
            exit_time_fixed = None
            exit_px_fixed = 0.0
            exit_reason_fixed = "Open"
            
            for j in range(entry_idx, len(tf_times)):
                h = tf_highs[j]
                l = tf_lows[j]
                t = tf_times[j]
                
                hit_sl = (h >= sl_price_fixed)
                hit_tp = (l <= tp_price_fixed)
                
                if hit_sl and hit_tp:
                    exit_time_fixed = t
                    exit_px_fixed = sl_price_fixed
                    exit_reason_fixed = "SL"
                    break
                elif hit_sl:
                    exit_time_fixed = t
                    exit_px_fixed = sl_price_fixed
                    exit_reason_fixed = "SL"
                    break
                elif hit_tp:
                    exit_time_fixed = t
                    exit_px_fixed = tp_price_fixed
                    exit_reason_fixed = "TP"
                    break
                    
            if exit_time_fixed is None:
                exit_time_fixed = tf_times[-1]
                exit_px_fixed = tf_closes[-1]
                exit_reason_fixed = "Open/Forced Close"
                
            pnl_fixed = (entry_price - exit_px_fixed) / entry_price * 100.0
            trades.append({
                'Symbol': symbol,
                'Config': 'Fixed 1.0%',
                'Signal Time': pd.Timestamp(sig_time).strftime('%Y-%m-%d %H:%M'),
                'Entry Time': pd.Timestamp(entry_time).strftime('%Y-%m-%d %H:%M'),
                'Exit Time': pd.Timestamp(exit_time_fixed).strftime('%Y-%m-%d %H:%M'),
                'Entry Price': round(entry_price, 2),
                'Exit Price': round(exit_px_fixed, 2),
                'SL Price': round(sl_price_fixed, 2),
                'TP Price': round(tp_price_fixed, 2),
                'Exit Reason': exit_reason_fixed,
                'PnL %': round(pnl_fixed, 4),
                'is_win': "WIN" if pnl_fixed > 0.0 else "LOSS"
            })
            
            # ── 2. Candle High-Based 1:1 ──
            sl_price_ch = sig_high
            if sl_price_ch <= entry_price:
                sl_price_ch = entry_price * 1.01
            tp_price_ch = entry_price - (sl_price_ch - entry_price)
            
            exit_time_ch = None
            exit_px_ch = 0.0
            exit_reason_ch = "Open"
            
            for j in range(entry_idx, len(tf_times)):
                h = tf_highs[j]
                l = tf_lows[j]
                t = tf_times[j]
                
                hit_sl = (h >= sl_price_ch)
                hit_tp = (l <= tp_price_ch)
                
                if hit_sl and hit_tp:
                    exit_time_ch = t
                    exit_px_ch = sl_price_ch
                    exit_reason_ch = "SL"
                    break
                elif hit_sl:
                    exit_time_ch = t
                    exit_px_ch = sl_price_ch
                    exit_reason_ch = "SL"
                    break
                elif hit_tp:
                    exit_time_ch = t
                    exit_px_ch = tp_price_ch
                    exit_reason_ch = "TP"
                    break
                    
            if exit_time_ch is None:
                exit_time_ch = tf_times[-1]
                exit_px_ch = tf_closes[-1]
                exit_reason_ch = "Open/Forced Close"
                
            pnl_ch = (entry_price - exit_px_ch) / entry_price * 100.0
            trades.append({
                'Symbol': symbol,
                'Config': 'Candle High-Based 1:1',
                'Signal Time': pd.Timestamp(sig_time).strftime('%Y-%m-%d %H:%M'),
                'Entry Time': pd.Timestamp(entry_time).strftime('%Y-%m-%d %H:%M'),
                'Exit Time': pd.Timestamp(exit_time_ch).strftime('%Y-%m-%d %H:%M'),
                'Entry Price': round(entry_price, 2),
                'Exit Price': round(exit_px_ch, 2),
                'SL Price': round(sl_price_ch, 2),
                'TP Price': round(tp_price_ch, 2),
                'Exit Reason': exit_reason_ch,
                'PnL %': round(pnl_ch, 4),
                'is_win': "WIN" if pnl_ch > 0.0 else "LOSS"
            })
            
    except Exception as e:
        pass
        
    return trades

def main():
    log.info("Starting targeted 4H trades extraction...")
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files:
        log.error("No parquet files found!")
        return
        
    all_trades = []
    workers = os.cpu_count() or 4
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_file, f): f for f in parquet_files}
        for future in tqdm(as_completed(futures), total=len(parquet_files), desc="Extracting 4H Trades"):
            res = future.result()
            if res:
                all_trades.extend(res)
                
    if all_trades:
        df = pd.DataFrame(all_trades)
        df.sort_values(by='Entry Time', ascending=False, inplace=True)
        csv_path = r"e:\automation stocks folders\4H_trades_check.csv"
        df.to_csv(csv_path, index=False)
        log.info(f"Saved {len(df)} 4H trades to: {csv_path}")
    else:
        log.warning("No trades generated.")

if __name__ == "__main__":
    main()
