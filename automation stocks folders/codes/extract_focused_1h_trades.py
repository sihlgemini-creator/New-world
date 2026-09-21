"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER 1H FOCUSED TRADE EXTRACTOR
================================================================================
  Extracts every single trade for the configuration:
  - Timeframe: 1-Hour (1H) resampled at 09:15
  - Stop Loss: 2.5%
  - Take Profit: 1.25%
  - Same-day Intraday Square-off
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

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("1HTradesExtractor")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
OUTPUT_FILE = r"e:\automation stocks folders\focused_1h_trades_SL2.5_TP1.25.csv"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

SL_PCT = 2.5
TP_PCT = 1.25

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
    df['signal'] = df['cond_vol_exp'] & df['cond_strength'] & df['cond_volume_filter'] & df['cond_trend_filter'] & df['cond_volume_exp']
    return df

def process_stock_file(file_path: str, start_date_str: str) -> list:
    trades = []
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
        df_1m = df_1m[df_1m.index.dayofweek < 5].between_time("09:15", "15:29")
        
        if len(df_1m) < 100: return []
            
        start_dt = pd.to_datetime(start_date_str)
        m1_times = df_1m.index.to_numpy()
        m1_highs = df_1m['high'].to_numpy()
        m1_lows = df_1m['low'].to_numpy()

        df_tf = resample_session_anchored_c(df_1m)
        if len(df_tf) < MIN_CANDLES_REQUIRED: return []
            
        df_ind = calculate_indicators(df_tf)
        signals_mask = df_ind['signal'].to_numpy()
        tf_times = df_tf.index
        tf_norm_dates_arr = tf_times.normalize().to_numpy()
        tf_opens = df_tf['open'].to_numpy()
        tf_highs = df_tf['high'].to_numpy()
        tf_lows = df_tf['low'].to_numpy()
        tf_closes = df_tf['close'].to_numpy()
        
        signal_indices = np.where(signals_mask[:-1])[0]
        if len(signal_indices) == 0: return []
            
        last_exit_time = None
        
        for i in signal_indices:
            sig_time = tf_times[i]
            entry_time = tf_times[i+1]
            entry_price = tf_opens[i+1]
            entry_idx = i + 1
            
            if entry_time < start_dt: continue
            if last_exit_time is not None and entry_time <= last_exit_time:
                continue
                
            entry_date_norm_val = tf_norm_dates_arr[entry_idx]
            day_end_idx = int(np.searchsorted(tf_norm_dates_arr, entry_date_norm_val, side='right')) - 1
            
            sub_highs = tf_highs[entry_idx : day_end_idx + 1]
            sub_lows = tf_lows[entry_idx : day_end_idx + 1]
            sub_times = tf_times[entry_idx : day_end_idx + 1]
            sub_closes = tf_closes[entry_idx : day_end_idx + 1]
            
            sl_price = entry_price * (1.0 + SL_PCT / 100.0)
            tp_price = entry_price * (1.0 - TP_PCT / 100.0)
            
            sl_hits = sub_highs >= sl_price
            tp_hits = sub_lows <= tp_price
            any_hits = sl_hits | tp_hits
            
            if not np.any(any_hits):
                exit_time = pd.Timestamp(sub_times[-1])
                exit_px = sub_closes[-1]
                exit_reason = "Forced Exit"
            else:
                first_bar = int(np.argmax(any_hits))
                h_hit = sl_hits[first_bar]
                l_hit = tp_hits[first_bar]
                t_bar = sub_times[first_bar]
                
                if h_hit and l_hit:
                    c_start = t_bar
                    c_end = t_bar + pd.Timedelta(minutes=60)
                    m1_start = int(np.searchsorted(m1_times, c_start.to_datetime64()))
                    m1_end = int(np.searchsorted(m1_times, c_end.to_datetime64()))
                    
                    sub_m1_h = m1_highs[m1_start:m1_end]
                    sub_m1_l = m1_lows[m1_start:m1_end]
                    sub_m1_t = m1_times[m1_start:m1_end]
                    
                    sl_m1 = sub_m1_h >= sl_price
                    tp_m1 = sub_m1_l <= tp_price
                    
                    sl_idx = int(np.argmax(sl_m1)) if np.any(sl_m1) else 999999
                    tp_idx = int(np.argmax(tp_m1)) if np.any(tp_m1) else 999999
                    
                    if sl_idx < tp_idx:
                        exit_time = pd.Timestamp(sub_m1_t[sl_idx])
                        exit_px = sl_price
                        exit_reason = "SL"
                    elif tp_idx < sl_idx:
                        exit_time = pd.Timestamp(sub_m1_t[tp_idx])
                        exit_px = tp_price
                        exit_reason = "TP"
                    else:
                        exit_time = pd.Timestamp(t_bar)
                        exit_px = entry_price
                        exit_reason = "Ambiguous"
                elif h_hit:
                    exit_time = pd.Timestamp(t_bar)
                    exit_px = sl_price
                    exit_reason = "SL"
                else:
                    exit_time = pd.Timestamp(t_bar)
                    exit_px = tp_price
                    exit_reason = "TP"
                    
            last_exit_time = exit_time
            
            if exit_reason == "Ambiguous":
                pnl_pct = 0.0
            else:
                pnl_pct = (entry_price - exit_px) / entry_price * 100.0
                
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
                'Result': "WIN" if pnl_pct > 0.0 else ("LOSS" if pnl_pct < 0.0 else "BE")
            })
            
    except Exception:
        pass
        
    return trades

def main():
    log.info("Starting targeted 1H focused trades extraction (SL 2.5% / TP 1.25%)...")
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files:
        log.error("No parquet files found!")
        return
        
    all_trades = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_stock_file, f, START_DATE): f for f in parquet_files}
        for future in tqdm(as_completed(futures), total=len(parquet_files), desc="Extracting Trades"):
            res = future.result()
            if res: all_trades.extend(res)
                
    if all_trades:
        df = pd.DataFrame(all_trades)
        df.sort_values(by='Entry Time', ascending=False, inplace=True)
        df.to_csv(OUTPUT_FILE, index=False)
        log.info(f"Saved {len(df):,} trades to: {OUTPUT_FILE}")
    else:
        log.warning("No trades generated.")

if __name__ == "__main__":
    main()
