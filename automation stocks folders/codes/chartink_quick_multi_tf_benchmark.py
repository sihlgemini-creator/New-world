"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER QUICK MULTI-TF BENCHMARK (C-ACCELERATED)
================================================================================
  Evaluates 11 intraday timeframes (5min, 10min, 15min, 20min, 30min, 45min,
  1H, 75min, 2H, 3H, 4H) on a 50-stock sample using Cython C-resampling.
================================================================================
"""

import os
import glob
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tabulate import tabulate

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("QuickBenchmark")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

TIMEFRAMES_TO_TEST = ["5min", "10min", "15min", "20min", "30min", "45min", "1H", "75min", "2H", "3H", "4H"]
_TF_RESAMPLE_RULES = {
    "5min": "5min", "10min": "10min", "15min": "15min", "20min": "20min",
    "30min": "30min", "45min": "45min", "1H": "1h", "75min": "75min",
    "2H": "2h", "3H": "3h", "4H": "4h"
}
_TF_MINUTES = {"5min": 5, "10min": 10, "15min": 15, "20min": 20, "30min": 30, "45min": 45, "1H": 60, "75min": 75, "2H": 120, "3H": 180, "4H": 240}

SL_VALUES = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
TP_VALUES = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

SL_TP_CONFIGS = []
for sl in SL_VALUES:
    for tp in TP_VALUES:
        SL_TP_CONFIGS.append({"name": f"SL {sl}% / TP {tp}%", "sl": sl, "tp": tp})

SL_ARR = np.array([c["sl"] for c in SL_TP_CONFIGS])
TP_ARR = np.array([c["tp"] for c in SL_TP_CONFIGS])
CFG_NAMES = [c["name"] for c in SL_TP_CONFIGS]

def resample_to_tf(df: pd.DataFrame, tf_str: str) -> pd.DataFrame:
    rule = _TF_RESAMPLE_RULES.get(tf_str)
    if rule is None: return pd.DataFrame()
    df = df[df.index.dayofweek < 5].between_time('09:15', '15:29')
    if df.empty: return pd.DataFrame()
    ohlcv = df.resample(rule, label='left', closed='left').agg(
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

def process_file(file_path: str) -> pd.DataFrame:
    trades = []
    symbol = os.path.splitext(os.path.basename(file_path))[0].split('_')[0]
    try:
        df_1m = pd.read_parquet(file_path)
        if df_1m.empty: return pd.DataFrame()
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
        if len(df_1m) < 100: return pd.DataFrame()
        start_dt = pd.to_datetime(START_DATE)

        m1_times = df_1m.index.to_numpy()
        m1_highs = df_1m['high'].to_numpy()
        m1_lows = df_1m['low'].to_numpy()

        for tf in TIMEFRAMES_TO_TEST:
            tf_mins = _TF_MINUTES[tf]
            df_tf = resample_to_tf(df_1m, tf)
            if len(df_tf) < MIN_CANDLES_REQUIRED: continue
            df_ind = calculate_indicators(df_tf)
            signals_mask = df_ind['signal'].to_numpy()
            tf_times = df_tf.index
            tf_norm_dates = tf_times.normalize()
            tf_opens = df_tf['open'].to_numpy()
            tf_highs = df_tf['high'].to_numpy()
            tf_lows = df_tf['low'].to_numpy()
            tf_closes = df_tf['close'].to_numpy()

            signal_indices = np.where(signals_mask[:-1])[0]
            if len(signal_indices) == 0: continue

            for i in signal_indices:
                entry_time = tf_times[i+1]
                entry_price = tf_opens[i+1]
                entry_idx = i + 1
                if entry_time < start_dt: continue
                entry_date_norm = tf_norm_dates[entry_idx]

                day_end_idx = int(np.searchsorted(tf_norm_dates, entry_date_norm, side='right')) - 1

                sub_highs = tf_highs[entry_idx : day_end_idx + 1]
                sub_lows = tf_lows[entry_idx : day_end_idx + 1]
                sub_times = tf_times[entry_idx : day_end_idx + 1]
                sub_closes = tf_closes[entry_idx : day_end_idx + 1]

                sl_prices = entry_price * (1.0 + SL_ARR / 100.0)
                tp_prices = entry_price * (1.0 - TP_ARR / 100.0)

                sl_hits_2d = sub_highs[:, None] >= sl_prices[None, :]
                tp_hits_2d = sub_lows[:, None] <= tp_prices[None, :]
                any_hits_2d = sl_hits_2d | tp_hits_2d

                for k in range(len(SL_TP_CONFIGS)):
                    hit_col = any_hits_2d[:, k]
                    if not np.any(hit_col):
                        exit_px = sub_closes[-1]
                        exit_reason = "Forced Exit"
                    else:
                        first_bar = int(np.argmax(hit_col))
                        h_hit = sl_hits_2d[first_bar, k]
                        l_hit = tp_hits_2d[first_bar, k]
                        
                        if h_hit and l_hit:
                            c_start = sub_times[first_bar]
                            c_end = c_start + pd.Timedelta(minutes=tf_mins)
                            m1_start = int(np.searchsorted(m1_times, c_start))
                            m1_end = int(np.searchsorted(m1_times, c_end))
                            
                            sub_m1_h = m1_highs[m1_start:m1_end]
                            sub_m1_l = m1_lows[m1_start:m1_end]
                            
                            sl_m1 = sub_m1_h >= sl_prices[k]
                            tp_m1 = sub_m1_l <= tp_prices[k]
                            
                            sl_idx = int(np.argmax(sl_m1)) if np.any(sl_m1) else 999999
                            tp_idx = int(np.argmax(tp_m1)) if np.any(tp_m1) else 999999
                            
                            if sl_idx < tp_idx:
                                exit_px = sl_prices[k]
                                exit_reason = "SL"
                            elif tp_idx < sl_idx:
                                exit_px = tp_prices[k]
                                exit_reason = "TP"
                            else:
                                exit_px = entry_price
                                exit_reason = "Ambiguous"
                        elif h_hit:
                            exit_px = sl_prices[k]
                            exit_reason = "SL"
                        else:
                            exit_px = tp_prices[k]
                            exit_reason = "TP"

                    pnl_pct = 0.0 if exit_reason == "Ambiguous" else (entry_price - exit_px) / entry_price * 100.0
                    trades.append({
                        'Symbol': symbol,
                        'Timeframe': tf,
                        'Config': CFG_NAMES[k],
                        'Exit Reason': exit_reason,
                        'PnL %': pnl_pct,
                        'is_win': pnl_pct > 0.0
                    })
        if trades: return pd.DataFrame(trades)
    except Exception: pass
    return pd.DataFrame()

def main():
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))[:50]
    log.info(f"Running C-accelerated 50-stock benchmark across 11 timeframes...")
    all_dfs = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_file, f): f for f in parquet_files}
        for future in as_completed(futures):
            res = future.result()
            if res is not None and not res.empty:
                all_dfs.append(res)
    if all_dfs:
        df_trades = pd.concat(all_dfs, ignore_index=True)
        metrics = []
        for (tf, config), group in df_trades.groupby(['Timeframe', 'Config']):
            valid = group[group['Exit Reason'] != 'Ambiguous']
            if len(valid) == 0: continue
            wins = valid[valid['PnL %'] > 0]
            losses = valid[valid['PnL %'] <= 0]
            win_rate = len(wins) / len(valid) * 100.0
            gross_p = wins['PnL %'].sum()
            gross_l = abs(losses['PnL %'].sum())
            pf = gross_p / gross_l if gross_l > 0 else 99.9
            metrics.append({'Timeframe': tf, 'Config': config, 'Total Trades': len(group), 'Win Rate %': win_rate, 'Net Profit %': valid['PnL %'].sum(), 'Profit Factor': pf})
        df_m = pd.DataFrame(metrics)
        tf_summary = []
        for tf_name in TIMEFRAMES_TO_TEST:
            tf_rows = df_m[df_m['Timeframe'] == tf_name]
            if tf_rows.empty: continue
            best_pf = tf_rows.sort_values('Profit Factor', ascending=False).iloc[0]
            max_acc = tf_rows.sort_values('Win Rate %', ascending=False).iloc[0]
            tf_summary.append({
                'Timeframe': tf_name,
                'Best PF': round(best_pf['Profit Factor'], 2),
                'Best Net Profit %': round(best_pf['Net Profit %'], 2),
                'Max Win Rate % (Accuracy)': round(max_acc['Win Rate %'], 2),
                'Best Config (PF)': best_pf['Config'],
                'Best Config (Max Accuracy)': max_acc['Config'],
                'Total Trades': best_pf['Total Trades']
            })
        df_tf = pd.DataFrame(tf_summary).sort_values(by=['Best PF', 'Best Net Profit %'], ascending=[False, False])
        print("\n" + "=" * 125)
        print("  50-STOCK BENCHMARK: TIMEFRAME COMPARISON RANKING")
        print("=" * 125)
        print(tabulate(df_tf, headers='keys', tablefmt='psql', showindex=False))
        print("=" * 125 + "\n")

if __name__ == "__main__":
    main()
