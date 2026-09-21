"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER MULTI-TIMEFRAME OPTIMIZER (MEMORY EFFICIENT)
================================================================================
  Evaluates 11 intraday timeframes (5min, 10min, 15min, 20min, 30min, 45min,
  1H, 75min, 2H, 3H, 4H) across 144 TP/SL combinations with per-file aggregation.
================================================================================
"""

import os
import sys
import time
import glob
import logging
import warnings
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from tqdm import tqdm
from tabulate import tabulate

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("MultiTfOptimizer")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
OUTPUT_FILE = r"e:\automation stocks folders\multi_tf_short_backtest_results.xlsx"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

TIMEFRAMES_TO_TEST = [
    "5min", "10min", "15min", "20min", "30min",
    "45min", "1H", "75min", "2H", "3H", "4H"
]

_TF_RESAMPLE_RULES = {
    "5min": "5min", "10min": "10min", "15min": "15min", "20min": "20min",
    "30min": "30min", "45min": "45min", "1H": "1h", "75min": "75min",
    "2H": "2h", "3H": "3h", "4H": "4h"
}
_TF_MINUTES = {"5min": 5, "10min": 10, "15min": 15, "20min": 20, "30min": 30, "45min": 45, "1H": 60, "75min": 75, "2H": 120, "3H": 180, "4H": 240}

SL_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
TP_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

SL_TP_CONFIGS = []
for sl in SL_VALUES:
    for tp in TP_VALUES:
        SL_TP_CONFIGS.append({"name": f"SL {sl}% / TP {tp}%", "sl": sl, "tp": tp})

SL_ARR = np.array([c["sl"] for c in SL_TP_CONFIGS])
TP_ARR = np.array([c["tp"] for c in SL_TP_CONFIGS])
CFG_NAMES = [c["name"] for c in SL_TP_CONFIGS]

def resample_session_anchored_c(df: pd.DataFrame, tf_str: str) -> pd.DataFrame:
    rule = _TF_RESAMPLE_RULES.get(tf_str)
    if rule is None or df.empty: return pd.DataFrame()
    df_filtered = df[df.index.dayofweek < 5].between_time('09:15', '15:29')
    if df_filtered.empty: return pd.DataFrame()
    
    ohlcv = df_filtered.resample(rule, origin='start_day', offset='15min', label='left', closed='left').agg(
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

def process_stock_file(file_path: str, start_date_str: str) -> pd.DataFrame:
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
            
        start_dt = pd.to_datetime(start_date_str)
        m1_times = df_1m.index.to_numpy()
        m1_highs = df_1m['high'].to_numpy()
        m1_lows = df_1m['low'].to_numpy()

        for tf in TIMEFRAMES_TO_TEST:
            tf_mins = _TF_MINUTES[tf]
            df_tf = resample_session_anchored_c(df_1m, tf)
            if len(df_tf) < MIN_CANDLES_REQUIRED: continue
                
            df_ind = calculate_indicators(df_tf)
            signals_mask = df_ind['signal'].to_numpy()
            tf_times = df_tf.index
            tf_norm_dates_arr = tf_times.normalize().to_numpy()
            tf_opens = df_tf['open'].to_numpy()
            tf_highs = df_tf['high'].to_numpy()
            tf_lows = df_tf['low'].to_numpy()
            tf_closes = df_tf['close'].to_numpy()
            
            signal_indices = np.where(signals_mask[:-1])[0]
            if len(signal_indices) == 0: continue
                
            last_exit_times = [None] * len(SL_TP_CONFIGS)
            
            for i in signal_indices:
                sig_time = tf_times[i]
                entry_time = tf_times[i+1]
                entry_price = tf_opens[i+1]
                entry_idx = i + 1
                
                if entry_time < start_dt: continue
                    
                entry_date_norm_val = tf_norm_dates_arr[entry_idx]
                day_end_idx = int(np.searchsorted(tf_norm_dates_arr, entry_date_norm_val, side='right')) - 1
                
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
                    if last_exit_times[k] is not None and entry_time <= last_exit_times[k]:
                        continue
                        
                    cfg_name = CFG_NAMES[k]
                    sl_pct = SL_ARR[k]
                    tp_pct = TP_ARR[k]
                    
                    hit_col = any_hits_2d[:, k]
                    if not np.any(hit_col):
                        exit_time = pd.Timestamp(sub_times[-1])
                        exit_px = sub_closes[-1]
                        exit_reason = "Forced Exit"
                    else:
                        first_bar = int(np.argmax(hit_col))
                        h_hit = sl_hits_2d[first_bar, k]
                        l_hit = tp_hits_2d[first_bar, k]
                        t_bar = sub_times[first_bar]
                        
                        if h_hit and l_hit:
                            c_start = t_bar
                            c_end = t_bar + pd.Timedelta(minutes=tf_mins)
                            m1_start = int(np.searchsorted(m1_times, c_start.to_datetime64()))
                            m1_end = int(np.searchsorted(m1_times, c_end.to_datetime64()))
                            
                            sub_m1_h = m1_highs[m1_start:m1_end]
                            sub_m1_l = m1_lows[m1_start:m1_end]
                            sub_m1_t = m1_times[m1_start:m1_end]
                            
                            sl_m1 = sub_m1_h >= sl_prices[k]
                            tp_m1 = sub_m1_l <= tp_prices[k]
                            
                            sl_idx = int(np.argmax(sl_m1)) if np.any(sl_m1) else 999999
                            tp_idx = int(np.argmax(tp_m1)) if np.any(tp_m1) else 999999
                            
                            if sl_idx < tp_idx:
                                exit_time = pd.Timestamp(sub_m1_t[sl_idx])
                                exit_px = sl_prices[k]
                                exit_reason = "SL"
                            elif tp_idx < sl_idx:
                                exit_time = pd.Timestamp(sub_m1_t[tp_idx])
                                exit_px = tp_prices[k]
                                exit_reason = "TP"
                            else:
                                exit_time = pd.Timestamp(t_bar)
                                exit_px = entry_price
                                exit_reason = "Ambiguous"
                        elif h_hit:
                            exit_time = pd.Timestamp(t_bar)
                            exit_px = sl_prices[k]
                            exit_reason = "SL"
                        else:
                            exit_time = pd.Timestamp(t_bar)
                            exit_px = tp_prices[k]
                            exit_reason = "TP"
                            
                    last_exit_times[k] = exit_time
                    
                    if exit_reason == "Ambiguous":
                        pnl_pct = 0.0
                        is_win = False
                    else:
                        pnl_pct = (entry_price - exit_px) / entry_price * 100.0
                        is_win = (pnl_pct > 0.0)
                        
                    duration_hrs = (pd.Timestamp(exit_time) - pd.Timestamp(entry_time)).total_seconds() / 3600.0
                    
                    trades.append({
                        'Timeframe': tf,
                        'Config': cfg_name,
                        'SL %': sl_pct,
                        'TP %': tp_pct,
                        'Exit Reason': exit_reason,
                        'PnL %': pnl_pct,
                        'Holding Hours': duration_hrs
                    })
                    
        if trades:
            # Per-file aggregation to prevent RAM overflow
            df_file_trades = pd.DataFrame(trades)
            metrics_file = []
            for (tf, config), group in df_file_trades.groupby(['Timeframe', 'Config']):
                total_t = len(group)
                ambig_t = len(group[group['Exit Reason'] == 'Ambiguous'])
                valid_g = group[group['Exit Reason'] != 'Ambiguous']
                n_valid = len(valid_g)
                if n_valid == 0: continue
                wins = valid_g[valid_g['PnL %'] > 0]
                losses = valid_g[valid_g['PnL %'] <= 0]
                gross_p = float(wins['PnL %'].sum())
                gross_l = float(abs(losses['PnL %'].sum()))
                total_pnl = float(valid_g['PnL %'].sum())
                holding_sum = float(valid_g['Holding Hours'].sum())
                sl_hits = len(valid_g[valid_g['Exit Reason'] == 'SL'])
                tp_hits = len(valid_g[valid_g['Exit Reason'] == 'TP'])
                forced_exits = len(valid_g[valid_g['Exit Reason'] == 'Forced Exit'])
                
                metrics_file.append({
                    'Timeframe': tf,
                    'Config': config,
                    'SL %': group['SL %'].iloc[0],
                    'TP %': group['TP %'].iloc[0],
                    'Total Trades': total_t,
                    'Valid Trades': n_valid,
                    'Ambiguous Trades': ambig_t,
                    'Wins': len(wins),
                    'Losses': len(losses),
                    'Gross Profit': gross_p,
                    'Gross Loss': gross_l,
                    'Net Profit %': total_pnl,
                    'Holding Hours Sum': holding_sum,
                    'SL Hits': sl_hits,
                    'TP Hits': tp_hits,
                    'Forced Exits': forced_exits
                })
            return pd.DataFrame(metrics_file)
    except Exception as e:
        pass
        
    return pd.DataFrame()

def compute_metrics_aggregated(df_all_metrics: pd.DataFrame) -> pd.DataFrame:
    metrics = []
    if df_all_metrics.empty: return pd.DataFrame()
        
    groups = df_all_metrics.groupby(['Timeframe', 'Config'])
    for (tf, config), group in groups:
        total_trades = int(group['Total Trades'].sum())
        ambiguous_trades = int(group['Ambiguous Trades'].sum())
        n_valid = int(group['Valid Trades'].sum())
        if n_valid == 0: continue
            
        n_wins = int(group['Wins'].sum())
        n_losses = int(group['Losses'].sum())
        win_rate = (n_wins / n_valid) * 100.0 if n_valid > 0 else 0.0
        
        gross_profit = float(group['Gross Profit'].sum())
        gross_loss = float(group['Gross Loss'].sum())
        net_pnl = float(group['Net Profit %'].sum())
        avg_pnl = net_pnl / n_valid if n_valid > 0 else 0.0
        
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (99.9 if gross_profit > 0 else 1.0)
        
        avg_win = (gross_profit / n_wins) if n_wins > 0 else 0.0
        avg_loss = (-gross_loss / n_losses) if n_losses > 0 else 0.0
        
        holding_sum = float(group['Holding Hours Sum'].sum())
        avg_holding = holding_sum / n_valid if n_valid > 0 else 0.0
        
        sl_hits = int(group['SL Hits'].sum())
        tp_hits = int(group['TP Hits'].sum())
        forced_exits = int(group['Forced Exits'].sum())
        
        sl_pct = (sl_hits / n_valid) * 100.0
        tp_pct = (tp_hits / n_valid) * 100.0
        forced_pct = (forced_exits / n_valid) * 100.0
        
        expectancy = (win_rate / 100.0 * avg_win) + ((1.0 - win_rate / 100.0) * avg_loss)
        
        sl_val = group['SL %'].iloc[0]
        tp_val = group['TP %'].iloc[0]
        
        metrics.append({
            'Timeframe': tf, 'Config': config, 'SL %': sl_val, 'TP %': tp_val,
            'Total Trades': total_trades, 'Valid Trades': n_valid, 'Ambiguous Trades': ambiguous_trades,
            'Wins': n_wins, 'Losses': n_losses, 'Win Rate %': round(win_rate, 2),
            'Net Profit %': round(net_pnl, 2), 'Avg Return %': round(avg_pnl, 4),
            'Profit Factor': round(profit_factor, 2), 'Avg Win %': round(avg_win, 2),
            'Avg Loss %': round(avg_loss, 2), 'Avg Holding (Hrs)': round(avg_holding, 2),
            'TP Hit %': round(tp_pct, 2), 'SL Hit %': round(sl_pct, 2), 'Forced Exit %': round(forced_pct, 2),
            'Expectancy': round(expectancy, 4)
        })
        
    df_m = pd.DataFrame(metrics)
    df_m.sort_values(by=['Profit Factor', 'Net Profit %', 'Win Rate %', 'Expectancy'], ascending=[False, False, False, False], inplace=True)
    df_m.reset_index(drop=True, inplace=True)
    return df_m

def create_excel_report(df_metrics: pd.DataFrame, output_path: str):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    accent_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    best_row_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    accent_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Segoe UI", size=10, color="1E293B")
    highlight_font = Font(name="Segoe UI", size=10, bold=True, color="15803D")
    
    align_center = Alignment(horizontal="center", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    thin_border = Border(left=Side(style='thin', color='CBD5E1'), right=Side(style='thin', color='CBD5E1'), top=Side(style='thin', color='CBD5E1'), bottom=Side(style='thin', color='CBD5E1'))
    
    ws_tf = wb.create_sheet(title="Timeframe Comparison")
    ws_tf.views.sheetView[0].showGridLines = True
    ws_tf.freeze_panes = "A2"
    ws_tf.row_dimensions[1].height = 28
    
    tf_summary = []
    for tf_name in TIMEFRAMES_TO_TEST:
        tf_rows = df_metrics[df_metrics['Timeframe'] == tf_name]
        if tf_rows.empty: continue
        best_pf_row = tf_rows.iloc[0]
        best_acc_row = tf_rows.sort_values(by='Win Rate %', ascending=False).iloc[0]
        tf_summary.append({
            'Timeframe': tf_name, 'Best Profit Factor': best_pf_row['Profit Factor'],
            'Best Net Profit %': best_pf_row['Net Profit %'], 'Best Win Rate %': best_acc_row['Win Rate %'],
            'Best Config (PF)': best_pf_row['Config'], 'Best Config (Win Rate)': best_acc_row['Config'],
            'Total Signals/Trades': best_pf_row['Total Trades'], 'Avg Holding (Hrs)': best_pf_row['Avg Holding (Hrs)'],
            'Expectancy': best_pf_row['Expectancy']
        })
        
    df_tf_sum = pd.DataFrame(tf_summary).sort_values(by=['Best Profit Factor', 'Best Net Profit %'], ascending=[False, False])
    ws_tf.append(df_tf_sum.columns.tolist())
    for idx, row in df_tf_sum.iterrows(): ws_tf.append(row.tolist())
        
    for col_idx in range(1, len(df_tf_sum.columns) + 1):
        cell = ws_tf.cell(1, col_idx); cell.fill = accent_fill; cell.font = accent_font; cell.alignment = align_center; cell.border = thin_border
        
    for row_idx in range(2, ws_tf.max_row + 1):
        ws_tf.row_dimensions[row_idx].height = 22
        is_top = (row_idx == 2)
        row_fill = best_row_fill if is_top else (alt_row_fill if row_idx % 2 == 0 else normal_row_fill)
        for col_idx in range(1, len(df_tf_sum.columns) + 1):
            cell = ws_tf.cell(row_idx, col_idx); cell.fill = row_fill; cell.font = highlight_font if is_top else data_font; cell.border = thin_border
            col_name = df_tf_sum.columns[col_idx - 1]
            if col_name in ['Timeframe', 'Best Config (PF)', 'Best Config (Win Rate)']: cell.alignment = align_center
            elif col_name in ['Best Net Profit %', 'Best Win Rate %']: cell.alignment = align_right; cell.number_format = '0.00"%"'
            elif col_name in ['Expectancy']: cell.alignment = align_right; cell.number_format = '0.0000"%"'
            elif col_name in ['Best Profit Factor', 'Avg Holding (Hrs)']: cell.alignment = align_right; cell.number_format = '0.00'
            else: cell.alignment = align_right; cell.number_format = '#,##0'
                
    for col in ws_tf.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws_tf.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 4, 14)

    ws_sum = wb.create_sheet(title="Overall Summary")
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum.freeze_panes = "A2"
    ws_sum.row_dimensions[1].height = 28
    
    summary_cols = ['Timeframe', 'Config', 'SL %', 'TP %', 'Total Trades', 'Valid Trades', 'Win Rate %', 'Net Profit %', 'Avg Return %', 'Profit Factor', 'Expectancy', 'TP Hit %', 'SL Hit %', 'Forced Exit %']
    df_sum_view = df_metrics[summary_cols]
    ws_sum.append(summary_cols)
    for idx, row in df_sum_view.iterrows(): ws_sum.append(row.tolist())
        
    for col_idx in range(1, len(summary_cols) + 1):
        cell = ws_sum.cell(1, col_idx); cell.fill = header_fill; cell.font = header_font; cell.alignment = align_center; cell.border = thin_border
        
    for row_idx in range(2, ws_sum.max_row + 1):
        ws_sum.row_dimensions[row_idx].height = 20
        is_top = (row_idx == 2)
        row_fill = best_row_fill if is_top else (alt_row_fill if row_idx % 2 == 0 else normal_row_fill)
        for col_idx in range(1, len(summary_cols) + 1):
            cell = ws_sum.cell(row_idx, col_idx); cell.fill = row_fill; cell.font = highlight_font if is_top else data_font; cell.border = thin_border
            col_name = summary_cols[col_idx - 1]
            if col_name in ['Timeframe', 'Config']: cell.alignment = align_center
            elif col_name in ['SL %', 'TP %', 'Win Rate %', 'Net Profit %', 'TP Hit %', 'SL Hit %', 'Forced Exit %']: cell.alignment = align_right; cell.number_format = '0.00"%"'
            elif col_name in ['Avg Return %', 'Expectancy']: cell.alignment = align_right; cell.number_format = '0.0000"%"'
            elif col_name in ['Profit Factor']: cell.alignment = align_right; cell.number_format = '0.00'
            else: cell.alignment = align_right; cell.number_format = '#,##0'
                
    for col in ws_sum.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws_sum.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 3, 13)

    wb.save(output_path)
    wb.close()

def main():
    log.info("=" * 80)
    log.info("  CHARTINK SHORT VOLATILITY SCANNER MULTI-TIMEFRAME OPTIMIZER (MEMORY EFFICIENT)")
    log.info(f"  Start Date     : {START_DATE}")
    log.info(f"  Timeframes     : {TIMEFRAMES_TO_TEST}")
    log.info(f"  Grid Search    : 144 Combinations per timeframe")
    log.info("=" * 80)
    
    if not os.path.exists(DATA_FOLDER): return
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files: return
        
    log.info(f"Found {len(parquet_files)} files. Running parallel multi-timeframe grid search...")
    all_dfs = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_stock_file, f, START_DATE): f for f in parquet_files}
        with tqdm(total=len(parquet_files), desc="Multi-TF Optimizing", unit="file") as pbar:
            for future in as_completed(futures):
                try:
                    res_df = future.result()
                    if res_df is not None and not res_df.empty: all_dfs.append(res_df)
                except Exception as e: log.error(f"Failed to process file: {e}")
                pbar.update(1)
                
    if not all_dfs: return
    log.info("Aggregating multi-timeframe summary metrics...")
    df_all_metrics = pd.concat(all_dfs, ignore_index=True)
    df_metrics = compute_metrics_aggregated(df_all_metrics)
    
    print("\n" + "=" * 135)
    print("  TIMEFRAME COMPARISON RANKING (SORTED BY BEST PROFIT FACTOR)")
    print("=" * 135)
    tf_summary = []
    for tf_name in TIMEFRAMES_TO_TEST:
        tf_rows = df_metrics[df_metrics['Timeframe'] == tf_name]
        if tf_rows.empty: continue
        best_pf_row = tf_rows.iloc[0]
        best_acc_row = tf_rows.sort_values(by='Win Rate %', ascending=False).iloc[0]
        tf_summary.append({
            'Timeframe': tf_name, 'Best PF': best_pf_row['Profit Factor'], 'Best Net Profit %': best_pf_row['Net Profit %'],
            'Max Win Rate %': best_acc_row['Win Rate %'], 'Best Config (PF)': best_pf_row['Config'],
            'Best Config (Max Acc)': best_acc_row['Config'], 'Total Trades': best_pf_row['Total Trades'], 'Avg Holding (Hrs)': best_pf_row['Avg Holding (Hrs)']
        })
    df_tf_sum = pd.DataFrame(tf_summary).sort_values(by=['Best PF', 'Best Net Profit %'], ascending=[False, False])
    print(tabulate(df_tf_sum, headers='keys', tablefmt='psql', showindex=False))
    print("=" * 135 + "\n")
    
    log.info(f"Saving reports to: {OUTPUT_FILE}")
    try:
        create_excel_report(df_metrics, OUTPUT_FILE)
        log.info("Multi-Timeframe Optimizer Excel Workbook saved successfully!")
    except Exception as e: log.error(f"Failed to write Excel workbook: {e}")

if __name__ == "__main__":
    main()
