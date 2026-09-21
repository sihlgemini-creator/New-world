"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER FOCUSED GRID OPTIMIZER
================================================================================
  Evaluates 4 hourly timeframes (1H, 2H, 3H, 4H) across a focused SL/TP grid
  using hourly candles loaded from E:\automation stocks folders\data\output_converted\1h_model.db
  - Stop Loss: 2.0% to 5.0% (increments of 0.5%)
  - Take Profit: 1.0% to 3.0% (increments of 0.25%)
================================================================================
"""

import os
import sys
import time
import logging
import warnings
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from tqdm import tqdm
from tabulate import tabulate
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent directory to path to import config/engine
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codes import config, engine

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("FocusedGrid")

DB_PATH = config.SQL_DATABASE_PATH
OUTPUT_FILE = r"e:\automation stocks folders\focused_short_backtest_results_7c.xlsx"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

TIMEFRAMES_TO_TEST = ["1H", "2H", "3H", "4H"]

_TF_RESAMPLE_RULES = {
    "1H": "1h",
    "2H": "2h",
    "3H": "3h",
    "4H": "4h"
}
_TF_MINUTES = {
    "1H": 60,
    "2H": 120,
    "3H": 180,
    "4H": 240
}

# Focused Grid Ranges
SL_VALUES = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
TP_VALUES = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]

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

def process_stock_db(symbol: str, db_path: str, start_date_str: str) -> pd.DataFrame:
    try:
        from codes import engine
        df_1h = engine.load_stock_data(symbol, '1h')
        
        if df_1h.empty: return pd.DataFrame()
            
        df_1h.columns = [c.lower() for c in df_1h.columns]
        time_col = next((c for c in ['date', 'datetime', 'time', 'timestamp'] if c in df_1h.columns), None)
        if time_col:
            if not pd.api.types.is_datetime64_any_dtype(df_1h[time_col]):
                df_1h[time_col] = pd.to_datetime(df_1h[time_col], errors='coerce')
                df_1h.dropna(subset=[time_col], inplace=True)
            df_1h.set_index(time_col, inplace=True)
            
        if not df_1h.index.is_monotonic_increasing:
            df_1h.sort_index(inplace=True)
            
        if df_1h.index.has_duplicates:
            df_1h = df_1h[~df_1h.index.duplicated(keep='last')]
            
        for c in ['open', 'high', 'low', 'close', 'volume']:
            if c in df_1h.columns and not pd.api.types.is_numeric_dtype(df_1h[c]):
                df_1h[c] = pd.to_numeric(df_1h[c], errors='coerce')
                
        cols_to_check = [c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df_1h.columns]
        if df_1h[cols_to_check].isna().any().any():
            df_1h.dropna(subset=cols_to_check, inplace=True)
            
        df_1h = df_1h[df_1h.index.dayofweek < 5].between_time("09:15", "15:29")
        if len(df_1h) < 100: return pd.DataFrame()
            
        start_dt = pd.to_datetime(start_date_str)
        m1_times = df_1h.index.to_numpy()
        m1_highs = df_1h['high'].to_numpy()
        m1_lows = df_1h['low'].to_numpy()
        m1_closes = df_1h['close'].to_numpy()
        
        all_tf_metrics = []
        
        for tf in TIMEFRAMES_TO_TEST:
            tf_mins = _TF_MINUTES[tf]
            df_tf = resample_session_anchored_c(df_1h, tf)
            if len(df_tf) < MIN_CANDLES_REQUIRED: continue
                
            df_ind = calculate_indicators(df_tf)
            signals_mask = df_ind['signal'].to_numpy()
            tf_times = df_tf.index
            tf_times_np = tf_times.to_numpy()
            tf_norm_dates_arr = tf_times.normalize().to_numpy()
            tf_opens = df_tf['open'].to_numpy()
            tf_highs = df_tf['high'].to_numpy()
            tf_lows = df_tf['low'].to_numpy()
            tf_closes = df_tf['close'].to_numpy()
            
            signal_indices = np.where(signals_mask[:-1])[0]
            if len(signal_indices) == 0: continue
                
            pnls_list = []
            reasons_list = []
            hours_list = []
            
            for i in signal_indices:
                entry_time = tf_times_np[i+1]
                entry_price = tf_opens[i+1]
                entry_idx = i + 1
                
                if entry_time < start_dt: continue
                    
                entry_date_norm_val = tf_norm_dates_arr[entry_idx]
                day_end_idx = int(np.searchsorted(tf_norm_dates_arr, entry_date_norm_val, side='right')) - 1
                
                sub_highs = tf_highs[entry_idx : day_end_idx + 1]
                sub_lows = tf_lows[entry_idx : day_end_idx + 1]
                sub_times = tf_times_np[entry_idx : day_end_idx + 1]
                sub_closes = tf_closes[entry_idx : day_end_idx + 1]
                
                sl_prices = entry_price * (1.0 + SL_ARR / 100.0)
                tp_prices = entry_price * (1.0 - TP_ARR / 100.0)
                
                sl_hits_2d = sub_highs[:, None] >= sl_prices
                tp_hits_2d = sub_lows[:, None] <= tp_prices
                any_hits_2d = sl_hits_2d | tp_hits_2d
                
                any_hit_col = np.any(any_hits_2d, axis=0)
                first_hit_idx = np.argmax(any_hits_2d, axis=0)
                first_hit_idx[~any_hit_col] = 999999
                
                exit_px = np.empty(63, dtype=np.float64)
                exit_reason_code = np.empty(63, dtype=np.int8)
                exit_times = np.empty(63, dtype='datetime64[ns]')
                
                forced_mask = (first_hit_idx == 999999)
                exit_px[forced_mask] = sub_closes[-1]
                exit_reason_code[forced_mask] = 0
                exit_times[forced_mask] = sub_times[-1]
                
                hit_indices = np.where(~forced_mask)[0]
                if len(hit_indices) > 0:
                    first_bars = first_hit_idx[~forced_mask]
                    h_hits = sl_hits_2d[first_bars, ~forced_mask]
                    l_hits = tp_hits_2d[first_bars, ~forced_mask]
                    t_bars = sub_times[first_bars]
                    
                    exit_px_hit = np.empty(len(hit_indices), dtype=np.float64)
                    exit_reason_hit = np.empty(len(hit_indices), dtype=np.int8)
                    exit_times_hit = np.empty(len(hit_indices), dtype='datetime64[ns]')
                    
                    # Only SL hit
                    only_sl_mask = h_hits & (~l_hits)
                    exit_px_hit[only_sl_mask] = sl_prices[~forced_mask][only_sl_mask]
                    exit_reason_hit[only_sl_mask] = 1
                    exit_times_hit[only_sl_mask] = t_bars[only_sl_mask]
                    
                    # Only TP hit
                    only_tp_mask = l_hits & (~h_hits)
                    exit_px_hit[only_tp_mask] = tp_prices[~forced_mask][only_tp_mask]
                    exit_reason_hit[only_tp_mask] = 2
                    exit_times_hit[only_tp_mask] = t_bars[only_tp_mask]
                    
                    # Both hit in the same bar
                    both_mask = h_hits & l_hits
                    both_indices = np.where(both_mask)[0]
                    for idx in both_indices:
                        k = hit_indices[idx]
                        first_bar = first_bars[idx]
                        t_bar = t_bars[idx]
                        
                        c_start = t_bar
                        c_end = t_bar + np.timedelta64(tf_mins, 'm')
                        m1_start = int(np.searchsorted(m1_times, c_start))
                        m1_end = int(np.searchsorted(m1_times, c_end))
                        
                        sub_m1_h = m1_highs[m1_start:m1_end]
                        sub_m1_l = m1_lows[m1_start:m1_end]
                        sub_m1_t = m1_times[m1_start:m1_end]
                        
                        sl_m1 = sub_m1_h >= sl_prices[k]
                        tp_m1 = sub_m1_l <= tp_prices[k]
                        
                        sl_idx = int(np.argmax(sl_m1)) if np.any(sl_m1) else 999999
                        tp_idx = int(np.argmax(tp_m1)) if np.any(tp_m1) else 999999
                        
                        if sl_idx < tp_idx:
                            exit_px_hit[idx] = sl_prices[k]
                            exit_times_hit[idx] = sub_m1_t[sl_idx]
                            exit_reason_hit[idx] = 1
                        elif tp_idx < sl_idx:
                            exit_px_hit[idx] = tp_prices[k]
                            exit_times_hit[idx] = sub_m1_t[tp_idx]
                            exit_reason_hit[idx] = 2
                        else:
                            exit_px_hit[idx] = entry_price
                            exit_times_hit[idx] = t_bar
                            exit_reason_hit[idx] = 3
                            
                    exit_px[~forced_mask] = exit_px_hit
                    exit_reason_code[~forced_mask] = exit_reason_hit
                    exit_times[~forced_mask] = exit_times_hit
                    
                pnl_pct = np.zeros(63, dtype=np.float64)
                pnl_pct[exit_reason_code != 3] = (entry_price - exit_px[exit_reason_code != 3]) / entry_price * 100.0
                
                duration_hrs = (exit_times - entry_time) / np.timedelta64(1, 'h')
                
                pnls_list.append(pnl_pct)
                reasons_list.append(exit_reason_code)
                hours_list.append(duration_hrs)
                
            if not pnls_list: continue
                
            pnls = np.vstack(pnls_list)
            reasons = np.vstack(reasons_list)
            hours = np.vstack(hours_list)
            
            N_valid_signals = len(pnls_list)
            total_trades = N_valid_signals
            ambig_trades = np.sum(reasons == 3, axis=0)
            valid_trades = total_trades - ambig_trades
            
            valid_mask = (reasons != 3)
            
            wins = np.sum(valid_mask & (pnls > 0), axis=0)
            losses = np.sum(valid_mask & (pnls <= 0), axis=0)
            
            gross_profit = np.sum(np.where(valid_mask & (pnls > 0), pnls, 0.0), axis=0)
            gross_loss = np.sum(np.where(valid_mask & (pnls <= 0), np.abs(pnls), 0.0), axis=0)
            net_profit = np.sum(np.where(valid_mask, pnls, 0.0), axis=0)
            holding_hours_sum = np.sum(np.where(valid_mask, hours, 0.0), axis=0)
            
            sl_hits = np.sum(valid_mask & (reasons == 1), axis=0)
            tp_hits = np.sum(valid_mask & (reasons == 2), axis=0)
            forced_exits = np.sum(valid_mask & (reasons == 0), axis=0)
            
            res_df = pd.DataFrame({
                'Timeframe': tf,
                'Config': CFG_NAMES,
                'SL %': SL_ARR,
                'TP %': TP_ARR,
                'Total Trades': total_trades,
                'Valid Trades': valid_trades,
                'Ambiguous Trades': ambig_trades,
                'Wins': wins,
                'Losses': losses,
                'Gross Profit': gross_profit,
                'Gross Loss': gross_loss,
                'Net Profit %': net_profit,
                'Holding Hours Sum': holding_hours_sum,
                'SL Hits': sl_hits,
                'TP Hits': tp_hits,
                'Forced Exits': forced_exits
            })
            all_tf_metrics.append(res_df[res_df['Valid Trades'] > 0])
            
        if all_tf_metrics:
            return pd.concat(all_tf_metrics, ignore_index=True)
            
    except Exception as e:
        log.error(f"Error processing stock {symbol}: {e}", exc_info=True)
        
    return pd.DataFrame()

def compute_metrics_aggregated(df_all_metrics: pd.DataFrame) -> pd.DataFrame:
    if df_all_metrics.empty: return pd.DataFrame()
        
    agg_funcs = {
        'SL %': 'first',
        'TP %': 'first',
        'Total Trades': 'sum',
        'Valid Trades': 'sum',
        'Ambiguous Trades': 'sum',
        'Wins': 'sum',
        'Losses': 'sum',
        'Gross Profit': 'sum',
        'Gross Loss': 'sum',
        'Net Profit %': 'sum',
        'Holding Hours Sum': 'sum',
        'SL Hits': 'sum',
        'TP Hits': 'sum',
        'Forced Exits': 'sum'
    }
    
    df_g = df_all_metrics.groupby(['Timeframe', 'Config'], as_index=False).agg(agg_funcs)
    df_g = df_g[df_g['Valid Trades'] > 0].reset_index(drop=True)
    if df_g.empty: return pd.DataFrame()
    
    valid_tr = df_g['Valid Trades']
    n_wins = df_g['Wins']
    n_losses = df_g['Losses']
    gross_p = df_g['Gross Profit']
    gross_l = df_g['Gross Loss']
    net_pnl = df_g['Net Profit %']
    holding_sum = df_g['Holding Hours Sum']
    sl_hits = df_g['SL Hits']
    tp_hits = df_g['TP Hits']
    forced_exits = df_g['Forced Exits']
    
    win_rate = (n_wins / valid_tr) * 100.0
    avg_pnl = net_pnl / valid_tr
    profit_factor = np.where(gross_l > 0, gross_p / gross_l, np.where(gross_p > 0, 99.9, 1.0))
    avg_win = np.where(n_wins > 0, gross_p / n_wins, 0.0)
    avg_loss = np.where(n_losses > 0, -gross_l / n_losses, 0.0)
    avg_holding = holding_sum / valid_tr
    
    sl_pct = (sl_hits / valid_tr) * 100.0
    tp_pct = (tp_hits / valid_tr) * 100.0
    forced_pct = (forced_exits / valid_tr) * 100.0
    
    expectancy = (win_rate / 100.0 * avg_win) + ((1.0 - win_rate / 100.0) * avg_loss)
    
    df_m = pd.DataFrame({
        'Timeframe': df_g['Timeframe'],
        'Config': df_g['Config'],
        'SL %': df_g['SL %'],
        'TP %': df_g['TP %'],
        'Total Trades': df_g['Total Trades'],
        'Valid Trades': df_g['Valid Trades'],
        'Ambiguous Trades': df_g['Ambiguous Trades'],
        'Wins': df_g['Wins'],
        'Losses': df_g['Losses'],
        'Win Rate %': win_rate.round(2),
        'Net Profit %': net_pnl.round(2),
        'Avg Return %': avg_pnl.round(4),
        'Profit Factor': profit_factor.round(2),
        'Avg Win %': avg_win.round(2),
        'Avg Loss %': avg_loss.round(2),
        'Avg Holding (Hrs)': avg_holding.round(2),
        'TP Hit %': tp_pct.round(2),
        'SL Hit %': sl_pct.round(2),
        'Forced Exit %': forced_pct.round(2),
        'Expectancy': expectancy.round(4)
    })
    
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
    log.info("  CHARTINK SHORT VOLATILITY SCANNER FOCUSED GRID OPTIMIZER (SQL DATABASE)")
    log.info(f"  Database Path  : {DB_PATH}")
    log.info(f"  Start Date     : {START_DATE}")
    log.info(f"  Timeframes     : {TIMEFRAMES_TO_TEST}")
    log.info(f"  Grid Search    : 63 Combinations per timeframe (SL 2-5%, TP 1-3%)")
    log.info("=" * 80)
    
    if not os.path.exists(DB_PATH):
        log.error(f"Database file not found: {DB_PATH}")
        return
    import duckdb
    conn = duckdb.connect(DB_PATH, read_only=True)
    tables = [r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='master_15m'").fetchall()]
    conn.close()
    
    if not tables:
        log.error(f"No tables found in database: {DB_PATH}")
        return
        
    log.info(f"Found {len(tables)} tables (stocks). Running parallel grid search...")
    all_dfs = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_stock_db, t, DB_PATH, START_DATE): t for t in tables}
        with tqdm(total=len(tables), desc="Optimizing Focused Grid", unit="table") as pbar:
            for future in as_completed(futures):
                try:
                    res_df = future.result()
                    if res_df is not None and not res_df.empty: all_dfs.append(res_df)
                except Exception as e: log.error(f"Failed to process table: {e}")
                pbar.update(1)
                
    if not all_dfs:
        log.error("No metrics calculated. Check signal presence.")
        return
    log.info("Aggregating summary metrics...")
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
        log.info("Focused Grid Optimizer Excel Workbook saved successfully!")
    except Exception as e: log.error(f"Failed to write Excel workbook: {e}")

if __name__ == "__main__":
    main()
