"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER 1-HOUR INTRADAY TP/SL GRID OPTIMIZER
================================================================================
  Evaluates 144 combinations of Fixed Stop Loss (0.5% to 5.0%) and
  Fixed Take Profit (0.5% to 5.0%) on 1-Hour intraday stock scanner signals.
  
  Features:
  - 100% unchanged Scanner & Signal Generation logic.
  - Strict Intraday Execution (Entries at next candle open, forced EOD exit).
  - Ambiguous candle resolution using underlying 1-minute Parquet data.
  - Comprehensive trade performance metrics & rankings.
  - Multi-worksheet Excel report with 2D comparison matrices.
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

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("Intraday1HOptimizer")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
OUTPUT_FILE = r"e:\automation stocks folders\short_backtest_results.xlsx"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

# Restricted strictly to 1-Hour timeframe as per requirements
TIMEFRAMES_TO_TEST = ["1H"]

# 12 SL levels x 12 TP levels = 144 Combinations
SL_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
TP_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

SL_TP_CONFIGS = {}
for sl in SL_VALUES:
    for tp in TP_VALUES:
        name = f"SL {sl}% / TP {tp}%"
        SL_TP_CONFIGS[name] = {"sl": sl, "tp": tp}

# Resampling rules
_TF_RESAMPLE_RULES = {
    "1H": "1h",
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def resample_to_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resamples raw 1-minute data to the target timeframe (TradingView compatible)."""
    rule = _TF_RESAMPLE_RULES.get(timeframe)
    if rule is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
        
    df = df[df.index.dayofweek < 5]
    df = df.between_time('09:15', '15:30')
    if df.empty:
        return df

    ohlcv = df.resample(rule, label='left', closed='left').agg(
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
    """Computes short volatility conditions (vectorized, 100% UNCHANGED)."""
    df = df.copy()
    
    # 1. Range (H-L)
    df['range'] = df['high'] - df['low']
    
    # 2. Volatility Expansion
    df['prev_7_ranges_max'] = df['range'].shift(1).rolling(7).max()
    df['cond_vol_exp'] = df['range'] > df['prev_7_ranges_max']
    
    # 3. Strength: Close < Open AND Close < Previous Close
    df['cond_strength'] = (df['close'] < df['open']) & (df['close'] < df['close'].shift(1))
    
    # 4. Volume Filter: Previous Volume > 10,000
    df['cond_volume_filter'] = df['volume'].shift(1) > 10000
    
    # 5. Trend Filter: SMA20 < SMA40 < SMA60 (Bearish alignment)
    df['sma20'] = df['close'].rolling(20).mean()
    df['sma40'] = df['close'].rolling(40).mean()
    df['sma60'] = df['close'].rolling(60).mean()
    df['cond_trend_filter'] = (df['sma20'] < df['sma40']) & (df['sma40'] < df['sma60'])
    
    # 6. Volume Expansion: Current Volume > Previous Volume * 1.25
    df['cond_volume_exp'] = df['volume'] > df['volume'].shift(1) * 1.25
    
    # Master Short Signal
    df['signal'] = (
        df['cond_vol_exp'] &
        df['cond_strength'] &
        df['cond_volume_filter'] &
        df['cond_trend_filter'] &
        df['cond_volume_exp']
    )
    
    return df

# ─────────────────────────────────────────────────────────────────────────────
# SINGLE STOCK PROCESSOR
# ─────────────────────────────────────────────────────────────────────────────
def process_stock_file(file_path: str, start_date_str: str) -> pd.DataFrame:
    """
    Loads one stock file, generates signals on 1H timeframe,
    and runs intraday TP/SL grid optimization with 1-min ambiguity resolution.
    """
    trades = []
    symbol = os.path.splitext(os.path.basename(file_path))[0].split('_')[0]
    
    try:
        df_1m = pd.read_parquet(file_path)
        if df_1m.empty:
            return pd.DataFrame()
            
        df_1m.columns = [c.lower() for c in df_1m.columns]
        
        # Standardize date column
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
        cols_to_numeric = ['open', 'high', 'low', 'close', 'volume']
        for c in cols_to_numeric:
            if c in df_1m.columns:
                df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
        df_1m.dropna(subset=cols_to_numeric, inplace=True)
        
        if len(df_1m) < 100:
            return pd.DataFrame()
            
        start_dt = pd.to_datetime(start_date_str)
        
        df_tf = resample_to_timeframe(df_1m, "1H")
        if len(df_tf) < MIN_CANDLES_REQUIRED:
            return pd.DataFrame()
            
        df_ind = calculate_indicators(df_tf)
        
        signals_mask = df_ind['signal'].to_numpy()
        tf_times = df_tf.index
        tf_opens = df_tf['open'].to_numpy()
        tf_highs = df_tf['high'].to_numpy()
        tf_lows = df_tf['low'].to_numpy()
        tf_closes = df_tf['close'].to_numpy()
        tf_dates = tf_times.date
        
        signal_indices = [i for i in range(len(signals_mask) - 1) if signals_mask[i]]
        if not signal_indices:
            return pd.DataFrame()
            
        # Iterate over all 144 configurations
        for cfg_name, cfg in SL_TP_CONFIGS.items():
            sl_pct = cfg["sl"]
            tp_pct = cfg["tp"]
            
            last_exit_time = None
            
            for i in signal_indices:
                sig_time = tf_times[i]
                entry_time = tf_times[i+1]
                entry_price = tf_opens[i+1]
                entry_idx = i + 1
                
                if entry_time < start_dt:
                    continue
                    
                # No Pyramiding: skip signal if previous trade for this config is still open
                if last_exit_time is not None and entry_time <= last_exit_time:
                    continue
                    
                entry_date = tf_dates[entry_idx]
                
                sl_price = entry_price * (1.0 + sl_pct / 100.0)
                tp_price = entry_price * (1.0 - tp_pct / 100.0)
                
                exit_time = None
                exit_px = 0.0
                exit_reason = None
                
                # Intra-day loop: only evaluate candles of the SAME trading day
                j = entry_idx
                while j < len(tf_times) and tf_dates[j] == entry_date:
                    h = tf_highs[j]
                    l = tf_lows[j]
                    t = tf_times[j]
                    
                    hit_sl = (h >= sl_price)
                    hit_tp = (l <= tp_price)
                    
                    if hit_sl and hit_tp:
                        # Ambiguous on 1H candle -> Check underlying 1-minute data
                        c_start = t
                        c_end = t + pd.Timedelta(hours=1)
                        m1_slice = df_1m.loc[c_start:c_end]
                        
                        sl_m1_time = None
                        tp_m1_time = None
                        
                        if not m1_slice.empty:
                            m1_sl = m1_slice[m1_slice['high'] >= sl_price]
                            if not m1_sl.empty:
                                sl_m1_time = m1_sl.index[0]
                                
                            m1_tp = m1_slice[m1_slice['low'] <= tp_price]
                            if not m1_tp.empty:
                                tp_m1_time = m1_tp.index[0]
                                
                        if sl_m1_time is not None and (tp_m1_time is None or sl_m1_time < tp_m1_time):
                            exit_time = sl_m1_time
                            exit_px = sl_price
                            exit_reason = "SL"
                        elif tp_m1_time is not None and (sl_m1_time is None or tp_m1_time < sl_m1_time):
                            exit_time = tp_m1_time
                            exit_px = tp_price
                            exit_reason = "TP"
                        else:
                            # Hit on exact same 1-min bar or missing 1-min slice -> Mark Ambiguous
                            exit_time = t
                            exit_px = entry_price
                            exit_reason = "Ambiguous"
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
                        
                    j += 1
                    
                if exit_time is None:
                    # Forced Exit at close of last candle of the trading day
                    last_j = j - 1
                    exit_time = tf_times[last_j]
                    exit_px = tf_closes[last_j]
                    exit_reason = "Forced Exit"
                    
                last_exit_time = exit_time
                
                if exit_reason == "Ambiguous":
                    pnl_pct = 0.0
                    is_win = False
                else:
                    pnl_pct = (entry_price - exit_px) / entry_price * 100.0
                    is_win = (pnl_pct > 0.0)
                    
                duration_hrs = (pd.Timestamp(exit_time) - pd.Timestamp(entry_time)).total_seconds() / 3600.0
                
                trades.append({
                    'Symbol': symbol,
                    'Timeframe': "1H",
                    'Config': cfg_name,
                    'Signal Time': pd.Timestamp(sig_time),
                    'Entry Time': pd.Timestamp(entry_time),
                    'Exit Time': pd.Timestamp(exit_time),
                    'Entry Price': float(entry_price),
                    'Exit Price': float(exit_px),
                    'SL Price': float(sl_price),
                    'TP Price': float(tp_price),
                    'SL %': float(sl_pct),
                    'TP %': float(tp_pct),
                    'Exit Reason': exit_reason,
                    'PnL %': float(pnl_pct),
                    'is_win': is_win,
                    'Holding Hours': float(duration_hrs)
                })
                
        if trades:
            return pd.DataFrame(trades)
    except Exception as e:
        pass
        
    return pd.DataFrame()

# ─────────────────────────────────────────────────────────────────────────────
# CORE METRICS COMPUTER
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Calculates comprehensive performance metrics for all 144 configurations."""
    metrics = []
    
    if trades_df.empty:
        return pd.DataFrame()
        
    groups = trades_df.groupby('Config')
    for config, group in groups:
        total_trades = len(group)
        ambiguous_trades = len(group[group['Exit Reason'] == 'Ambiguous'])
        
        valid_group = group[group['Exit Reason'] != 'Ambiguous']
        n_valid = len(valid_group)
        
        if n_valid == 0:
            continue
            
        wins = valid_group[valid_group['PnL %'] > 0]
        losses = valid_group[valid_group['PnL %'] <= 0]
        
        n_wins = len(wins)
        n_losses = len(losses)
        win_rate = (n_wins / n_valid) * 100.0 if n_valid > 0 else 0.0
        
        pnls = valid_group['PnL %']
        win_pnls = wins['PnL %']
        loss_pnls = losses['PnL %']
        
        net_pnl = float(pnls.sum())
        avg_pnl = float(pnls.mean())
        
        gross_profit = float(win_pnls.sum())
        gross_loss = float(abs(loss_pnls.sum()))
        
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (99.9 if gross_profit > 0 else 1.0)
        
        avg_win = float(win_pnls.mean()) if n_wins > 0 else 0.0
        avg_loss = float(loss_pnls.mean()) if n_losses > 0 else 0.0
        
        avg_holding = float(valid_group['Holding Hours'].mean())
        
        # Consecutive wins / losses calculation
        sorted_valid = valid_group.sort_values(by='Entry Time')
        win_series = (sorted_valid['PnL %'] > 0).to_numpy()
        
        max_cons_wins = 0
        max_cons_losses = 0
        curr_wins = 0
        curr_losses = 0
        
        for w in win_series:
            if w:
                curr_wins += 1
                curr_losses = 0
                max_cons_wins = max(max_cons_wins, curr_wins)
            else:
                curr_losses += 1
                curr_wins = 0
                max_cons_losses = max(max_cons_losses, curr_losses)
                
        sl_hits = len(valid_group[valid_group['Exit Reason'] == 'SL'])
        tp_hits = len(valid_group[valid_group['Exit Reason'] == 'TP'])
        forced_exits = len(valid_group[valid_group['Exit Reason'] == 'Forced Exit'])
        
        sl_pct = (sl_hits / n_valid) * 100.0
        tp_pct = (tp_hits / n_valid) * 100.0
        forced_pct = (forced_exits / n_valid) * 100.0
        
        expectancy = (win_rate / 100.0 * avg_win) + ((1.0 - win_rate / 100.0) * avg_loss)
        
        # Maximum Drawdown %
        cum_pnl = sorted_valid['PnL %'].cumsum()
        peak = cum_pnl.cummax()
        dd = peak - cum_pnl
        max_dd = float(dd.max()) if not dd.empty else 0.0
        
        rec_factor = (net_pnl / max_dd) if max_dd > 0 else (net_pnl if net_pnl > 0 else 0.0)
        
        sl_val = group['SL %'].iloc[0]
        tp_val = group['TP %'].iloc[0]
        
        metrics.append({
            'Config': config,
            'SL %': sl_val,
            'TP %': tp_val,
            'Total Trades': total_trades,
            'Valid Trades': n_valid,
            'Ambiguous Trades': ambiguous_trades,
            'Wins': n_wins,
            'Losses': n_losses,
            'Win Rate %': round(win_rate, 2),
            'Net Profit %': round(net_pnl, 2),
            'Avg Return %': round(avg_pnl, 4),
            'Profit Factor': round(profit_factor, 2),
            'Avg Win %': round(avg_win, 2),
            'Avg Loss %': round(avg_loss, 2),
            'Avg Holding (Hrs)': round(avg_holding, 2),
            'Max Cons Wins': max_cons_wins,
            'Max Cons Losses': max_cons_losses,
            'TP Hit %': round(tp_pct, 2),
            'SL Hit %': round(sl_pct, 2),
            'Forced Exit %': round(forced_pct, 2),
            'Expectancy': round(expectancy, 4),
            'Max Drawdown %': round(max_dd, 2),
            'Recovery Factor': round(rec_factor, 2)
        })
        
    df_m = pd.DataFrame(metrics)
    
    # Primary ranking order: Profit Factor, Net Profit %, Win Rate %, Expectancy
    df_m.sort_values(
        by=['Profit Factor', 'Net Profit %', 'Win Rate %', 'Expectancy'],
        ascending=[False, False, False, False],
        inplace=True
    )
    df_m.reset_index(drop=True, inplace=True)
    
    return df_m

# ─────────────────────────────────────────────────────────────────────────────
# EXCEL REPORT BUILDER (5 WORKSHEETS)
# ─────────────────────────────────────────────────────────────────────────────
def create_excel_report(df_metrics: pd.DataFrame, df_trades: pd.DataFrame, output_path: str):
    wb = openpyxl.Workbook()
    wb.remove(wb.active) # Remove default sheet
    
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    accent_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    best_row_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    sub_header_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    accent_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Segoe UI", size=14, bold=True, color="1E293B")
    data_font = Font(name="Segoe UI", size=10, color="1E293B")
    highlight_font = Font(name="Segoe UI", size=10, bold=True, color="15803D")
    sub_header_font = Font(name="Segoe UI", size=10, bold=True, color="1E293B")
    
    align_center = Alignment(horizontal="center", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    
    thin_border = Border(
        left=Side(style='thin', color='CBD5E1'),
        right=Side(style='thin', color='CBD5E1'),
        top=Side(style='thin', color='CBD5E1'),
        bottom=Side(style='thin', color='CBD5E1')
    )
    
    # -------------------------------------------------------------------------
    # WORKSHEET 1: SUMMARY
    # -------------------------------------------------------------------------
    ws_sum = wb.create_sheet(title="Summary")
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum.freeze_panes = "A2"
    ws_sum.row_dimensions[1].height = 28
    
    summary_cols = [
        'Config', 'SL %', 'TP %', 'Total Trades', 'Valid Trades', 'Win Rate %',
        'Net Profit %', 'Avg Return %', 'Profit Factor', 'Expectancy',
        'Max Drawdown %', 'Recovery Factor', 'TP Hit %', 'SL Hit %', 'Forced Exit %'
    ]
    df_sum_view = df_metrics[summary_cols]
    
    ws_sum.append(summary_cols)
    for idx, row in df_sum_view.iterrows():
        ws_sum.append(row.tolist())
        
    for col_idx in range(1, len(summary_cols) + 1):
        cell = ws_sum.cell(1, col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center
        cell.border = thin_border
        
    for row_idx in range(2, ws_sum.max_row + 1):
        ws_sum.row_dimensions[row_idx].height = 20
        is_top = (row_idx == 2)
        row_fill = best_row_fill if is_top else (alt_row_fill if row_idx % 2 == 0 else normal_row_fill)
        
        for col_idx in range(1, len(summary_cols) + 1):
            cell = ws_sum.cell(row_idx, col_idx)
            cell.fill = row_fill
            cell.font = highlight_font if is_top else data_font
            cell.border = thin_border
            
            col_name = summary_cols[col_idx - 1]
            if col_name in ['Config']:
                cell.alignment = align_center
            elif col_name in ['SL %', 'TP %', 'Win Rate %', 'Net Profit %', 'Max Drawdown %', 'TP Hit %', 'SL Hit %', 'Forced Exit %']:
                cell.alignment = align_right
                cell.number_format = '0.00"%"'
            elif col_name in ['Avg Return %', 'Expectancy']:
                cell.alignment = align_right
                cell.number_format = '0.0000"%"'
            elif col_name in ['Profit Factor', 'Recovery Factor']:
                cell.alignment = align_right
                cell.number_format = '0.00'
            else:
                cell.alignment = align_right
                cell.number_format = '#,##0'
                
    for col in ws_sum.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 4, 13)

    # -------------------------------------------------------------------------
    # WORKSHEET 2: BEST CONFIGURATION
    # -------------------------------------------------------------------------
    ws_best = wb.create_sheet(title="Best Configuration")
    ws_best.views.sheetView[0].showGridLines = True
    
    if not df_metrics.empty:
        best_row = df_metrics.iloc[0]
        best_cfg_name = best_row['Config']
        
        ws_best.merge_cells("A1:E1")
        top_cell = ws_best["A1"]
        top_cell.value = f"BEST PERFORMING CONFIGURATION: {best_cfg_name}"
        top_cell.font = Font(name="Segoe UI", size=14, bold=True, color="FFFFFF")
        top_cell.fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        top_cell.alignment = align_center
        ws_best.row_dimensions[1].height = 35
        
        kpi_items = [
            ("Stop Loss (SL %)", f"{best_row['SL %']}%"),
            ("Take Profit (TP %)", f"{best_row['TP %']}%"),
            ("Profit Factor", f"{best_row['Profit Factor']:.2f}"),
            ("Net Profit %", f"{best_row['Net Profit %']:.2f}%"),
            ("Win Rate %", f"{best_row['Win Rate %']:.2f}%"),
            ("Expectancy", f"{best_row['Expectancy']:.4f}%"),
            ("Total Trades", f"{best_row['Total Trades']:,}"),
            ("Valid Trades", f"{best_row['Valid Trades']:,}"),
            ("Ambiguous Trades", f"{best_row['Ambiguous Trades']:,}"),
            ("Winning Trades", f"{best_row['Wins']:,}"),
            ("Losing Trades", f"{best_row['Losses']:,}"),
            ("Average Win %", f"{best_row['Avg Win %']:.2f}%"),
            ("Average Loss %", f"{best_row['Avg Loss %']:.2f}%"),
            ("Average Holding Time", f"{best_row['Avg Holding (Hrs)']:.2f} Hrs"),
            ("Max Consecutive Wins", f"{best_row['Max Cons Wins']}"),
            ("Max Consecutive Losses", f"{best_row['Max Cons Losses']}"),
            ("TP Hit Rate %", f"{best_row['TP Hit %']:.2f}%"),
            ("SL Hit Rate %", f"{best_row['SL Hit %']:.2f}%"),
            ("Forced Exit Rate %", f"{best_row['Forced Exit %']:.2f}%"),
            ("Maximum Drawdown %", f"{best_row['Max Drawdown %']:.2f}%"),
            ("Recovery Factor", f"{best_row['Recovery Factor']:.2f}")
        ]
        
        ws_best.cell(3, 1, "Performance Metric").fill = header_fill
        ws_best.cell(3, 1).font = header_font
        ws_best.cell(3, 1).alignment = align_left
        ws_best.cell(3, 1).border = thin_border
        
        ws_best.cell(3, 2, "Value").fill = header_fill
        ws_best.cell(3, 2).font = header_font
        ws_best.cell(3, 2).alignment = align_right
        ws_best.cell(3, 2).border = thin_border
        ws_best.row_dimensions[3].height = 25
        
        r = 4
        for metric_name, val_str in kpi_items:
            c1 = ws_best.cell(r, 1, metric_name)
            c2 = ws_best.cell(r, 2, val_str)
            
            c1.font = data_font
            c1.fill = alt_row_fill if r % 2 == 0 else normal_row_fill
            c1.border = thin_border
            c1.alignment = align_left
            
            c2.font = highlight_font if "Profit" in metric_name or "Factor" in metric_name or "Rate" in metric_name else data_font
            c2.fill = alt_row_fill if r % 2 == 0 else normal_row_fill
            c2.border = thin_border
            c2.alignment = align_right
            ws_best.row_dimensions[r].height = 20
            r += 1
            
        ws_best.column_dimensions['A'].width = 30
        ws_best.column_dimensions['B'].width = 20

    # -------------------------------------------------------------------------
    # WORKSHEET 3: TRADE LOG
    # -------------------------------------------------------------------------
    ws_trades = wb.create_sheet(title="Trade Log")
    ws_trades.views.sheetView[0].showGridLines = True
    ws_trades.freeze_panes = "A2"
    ws_trades.row_dimensions[1].height = 28
    
    # Limit trade log to top 15,000 trades for performance and Excel stability
    df_trades_log = df_trades.sort_values(by='Entry Time', ascending=False).head(15000).copy()
    
    for col_name in ['Signal Time', 'Entry Time', 'Exit Time']:
        df_trades_log[col_name] = df_trades_log[col_name].dt.tz_localize(None)
        
    trade_log_cols = [
        'Symbol', 'Timeframe', 'Config', 'Signal Time', 'Entry Time', 'Exit Time',
        'Entry Price', 'Exit Price', 'SL Price', 'TP Price', 'SL %', 'TP %',
        'Exit Reason', 'PnL %', 'Holding Hours', 'is_win'
    ]
    df_trades_log = df_trades_log[trade_log_cols]
    
    ws_trades.append(trade_log_cols)
    for idx, row in df_trades_log.iterrows():
        ws_trades.append(row.tolist())
        
    for col_idx in range(1, len(trade_log_cols) + 1):
        cell = ws_trades.cell(1, col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center
        cell.border = thin_border
        
    for row_idx in range(2, ws_trades.max_row + 1):
        ws_trades.row_dimensions[row_idx].height = 18
        row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
        
        for col_idx in range(1, len(trade_log_cols) + 1):
            cell = ws_trades.cell(row_idx, col_idx)
            cell.fill = row_fill
            cell.font = data_font
            cell.border = thin_border
            
            col_name = trade_log_cols[col_idx - 1]
            if col_name in ['Symbol', 'Timeframe', 'Config', 'Exit Reason']:
                cell.alignment = align_center
            elif col_name in ['Signal Time', 'Entry Time', 'Exit Time']:
                cell.alignment = align_center
                cell.number_format = 'yyyy-mm-dd hh:mm'
            elif col_name in ['Entry Price', 'Exit Price', 'SL Price', 'TP Price', 'SL %', 'TP %', 'Holding Hours']:
                cell.alignment = align_right
                cell.number_format = '#,##0.00'
            elif col_name in ['PnL %']:
                cell.alignment = align_right
                cell.number_format = '+0.00%;-0.00%;0.00%'
                if isinstance(cell.value, (int, float)):
                    cell.value = cell.value / 100.0
            elif col_name == 'is_win':
                cell.alignment = align_center
                ex_reason = ws_trades.cell(row_idx, trade_log_cols.index('Exit Reason') + 1).value
                if ex_reason == "Ambiguous":
                    cell.value = "AMBIGUOUS"
                    cell.font = Font(name="Segoe UI", size=10, bold=True, color="6B7280")
                elif cell.value:
                    cell.value = "WIN"
                    cell.font = Font(name="Segoe UI", size=10, bold=True, color="16A34A")
                else:
                    cell.value = "LOSS"
                    cell.font = Font(name="Segoe UI", size=10, bold=True, color="DC2626")
                    
    for col in ws_trades.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_trades.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # -------------------------------------------------------------------------
    # WORKSHEET 4: PERFORMANCE REPORT
    # -------------------------------------------------------------------------
    ws_perf = wb.create_sheet(title="Performance Report")
    ws_perf.views.sheetView[0].showGridLines = True
    ws_perf.freeze_panes = "A2"
    ws_perf.row_dimensions[1].height = 28
    
    ws_perf.append(df_metrics.columns.tolist())
    for idx, row in df_metrics.iterrows():
        ws_perf.append(row.tolist())
        
    for col_idx in range(1, len(df_metrics.columns) + 1):
        cell = ws_perf.cell(1, col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center
        cell.border = thin_border
        
    for row_idx in range(2, ws_perf.max_row + 1):
        ws_perf.row_dimensions[row_idx].height = 20
        row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
        
        for col_idx in range(1, len(df_metrics.columns) + 1):
            cell = ws_perf.cell(row_idx, col_idx)
            cell.fill = row_fill
            cell.font = data_font
            cell.border = thin_border
            
            col_name = df_metrics.columns[col_idx - 1]
            if col_name in ['Config']:
                cell.alignment = align_center
            elif col_name in ['SL %', 'TP %', 'Win Rate %', 'Net Profit %', 'Avg Win %', 'Avg Loss %', 'TP Hit %', 'SL Hit %', 'Forced Exit %', 'Max Drawdown %']:
                cell.alignment = align_right
                cell.number_format = '0.00"%"'
            elif col_name in ['Avg Return %', 'Expectancy']:
                cell.alignment = align_right
                cell.number_format = '0.0000"%"'
            elif col_name in ['Profit Factor', 'Recovery Factor', 'Avg Holding (Hrs)']:
                cell.alignment = align_right
                cell.number_format = '0.00'
            else:
                cell.alignment = align_right
                cell.number_format = '#,##0'
                
    for col in ws_perf.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_perf.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # -------------------------------------------------------------------------
    # WORKSHEET 5: CONFIGURATION COMPARISON (2D HEATMAP MATRICES)
    # -------------------------------------------------------------------------
    ws_comp = wb.create_sheet(title="Configuration Comparison")
    ws_comp.views.sheetView[0].showGridLines = True
    
    # MATRIX 1: PROFIT FACTOR MATRIX
    ws_comp.cell(1, 1, "PROFIT FACTOR MATRIX (Rows: SL %, Cols: TP %)").font = title_font
    
    ws_comp.cell(3, 1, "SL % \\ TP %").fill = accent_fill
    ws_comp.cell(3, 1).font = accent_font
    ws_comp.cell(3, 1).alignment = align_center
    ws_comp.cell(3, 1).border = thin_border
    
    for c_idx, tp_val in enumerate(TP_VALUES, start=2):
        cell = ws_comp.cell(3, c_idx, f"TP {tp_val}%")
        cell.fill = accent_fill
        cell.font = accent_font
        cell.alignment = align_center
        cell.border = thin_border
        
    for r_idx, sl_val in enumerate(SL_VALUES, start=4):
        cell_r = ws_comp.cell(r_idx, 1, f"SL {sl_val}%")
        cell_r.fill = sub_header_fill
        cell_r.font = sub_header_font
        cell_r.alignment = align_center
        cell_r.border = thin_border
        
        for c_idx, tp_val in enumerate(TP_VALUES, start=2):
            cfg_lookup = f"SL {sl_val}% / TP {tp_val}%"
            match_row = df_metrics[df_metrics['Config'] == cfg_lookup]
            val = match_row['Profit Factor'].values[0] if not match_row.empty else 0.0
            
            c = ws_comp.cell(r_idx, c_idx, val)
            c.number_format = '0.00'
            c.alignment = align_right
            c.border = thin_border
            c.font = data_font
            
            # Simple soft color fill based on Profit Factor threshold
            if val >= 1.20:
                c.fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
                c.font = highlight_font
            elif val >= 1.0:
                c.fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
            else:
                c.fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    # MATRIX 2: NET PROFIT % MATRIX
    start_row_m2 = 4 + len(SL_VALUES) + 3
    ws_comp.cell(start_row_m2, 1, "NET PROFIT % MATRIX (Rows: SL %, Cols: TP %)").font = title_font
    
    ws_comp.cell(start_row_m2 + 2, 1, "SL % \\ TP %").fill = accent_fill
    ws_comp.cell(start_row_m2 + 2, 1).font = accent_font
    ws_comp.cell(start_row_m2 + 2, 1).alignment = align_center
    ws_comp.cell(start_row_m2 + 2, 1).border = thin_border
    
    for c_idx, tp_val in enumerate(TP_VALUES, start=2):
        cell = ws_comp.cell(start_row_m2 + 2, c_idx, f"TP {tp_val}%")
        cell.fill = accent_fill
        cell.font = accent_font
        cell.alignment = align_center
        cell.border = thin_border
        
    for r_idx, sl_val in enumerate(SL_VALUES, start=start_row_m2 + 3):
        cell_r = ws_comp.cell(r_idx, 1, f"SL {sl_val}%")
        cell_r.fill = sub_header_fill
        cell_r.font = sub_header_font
        cell_r.alignment = align_center
        cell_r.border = thin_border
        
        for c_idx, tp_val in enumerate(TP_VALUES, start=2):
            cfg_lookup = f"SL {sl_val}% / TP {tp_val}%"
            match_row = df_metrics[df_metrics['Config'] == cfg_lookup]
            val = match_row['Net Profit %'].values[0] if not match_row.empty else 0.0
            
            c = ws_comp.cell(r_idx, c_idx, val)
            c.number_format = '0.00"%"'
            c.alignment = align_right
            c.border = thin_border
            c.font = data_font
            
            if val > 0:
                c.fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
            else:
                c.fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    for col in ws_comp.columns:
        col_letter = get_column_letter(col[0].column)
        ws_comp.column_dimensions[col_letter].width = 14

    wb.save(output_path)
    wb.close()

# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 80)
    log.info("  CHARTINK SHORT VOLATILITY SCANNER 1-HOUR INTRADAY TP/SL OPTIMIZER")
    log.info(f"  Start Date     : {START_DATE}")
    log.info(f"  Timeframe      : {TIMEFRAMES_TO_TEST}")
    log.info(f"  Grid Search    : 144 Combinations (SL 0.5%-5.0% x TP 0.5%-5.0%)")
    log.info("=" * 80)
    
    if not os.path.exists(DATA_FOLDER):
        log.error(f"Stock data folder '{DATA_FOLDER}' does not exist!")
        return
        
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files:
        log.error("No parquet files found in data directory!")
        return
        
    log.info(f"Found {len(parquet_files)} files. Running parallel intraday 1H grid search...")
    
    all_dfs = []
    workers = os.cpu_count() or 4
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_stock_file, f, START_DATE): f for f in parquet_files}
        
        with tqdm(total=len(parquet_files), desc="Grid Optimizing", unit="file") as pbar:
            for future in as_completed(futures):
                try:
                    res_df = future.result()
                    if res_df is not None and not res_df.empty:
                        all_dfs.append(res_df)
                except Exception as e:
                    log.error(f"Failed to process file: {e}")
                pbar.update(1)
                
    if not all_dfs:
        log.warning("No trades generated.")
        return
        
    log.info("Aggregating trade results...")
    df_trades = pd.concat(all_dfs, ignore_index=True)
    log.info(f"Generated {len(df_trades):,} total simulated intraday trades across 144 configurations.")
    
    df_metrics = compute_metrics(df_trades)
    
    # Display Top 20 Configurations to CLI
    top_n = 20
    print("\n" + "=" * 135)
    print(f"  TOP {top_n} PERFORMING INTRADAY 1-HOUR CONFIGURATIONS (SORTED BY PROFIT FACTOR)")
    print("=" * 135)
    cli_summary_cols = ['Config', 'Total Trades', 'Valid Trades', 'Win Rate %', 'Net Profit %', 'Profit Factor', 'Expectancy', 'Max Drawdown %', 'Recovery Factor']
    print(tabulate(df_metrics[cli_summary_cols].head(top_n), headers='keys', tablefmt='psql', showindex=False))
    print("=" * 135 + "\n")
    
    # Save styled multi-tab Excel Workbook
    log.info(f"Saving reports to: {OUTPUT_FILE}")
    try:
        create_excel_report(df_metrics, df_trades, OUTPUT_FILE)
        log.info("Intraday Optimizer Excel Workbook saved successfully!")
    except Exception as e:
        log.error(f"Failed to write Excel workbook: {e}")

if __name__ == "__main__":
    main()
