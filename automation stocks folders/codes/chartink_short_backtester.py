"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER GRID OPTIMIZER (SL/TP 1% to 5%)
================================================================================
  Runs positional backtests across the top timeframes: "15min", "30min", "1H"
  evaluating all 25 combinations of Fixed Stop Loss (1% to 5%) and Fixed Take Profit (1% to 5%).
  Finds the optimal positional parameters since 2021-01-01.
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
log = logging.getLogger("GridOptimizer")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
OUTPUT_FILE = r"e:\automation stocks folders\short_backtest_results.xlsx"
START_DATE = "2021-01-01"  # Full historical run from 2021
MIN_CANDLES_REQUIRED = 61

# Top timeframes identified in previous tests
TIMEFRAMES_TO_TEST = ["15min", "30min", "1H"]

# Generate all 20 SL/TP combinations (High SL / Low TP)
SL_TP_CONFIGS = {}
for sl in [3.0, 3.5, 4.0, 4.5, 5.0]:
    for tp in [0.5, 1.0, 1.5, 2.0]:
        name = f"SL {sl}% / TP {tp}%"
        SL_TP_CONFIGS[name] = {"type": "fixed", "sl": sl, "tp": tp}

# Resampling rules
_TF_RESAMPLE_RULES = {
    "1H": "1h",
    "30min": "30min",
    "15min": "15min",
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def resample_to_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resamples raw 1-minute data to the target timeframe."""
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
    """Computes short volatility conditions (vectorized)."""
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
    Loads one stock file, runs resamplings, identifies signals,
    and backtests all 25 positional TP/SL configurations.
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
        
        # Run across all selected timeframes
        for tf in TIMEFRAMES_TO_TEST:
            df_tf = resample_to_timeframe(df_1m, tf)
            if len(df_tf) < MIN_CANDLES_REQUIRED:
                continue
                
            df_ind = calculate_indicators(df_tf)
            
            # Find signals
            signals_mask = df_ind['signal'].to_numpy()
            tf_times = df_ind.index.to_numpy()
            tf_opens = df_ind['open'].to_numpy()
            tf_highs = df_ind['high'].to_numpy()
            tf_lows = df_ind['low'].to_numpy()
            tf_closes = df_ind['close'].to_numpy()
            
            # Loop over signals
            for i in range(len(signals_mask) - 1):
                if not signals_mask[i]:
                    continue
                    
                sig_time = tf_times[i]
                entry_time = tf_times[i+1]
                entry_price = tf_opens[i+1]
                entry_idx = i + 1
                
                # Check start date
                if pd.Timestamp(entry_time) < start_dt:
                    continue
                    
                # Run through the 25 configurations
                for cfg_name, cfg in SL_TP_CONFIGS.items():
                    sl_pct = cfg["sl"]
                    tp_pct = cfg["tp"]
                    sl_price = entry_price * (1.0 + sl_pct / 100.0)
                    tp_price = entry_price * (1.0 - tp_pct / 100.0)
                    
                    exit_time = None
                    exit_px = 0.0
                    exit_reason = "Forced Exit"
                    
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
                        exit_time = tf_times[-1]
                        exit_px = tf_closes[-1]
                        exit_reason = "Open/Forced Close"
                        
                    pnl_pct = (entry_price - exit_px) / entry_price * 100.0
                    is_win = (pnl_pct > 0.0)
                    
                    trades.append({
                        'Symbol': symbol,
                        'Timeframe': tf,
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
                        'is_win': is_win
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
    """Groups trades by Timeframe and Config, and calculates metrics."""
    metrics = []
    
    if trades_df.empty:
        return pd.DataFrame()
        
    groups = trades_df.groupby(['Timeframe', 'Config'])
    for (tf, config), group in groups:
        total_trades = len(group)
        wins = group[group['is_win']]
        losses = group[~group['is_win']]
        
        n_wins = len(wins)
        n_losses = len(losses)
        win_rate = (n_wins / total_trades) * 100.0 if total_trades > 0 else 0.0
        
        pnls = group['PnL %']
        win_pnls = wins['PnL %']
        loss_pnls = losses['PnL %']
        
        net_pnl = float(pnls.sum())
        avg_pnl = float(pnls.mean())
        
        gross_profit = float(win_pnls.sum())
        gross_loss = float(abs(loss_pnls.sum()))
        
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (99.9 if gross_profit > 0 else 1.0)
        
        sl_hits = len(group[group['Exit Reason'] == 'SL'])
        tp_hits = len(group[group['Exit Reason'] == 'TP'])
        forced_exits = len(group[group['Exit Reason'] == 'Open/Forced Close'])
        
        metrics.append({
            'Timeframe': tf,
            'Config': config,
            'Total Trades': total_trades,
            'Wins': n_wins,
            'Losses': n_losses,
            'Win Rate %': round(win_rate, 2),
            'Net Profit %': round(net_pnl, 2),
            'Avg PnL %': round(avg_pnl, 4),
            'Profit Factor': round(profit_factor, 2),
            'SL Hits': sl_hits,
            'TP Hits': tp_hits,
            'Forced Exits': forced_exits
        })
        
    df_m = pd.DataFrame(metrics)
    
    # Sort by Profit Factor desc to highlight best performers
    df_m.sort_values(by=['Profit Factor', 'Win Rate %'], ascending=[False, False], inplace=True)
    df_m.reset_index(drop=True, inplace=True)
    
    return df_m

# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 80)
    log.info("  CHARTINK SHORT VOLATILITY SCANNER GRID OPTIMIZER")
    log.info(f"  Start Date     : {START_DATE}")
    log.info(f"  Timeframes     : {TIMEFRAMES_TO_TEST}")
    log.info(f"  Grid Search    : 25 Combinations (SL 1%-5% / TP 1%-5%)")
    log.info("=" * 80)
    
    if not os.path.exists(DATA_FOLDER):
        log.error(f"Stock data folder '{DATA_FOLDER}' does not exist!")
        return
        
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files:
        log.error("No parquet files found in data directory!")
        return
        
    log.info(f"Found {len(parquet_files)} files. Running parallel positional grid search...")
    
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
    log.info(f"Generated {len(df_trades)} total simulated trades.")
    
    df_metrics = compute_metrics(df_trades)
    
    # Print Top 20 combinations to CLI
    top_n = 20
    print("\n" + "=" * 125)
    print(f"  TOP {top_n} PERFORMING POSITIONAL CONFIGURATIONS (SORTED BY PROFIT FACTOR)")
    print("=" * 125)
    print(tabulate(df_metrics.head(top_n), headers='keys', tablefmt='psql', showindex=False))
    print("=" * 125 + "\n")
    
    # Export styled results to Excel
    log.info(f"Saving reports to: {OUTPUT_FILE}")
    try:
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        
        header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
        alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
        normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
        best_row_fill = PatternFill(start_color="F0FDF4", end_color="F0FDF4", fill_type="solid")
        
        header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
        data_font = Font(name="Segoe UI", size=10, color="1E293B")
        highlight_font = Font(name="Segoe UI", size=10, bold=True, color="15803D")
        
        align_center = Alignment(horizontal="center", vertical="center")
        align_right = Alignment(horizontal="right", vertical="center")
        
        thin_border_side = Side(style='thin', color='E2E8F0')
        cell_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
        
        # TAB 1: SUMMARY
        ws_sum = wb.create_sheet(title="Optimizer Summary")
        ws_sum.views.sheetView[0].showGridLines = True
        ws_sum.freeze_panes = "A2"
        ws_sum.row_dimensions[1].height = 28
        
        ws_sum.append(df_metrics.columns.tolist())
        for idx, row in df_metrics.iterrows():
            ws_sum.append(row.tolist())
            
        for col_idx in range(1, len(df_metrics.columns) + 1):
            cell = ws_sum.cell(1, col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = align_center
            cell.border = cell_border
            
        for row_idx in range(2, ws_sum.max_row + 1):
            ws_sum.row_dimensions[row_idx].height = 20
            is_best = False
            pf_val = ws_sum.cell(row_idx, 9).value # profit factor
            if pf_val and pf_val >= 1.15:
                is_best = True
                
            row_fill = best_row_fill if is_best else (alt_row_fill if row_idx % 2 == 0 else normal_row_fill)
            
            for col_idx in range(1, len(df_metrics.columns) + 1):
                cell = ws_sum.cell(row_idx, col_idx)
                cell.fill = row_fill
                cell.font = highlight_font if (is_best and col_idx in [1, 2, 6, 7, 9]) else data_font
                cell.border = cell_border
                
                col_name = df_metrics.columns[col_idx - 1]
                if col_name in ['Timeframe', 'Config']:
                    cell.alignment = align_center
                elif col_name in ['Win Rate %', 'Net Profit %', 'Avg PnL %']:
                    cell.alignment = align_right
                    cell.number_format = '0.00"%"' if col_name != 'Avg PnL %' else '0.0000"%"'
                elif col_name in ['Profit Factor']:
                    cell.alignment = align_right
                    cell.number_format = '0.00'
                else:
                    cell.alignment = align_right
                    cell.number_format = '#,##0'
                    
        for col in ws_sum.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws_sum.column_dimensions[col_letter].width = max(max_len + 4, 12)
            
        # TAB 2: DETAILED TRADES LOG (top 5000 trades)
        ws_trades = wb.create_sheet(title="Trades Log")
        ws_trades.views.sheetView[0].showGridLines = True
        ws_trades.freeze_panes = "A2"
        ws_trades.row_dimensions[1].height = 28
        
        df_trades_log = df_trades.sort_values(by='Entry Time', ascending=False).head(5000)
        
        for col_name in ['Signal Time', 'Entry Time', 'Exit Time']:
            df_trades_log[col_name] = df_trades_log[col_name].dt.tz_localize(None)
            
        ws_trades.append(df_trades_log.columns.tolist())
        for idx, row in df_trades_log.iterrows():
            ws_trades.append(row.tolist())
            
        for col_idx in range(1, len(df_trades_log.columns) + 1):
            cell = ws_trades.cell(1, col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = align_center
            cell.border = cell_border
            
        for row_idx in range(2, ws_trades.max_row + 1):
            ws_trades.row_dimensions[row_idx].height = 18
            row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
            
            for col_idx in range(1, len(df_trades_log.columns) + 1):
                cell = ws_trades.cell(row_idx, col_idx)
                cell.fill = row_fill
                cell.font = data_font
                cell.border = cell_border
                
                col_name = df_trades_log.columns[col_idx - 1]
                if col_name in ['Symbol', 'Timeframe', 'Config', 'Exit Reason']:
                    cell.alignment = align_center
                elif col_name in ['Signal Time', 'Entry Time', 'Exit Time']:
                    cell.alignment = align_center
                    cell.number_format = 'yyyy-mm-dd hh:mm'
                elif col_name in ['Entry Price', 'Exit Price', 'SL Price', 'TP Price', 'SL %', 'TP %']:
                    cell.alignment = align_right
                    cell.number_format = '#,##0.00'
                elif col_name in ['PnL %']:
                    cell.alignment = align_right
                    cell.number_format = '+0.00%;-0.00%;0.00%'
                    if isinstance(cell.value, (int, float)):
                        cell.value = cell.value / 100.0
                elif col_name == 'is_win':
                    cell.alignment = align_center
                    cell.value = "WIN" if cell.value else "LOSS"
                    cell.font = Font(name="Segoe UI", size=10, bold=True, color="16A34A" if cell.value == "WIN" else "DC2626")
                    
        for col in ws_trades.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws_trades.column_dimensions[col_letter].width = max(max_len + 4, 12)
            
        wb.save(OUTPUT_FILE)
        wb.close()
        log.info("Optimizer Workbook saved successfully!")
        
    except Exception as e:
        log.error(f"Failed to write Excel workbook: {e}")

if __name__ == "__main__":
    main()
