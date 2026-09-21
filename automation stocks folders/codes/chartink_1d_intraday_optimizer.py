"""
================================================================================
  CHARTINK SHORT VOLATILITY SCANNER 1-DAY (1D) INTRADAY OPTIMIZER
================================================================================
  Evaluates 1-Day (1D) candles. Signals are detected on the daily close.
  Entry is at the Open of the next day (09:15:00).
  Intraday same-day square-off (at 15:29:00 on the entry day).
  Grid search: 144 combinations of SL and TP from 0.5% to 5.0%.
================================================================================
"""

import os
import glob
import logging
import warnings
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
log = logging.getLogger("1DOptimizer")

DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
OUTPUT_FILE = r"e:\automation stocks folders\daily_1d_short_backtest_results.xlsx"
START_DATE = "2021-01-01"
MIN_CANDLES_REQUIRED = 61

SL_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
TP_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

SL_TP_CONFIGS = []
for sl in SL_VALUES:
    for tp in TP_VALUES:
        SL_TP_CONFIGS.append({"name": f"SL {sl}% / TP {tp}%", "sl": sl, "tp": tp})

SL_ARR = np.array([c["sl"] for c in SL_TP_CONFIGS])
TP_ARR = np.array([c["tp"] for c in SL_TP_CONFIGS])
CFG_NAMES = [c["name"] for c in SL_TP_CONFIGS]

def resample_to_1d(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return pd.DataFrame()
    df_filtered = df[df.index.dayofweek < 5]
    ohlcv = df_filtered.resample('1D').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        volume=('volume', 'sum')
    )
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
    symbol = os.path.splitext(os.path.basename(file_path))[0].split('_')[0]
    
    try:
        df_1m = pd.read_parquet(file_path)
        if df_1m.empty: return pd.DataFrame()
            
        df_1m.columns = [c.lower() for c in df_1m.columns]
        time_col = next((c for c in ['date', 'datetime', 'time', 'timestamp'] if c in df_1m.columns), None)
        if time_col:
            if not pd.api.types.is_datetime64_any_dtype(df_1m[time_col]):
                df_1m[time_col] = pd.to_datetime(df_1m[time_col], errors='coerce')
                df_1m.dropna(subset=[time_col], inplace=True)
            df_1m.set_index(time_col, inplace=True)
            
        if not df_1m.index.is_monotonic_increasing:
            df_1m.sort_index(inplace=True)
            
        if df_1m.index.has_duplicates:
            df_1m = df_1m[~df_1m.index.duplicated(keep='last')]
        
        for c in ['open', 'high', 'low', 'close', 'volume']:
            if c in df_1m.columns and not pd.api.types.is_numeric_dtype(df_1m[c]):
                df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
                
        cols_to_check = [c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df_1m.columns]
        if df_1m[cols_to_check].isna().any().any():
            df_1m.dropna(subset=cols_to_check, inplace=True)
            
        df_1m = df_1m[df_1m.index.dayofweek < 5].between_time("09:15", "15:29")
        
        if len(df_1m) < 100: return pd.DataFrame()
            
        start_dt = pd.to_datetime(start_date_str)
        m1_times = df_1m.index.to_numpy()
        m1_highs = df_1m['high'].to_numpy()
        m1_lows = df_1m['low'].to_numpy()
        m1_closes = df_1m['close'].to_numpy()

        df_tf = resample_to_1d(df_1m)
        if len(df_tf) < MIN_CANDLES_REQUIRED: return pd.DataFrame()
            
        df_ind = calculate_indicators(df_tf)
        signals_mask = df_ind['signal'].to_numpy()
        tf_times = df_tf.index
        tf_times_np = tf_times.to_numpy()
        tf_norm_dates_arr = tf_times.normalize().to_numpy()
        tf_opens = df_tf['open'].to_numpy()
        
        signal_indices = np.where(signals_mask[:-1])[0]
        if len(signal_indices) == 0: return pd.DataFrame()
            
        pnls_list = []
        reasons_list = []
        hours_list = []
        
        for i in signal_indices:
            entry_time = tf_times_np[i+1] # Open of next day
            entry_price = tf_opens[i+1]
            entry_idx = i + 1
            
            if entry_time < start_dt: continue
                
            entry_date_norm_val = tf_norm_dates_arr[entry_idx]
            
            c_start = pd.Timestamp(entry_date_norm_val).replace(hour=9, minute=15)
            c_end = pd.Timestamp(entry_date_norm_val).replace(hour=15, minute=29)
            
            m1_start = int(np.searchsorted(m1_times, c_start.to_datetime64()))
            m1_end = int(np.searchsorted(m1_times, c_end.to_datetime64(), side='right'))
            
            if m1_end <= m1_start: continue
                
            sub_highs = m1_highs[m1_start:m1_end]
            sub_lows = m1_lows[m1_start:m1_end]
            sub_times = m1_times[m1_start:m1_end]
            day_close = float(m1_closes[m1_end - 1])
            
            sl_prices = entry_price * (1.0 + SL_ARR / 100.0)
            tp_prices = entry_price * (1.0 - TP_ARR / 100.0)
            
            # Vectorized comparison: shape (M, 144)
            sl_m1_hits = (sub_highs[:, None] >= sl_prices)
            tp_m1_hits = (sub_lows[:, None] <= tp_prices)
            
            sl_any_hit = np.any(sl_m1_hits, axis=0)
            tp_any_hit = np.any(tp_m1_hits, axis=0)
            
            sl_first_idx = np.argmax(sl_m1_hits, axis=0)
            sl_first_idx[~sl_any_hit] = 999999
            
            tp_first_idx = np.argmax(tp_m1_hits, axis=0)
            tp_first_idx[~tp_any_hit] = 999999
            
            exit_px = np.empty(144, dtype=np.float64)
            exit_reason_code = np.empty(144, dtype=np.int8) # 0: Forced Exit, 1: SL, 2: TP, 3: Ambiguous
            exit_idx = np.empty(144, dtype=np.int32)
            
            # 1. Forced Exit
            forced_mask = (sl_first_idx == 999999) & (tp_first_idx == 999999)
            exit_px[forced_mask] = day_close
            exit_reason_code[forced_mask] = 0
            exit_idx[forced_mask] = len(sub_times) - 1
            
            # 2. SL hit first
            sl_mask = (~forced_mask) & (sl_first_idx < tp_first_idx)
            exit_px[sl_mask] = sl_prices[sl_mask]
            exit_reason_code[sl_mask] = 1
            exit_idx[sl_mask] = sl_first_idx[sl_mask]
            
            # 3. TP hit first
            tp_mask = (~forced_mask) & (tp_first_idx < sl_first_idx)
            exit_px[tp_mask] = tp_prices[tp_mask]
            exit_reason_code[tp_mask] = 2
            exit_idx[tp_mask] = tp_first_idx[tp_mask]
            
            # 4. Ambiguous
            ambig_mask = (~forced_mask) & (sl_first_idx == tp_first_idx)
            exit_px[ambig_mask] = entry_price
            exit_reason_code[ambig_mask] = 3
            exit_idx[ambig_mask] = sl_first_idx[ambig_mask]
            
            exit_times = sub_times[exit_idx]
            
            pnl_pct = np.zeros(144, dtype=np.float64)
            pnl_pct[exit_reason_code != 3] = (entry_price - exit_px[exit_reason_code != 3]) / entry_price * 100.0
            
            duration_hrs = (exit_times - entry_time) / np.timedelta64(1, 'h')
            
            pnls_list.append(pnl_pct)
            reasons_list.append(exit_reason_code)
            hours_list.append(duration_hrs)
            
        if not pnls_list: return pd.DataFrame()
            
        pnls = np.vstack(pnls_list)        # shape (N, 144)
        reasons = np.vstack(reasons_list)    # shape (N, 144)
        hours = np.vstack(hours_list)        # shape (N, 144)
        
        N_valid_signals = len(pnls_list)
        
        total_trades = N_valid_signals
        ambig_trades = np.sum(reasons == 3, axis=0)
        valid_trades = total_trades - ambig_trades
        
        # Valid mask is reason != 3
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
            'Timeframe': '1D',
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
        return res_df[res_df['Valid Trades'] > 0]
    except Exception:
        pass
        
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
    alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    best_row_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Segoe UI", size=10, color="1E293B")
    highlight_font = Font(name="Segoe UI", size=10, bold=True, color="15803D")
    
    align_center = Alignment(horizontal="center", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    thin_border = Border(left=Side(style='thin', color='CBD5E1'), right=Side(style='thin', color='CBD5E1'), top=Side(style='thin', color='CBD5E1'), bottom=Side(style='thin', color='CBD5E1'))
    
    ws_sum = wb.create_sheet(title="1D Summary")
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
    log.info("  CHARTINK SHORT VOLATILITY SCANNER 1-DAY (1D) INTRADAY OPTIMIZER")
    log.info(f"  Start Date     : {START_DATE}")
    log.info(f"  Grid Search    : 144 Combinations (SL 0.5-5%, TP 0.5-5%) on 1D Timeframe")
    log.info("=" * 80)
    
    if not os.path.exists(DATA_FOLDER): return
    parquet_files = glob.glob(os.path.join(DATA_FOLDER, "*.parquet"))
    if not parquet_files: return
        
    log.info(f"Found {len(parquet_files)} files. Running daily backtest...")
    all_dfs = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_stock_file, f, START_DATE): f for f in parquet_files}
        with tqdm(total=len(parquet_files), desc="Optimizing Daily 1D", unit="file") as pbar:
            for future in as_completed(futures):
                try:
                    res_df = future.result()
                    if res_df is not None and not res_df.empty: all_dfs.append(res_df)
                except Exception as e: log.error(f"Failed to process file: {e}")
                pbar.update(1)
                
    if not all_dfs: return
    log.info("Aggregating daily summary metrics...")
    df_all_metrics = pd.concat(all_dfs, ignore_index=True)
    df_metrics = compute_metrics_aggregated(df_all_metrics)
    
    print("\n" + "=" * 135)
    print("  1-DAY (1D) TIMEFRAME GRID SEARCH RANKING (TOP 20 CONFIGURATIONS)")
    print("=" * 135)
    print(tabulate(df_metrics.head(20), headers='keys', tablefmt='psql', showindex=False))
    print("=" * 135 + "\n")
    
    log.info(f"Saving reports to: {OUTPUT_FILE}")
    try:
        create_excel_report(df_metrics, OUTPUT_FILE)
        log.info("Daily 1D Optimizer Excel Workbook saved successfully!")
    except Exception as e: log.error(f"Failed to write Excel workbook: {e}")

if __name__ == "__main__":
    main()
