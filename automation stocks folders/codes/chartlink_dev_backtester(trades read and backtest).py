"""
================================================================================
  CHARTINK INSTITUTIONAL DEV BACKTESTING ENGINE  v1.0
================================================================================
  Reads symbol specific timeframe, SL and TP parameters from the first sheet
  ('Final Portfolio') of Dev trades final euity.xlsx.
  Generates signals on the custom timeframe (HTF) and executes exits (TP and SL)
  candle-by-candle using underlying 5-minute candles.
================================================================================
"""

import os
import sys
import time
import logging
import warnings
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  ▶  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
BASE_DATA_FOLDER   = r"D:\AI screener\output_converted"
CONFIG_EXCEL_PATH  = r"C:\Users\dev00\Downloads\Dev trades final euity.xlsx"
START_DATE         = "2021-01-01"  # "run from 2021-01-01"
OUTPUT_FILE        = r"d:\Equity strategy\chartlink indicator\backtest\Dev_Long_Backtest_Results.xlsx"
MAX_WORKERS        = os.cpu_count()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            str(Path(OUTPUT_FILE).parent / "dev_backtester.log"),
            mode="w", encoding="utf-8"
        ),
    ]
)
log = logging.getLogger("DevBacktester")

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 0 — Utility Functions & Symbol Cleaners
# ══════════════════════════════════════════════════════════════════════════════
def clean_symbol_name(sym: str) -> str:
    """Standardizes stock symbol names for matching."""
    s = str(sym).strip().upper()
    if s.endswith('.NS'):
        s = s[:-3]
    if s.endswith('-EQ'):
        s = s[:-3]
    return s.replace('-', '_').replace('&', '_').replace(' ', '_')

def load_stock_configs(excel_path: str) -> dict:
    """Reads stock symbols and their specific Timeframe, TP/SL configurations from Excel sheet."""
    log.info(f"Loading stock configurations from {excel_path} (First sheet)...")
    xls = pd.ExcelFile(excel_path)
    # Load first sheet
    df = xls.parse(xls.sheet_names[0])
    configs = {}
    for _, row in df.iterrows():
        sym = clean_symbol_name(row['Symbol'])
        configs[sym] = {
            'timeframe': str(row['Timeframe']).strip(),
            'sl_pct': float(row['SL']),
            'tp_pct': float(row['TP'])
        }
    log.info(f"Loaded {len(configs)} stock configurations from first sheet.")
    return configs

def locate_htf_file(symbol: str, tf: str) -> str:
    """Robustly locates the HTF parquet file for a given symbol and timeframe."""
    paths = [
        os.path.join(BASE_DATA_FOLDER, tf, f"{symbol}_{tf}.parquet"),
        os.path.join(BASE_DATA_FOLDER, tf, f"{symbol.replace('_', '-')}_{tf}.parquet"),
    ]
    for p in paths:
        if os.path.exists(p):
            return p
    return None

def locate_5min_file(symbol: str) -> str:
    """Robustly locates the 5-minute data file for a given symbol."""
    paths = [
        os.path.join(BASE_DATA_FOLDER, "5m", f"{symbol}_5m.parquet"),
        os.path.join(BASE_DATA_FOLDER, "5m", f"{symbol.replace('_', '-')}_5m.parquet"),
    ]
    for p in paths:
        if os.path.exists(p):
            return p
    return None

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 1 — Metric Calculation Helper
# ══════════════════════════════════════════════════════════════════════════════
def _compute_metrics_from_list(trade_results: list, sl_pct: float, tp_pct: float, symbol: str, tf: str) -> dict:
    """Computes all aggregate metrics from a list of completed trade records."""
    n_total   = len(trade_results)
    if n_total == 0:
        return {}
        
    wins      = [t for t in trade_results if t['is_win']]
    losses    = [t for t in trade_results if not t['is_win']]
    n_wins    = len(wins)
    n_losses  = len(losses)
    win_rate  = n_wins / n_total * 100.0

    pnls      = [t['PnL %'] for t in trade_results]
    win_pnls  = [t['PnL %'] for t in wins]
    loss_pnls = [t['PnL %'] for t in losses]

    gross_profit = sum(win_pnls) if win_pnls else 0.0
    gross_loss   = abs(sum(loss_pnls)) if loss_pnls else 0.0

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 9999.0

    avg_win  = np.mean(win_pnls) if win_pnls else 0.0
    avg_loss = np.mean(loss_pnls) if loss_pnls else 0.0

    loss_rate = n_losses / n_total
    expectancy = (win_rate / 100.0 * avg_win) + (loss_rate * avg_loss)

    net_profit_pct = sum(pnls)

    sorted_trades = sorted(trade_results, key=lambda x: x['Exit Time'])
    sorted_pnls = [t['PnL %'] for t in sorted_trades]
    cum_pnl = np.cumsum(sorted_pnls)
    peak    = np.maximum.accumulate(cum_pnl)
    dd      = cum_pnl - peak
    max_dd  = float(dd.min()) if len(dd) else 0.0
    
    recovery_factor = abs(net_profit_pct / max_dd) if max_dd < 0 else 999.0

    n_candles_arr = [t['Holding Candles'] for t in trade_results]
    avg_candles   = float(np.mean(n_candles_arr)) if n_candles_arr else 0.0

    entry_dates = [t['Entry Time'] for t in trade_results]
    exit_dates  = [t['Exit Time']  for t in trade_results]
    
    hold_times = [(ex - en).total_seconds() for en, ex in zip(entry_dates, exit_dates)]
    avg_hold_sec = np.mean(hold_times) if hold_times else 0.0
    days = int(avg_hold_sec // 86400)
    rem = avg_hold_sec % 86400
    hours = int(rem // 3600)
    mins = int((rem % 3600) // 60)
    avg_hold_str = f"{days}d {hours}h {mins}m"
    
    first_trade = min(entry_dates)
    last_trade  = max(exit_dates)
    years       = (last_trade - first_trade).days / 365.25
    if years > 0 and net_profit_pct > -100:
        cagr = ((1.0 + net_profit_pct / 100.0) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr = 0.0
        
    calmar = cagr / abs(max_dd) if max_dd < 0 else 999.0

    pnl_arr = np.array(sorted_pnls)
    if len(pnl_arr) > 0:
        # Sharpe without daily scaling to match optimizer sheet representation
        std_pnl = pnl_arr.std()
        sharpe = (pnl_arr.mean() / std_pnl) if std_pnl > 0 else 0.0
            
        downside_diffs = np.minimum(0, pnl_arr)
        downside_dev = np.sqrt(np.mean(downside_diffs ** 2))
        sortino = (pnl_arr.mean() / downside_dev) if downside_dev > 0 else 999.0
    else:
        sharpe = 0.0
        sortino = 0.0

    return {
        'Symbol'                 : symbol,
        'Timeframe'              : tf,
        'SL %'                   : sl_pct,
        'TP %'                   : tp_pct,
        'RR'                     : round(tp_pct / sl_pct, 2) if sl_pct > 0 else 0,
        'Total Trades'           : n_total,
        'Wins'                   : n_wins,
        'Losses'                 : n_losses,
        'Win Rate'               : round(win_rate, 2),
        'Profit Factor'          : round(profit_factor, 4),
        'Net Profit'             : round(net_profit_pct, 2),
        'Gross Profit'           : round(gross_profit, 2),
        'Gross Loss'             : round(gross_loss, 2),
        'Average Win'            : round(avg_win, 4),
        'Average Loss'           : round(avg_loss, 4),
        'Expectancy'             : round(expectancy, 4),
        'Max Drawdown'           : round(max_dd, 2),
        'Recovery Factor'        : round(recovery_factor, 2),
        'Sharpe Ratio'           : round(sharpe, 4),
        'Sortino Ratio'          : round(sortino, 4),
        'Calmar Ratio'           : round(calmar, 4),
        'CAGR'                   : round(cagr, 2),
        'Average Holding Candles': round(avg_candles, 1),
        'Average Holding Time'   : avg_hold_str,
        'First Trade'            : first_trade.strftime('%Y-%m-%d'),
        'Last Trade'             : last_trade.strftime('%Y-%m-%d')
    }

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — Stock-by-Stock Parallel Worker
# ══════════════════════════════════════════════════════════════════════════════
def process_symbol_worker(args):
    """
    Worker process targeting a single stock.
    Loads HTF custom file, calculates signals, loads 5-minute file, and simulates entries.
    """
    symbol, htf_file, m5_file, sl_pct, tp_pct, tf_name, start_date_str = args
    
    # Import the strategy calculate_indicators function
    sys.path.append(r"d:\Equity strategy\chartlink indicator")
    from chartlink_indicator import calculate_indicators
    
    # 1. Load HTF (Timeframe-specific) and compute signals
    try:
        df = pd.read_parquet(htf_file)
        df.columns = [c.lower() for c in df.columns]
        time_col = None
        for col in ['date', 'datetime', 'time', 'timestamp']:
            if col in df.columns:
                time_col = col
                break
        if time_col is not None:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
            df.dropna(subset=[time_col], inplace=True)
            df.set_index(time_col, inplace=True)
            
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
            
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep='last')]
        
        for c in ['open','high','low','close','volume']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df.dropna(subset=['open','high','low','close','volume'], inplace=True)
        
        if len(df) < 62:
            return None
            
        df_ind = calculate_indicators(df)
        
        # Identify signals
        signals = df_ind['signal'].to_numpy()
        timestamps = df_ind.index.to_numpy()
        opens = df_ind['open'].to_numpy()
        
        entries = []
        for i in range(len(signals) - 1):
            if signals[i]:
                signal_time = timestamps[i]
                entry_time = timestamps[i+1]
                entry_price = opens[i+1]
                if pd.Timestamp(entry_time) >= pd.Timestamp(start_date_str):
                    entries.append((signal_time, entry_time, entry_price))
                    
        if not entries:
            return None
            
    except Exception:
        return None
        
    # 2. Load 5-minute data for exits simulation
    try:
        df_m5 = pd.read_parquet(m5_file)
        df_m5.columns = [c.lower() for c in df_m5.columns]
        time_col = None
        for col in ['date', 'datetime', 'time', 'timestamp']:
            if col in df_m5.columns:
                time_col = col
                break
        if time_col is not None:
            df_m5[time_col] = pd.to_datetime(df_m5[time_col], errors='coerce')
            df_m5.dropna(subset=[time_col], inplace=True)
            df_m5.set_index(time_col, inplace=True)
            
        if not isinstance(df_m5.index, pd.DatetimeIndex):
            return None
        if df_m5.index.tz is not None:
            df_m5.index = df_m5.index.tz_localize(None)
            
        df_m5.sort_index(inplace=True)
        df_m5 = df_m5[~df_m5.index.duplicated(keep='last')]
        
        for c in ['open','high','low','close','volume']:
            if c in df_m5.columns:
                df_m5[c] = pd.to_numeric(df_m5[c], errors='coerce')
        df_m5.dropna(subset=['open','high','low','close','volume'], inplace=True)
        
        m5_times = df_m5.index.to_numpy()
        m5_highs = df_m5['high'].to_numpy()
        m5_lows = df_m5['low'].to_numpy()
        m5_closes = df_m5['close'].to_numpy()
        
    except Exception:
        return None
        
    # 3. Simulate exits on 5-minute data for LONG position
    completed_trades = []
    next_eligible_entry_time = None
    
    tp_multiplier = 1.0 + tp_pct / 100.0
    sl_multiplier = 1.0 - sl_pct / 100.0
    
    for sig_time, entry_time, entry_price in entries:
        if next_eligible_entry_time is not None and sig_time < next_eligible_entry_time:
            continue
            
        idx = np.searchsorted(m5_times, entry_time)
        if idx >= len(m5_times):
            continue
            
        tp_price = entry_price * tp_multiplier
        sl_price = entry_price * sl_multiplier
        
        exit_time = None
        exit_px = 0.0
        exit_reason = ""
        is_win = False
        
        for j in range(idx, len(m5_times)):
            h = m5_highs[j]
            l = m5_lows[j]
            t_min = m5_times[j]
            
            hit_sl = (l <= sl_price)
            hit_tp = (h >= tp_price)
            
            if hit_sl and hit_tp:
                exit_time = t_min
                exit_px = sl_price
                exit_reason = "SL"
                is_win = False
                break
            elif hit_sl:
                exit_time = t_min
                exit_px = sl_price
                exit_reason = "SL"
                is_win = False
                break
            elif hit_tp:
                exit_time = t_min
                exit_px = tp_price
                exit_reason = "TP"
                is_win = True
                break
                
        if exit_time is None:
            last_idx = len(m5_times) - 1
            exit_time = m5_times[last_idx]
            exit_px = m5_closes[last_idx]
            exit_reason = "Forced Exit"
            is_win = (exit_px > entry_price)
            
        pnl_pct = (exit_px - entry_price) / entry_price * 100.0
        duration_minutes = (pd.Timestamp(exit_time) - pd.Timestamp(entry_time)).total_seconds() / 60.0
        holding_days = duration_minutes / 1440.0
        holding_candles = int(np.sum((timestamps >= entry_time) & (timestamps <= exit_time)))
        
        completed_trades.append({
            'Stock': symbol,
            'Timeframe': tf_name,
            'Signal Time': pd.Timestamp(sig_time),
            'Entry Time': pd.Timestamp(entry_time),
            'Exit Time': pd.Timestamp(exit_time),
            'Entry Price': round(entry_price, 2),
            'Exit Price': round(exit_px, 2),
            'SL %': sl_pct,
            'TP %': tp_pct,
            'SL Price': round(sl_price, 2),
            'TP Price': round(tp_price, 2),
            'Exit Reason': exit_reason,
            'PnL %': round(pnl_pct, 4),
            'Holding Minutes': round(duration_minutes, 2),
            'Holding Candles': holding_candles,
            'Holding Days': round(holding_days, 2),
            'is_win': is_win
        })
        
        next_eligible_entry_time = exit_time
        
    if not completed_trades:
        return None
        
    metrics = _compute_metrics_from_list(completed_trades, sl_pct, tp_pct, symbol, tf_name)
    return {
        'metrics': metrics,
        'trades': completed_trades
    }

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 3 — Excel Workbook Writer
# ══════════════════════════════════════════════════════════════════════════════
def write_single_workbook(metrics_df: pd.DataFrame, trades_df: pd.DataFrame):
    """Writes a styled Excel workbook."""
    log.info("Generating Overall Summary...")
    total_stocks = metrics_df['Symbol'].nunique()
    total_trades = metrics_df['Total Trades'].sum()
    total_wins = metrics_df['Wins'].sum()
    total_losses = metrics_df['Losses'].sum()
    avg_win_rate = metrics_df['Win Rate'].mean()
    avg_pf = metrics_df['Profit Factor'].replace(9999.0, np.nan).mean()
    avg_sharpe = metrics_df['Sharpe Ratio'].mean()
    avg_sortino = metrics_df['Sortino Ratio'].replace(999.0, np.nan).mean()
    avg_cagr = metrics_df['CAGR'].mean()
    avg_dd = metrics_df['Max Drawdown'].mean()
    
    summary_data = [
        {"Metric": "Total Stocks Processed", "Value": total_stocks},
        {"Metric": "Total Trades Executed", "Value": total_trades},
        {"Metric": "Total Winning Trades", "Value": total_wins},
        {"Metric": "Total Losing Trades", "Value": total_losses},
        {"Metric": "Average Win Rate", "Value": avg_win_rate},
        {"Metric": "Average Profit Factor", "Value": avg_pf},
        {"Metric": "Average Sharpe Ratio", "Value": avg_sharpe},
        {"Metric": "Average Sortino Ratio", "Value": avg_sortino},
        {"Metric": "Average CAGR", "Value": avg_cagr},
        {"Metric": "Average Drawdown", "Value": avg_dd}
    ]
    df_overall_summary = pd.DataFrame(summary_data)
    
    sheet2_df = metrics_df.rename(columns={
        'Symbol': 'Stock',
        'SL %': 'SL',
        'TP %': 'TP',
        'Total Trades': 'Trades',
        'Sharpe Ratio': 'Sharpe',
        'Sortino Ratio': 'Sortino',
        'Recovery Factor': 'Recovery',
        'Calmar Ratio': 'Calmar',
        'Max Drawdown': 'Drawdown',
        'Average Holding Candles': 'Average Hold'
    }).copy()
    
    cols_sheet2 = [
        'Stock', 'Timeframe', 'SL', 'TP', 'RR', 'Trades', 'Wins', 'Losses',
        'Win Rate', 'Profit Factor', 'Net Profit', 'Sharpe', 'Sortino',
        'Recovery', 'Calmar', 'Drawdown', 'Average Hold', 'CAGR'
    ]
    for col in cols_sheet2:
        if col not in sheet2_df.columns:
            sheet2_df[col] = np.nan
    sheet2_df = sheet2_df[cols_sheet2]
    
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    
    # Fonts & Fills
    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    alt_row_fill = PatternFill(start_color="F0F4F8", end_color="F0F4F8", fill_type="solid")
    normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    summary_hdr_fill = PatternFill(start_color="2E5B82", end_color="2E5B82", fill_type="solid")
    
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=11)
    bold_data_font = Font(name="Calibri", size=11, bold=True)
    
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    
    thin_side = Side(style='thin', color='D0D5DD')
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    
    sheets_to_write = {
        'Overall Summary': df_overall_summary,
        'Stock Metrics': sheet2_df,
        'Trades Log': trades_df
    }
    
    for sheet_name, df_data in sheets_to_write.items():
        ws = wb.create_sheet(title=sheet_name)
        ws.views.sheetView[0].showGridLines = True
        
        # Strip timezone for Excel compat
        for c in df_data.columns:
            if pd.api.types.is_datetime64_any_dtype(df_data[c]):
                df_data[c] = df_data[c].dt.tz_localize(None)
                
        ws.append(df_data.columns.tolist())
        for idx, row in df_data.iterrows():
            ws.append(row.tolist())
            
        max_col = ws.max_column
        headers = [ws.cell(1, c).value for c in range(1, max_col + 1)]
        
        # Style Header
        for col_idx in range(1, max_col + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill if sheet_name != 'Overall Summary' else summary_hdr_fill
            cell.font = header_font
            cell.alignment = align_center
            cell.border = cell_border
            
        # Style Data Rows
        for row_idx in range(2, ws.max_row + 1):
            ws.row_dimensions[row_idx].height = 18
            row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
            
            for col_idx in range(1, max_col + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.fill = row_fill
                cell.font = data_font
                cell.border = cell_border
                
                col_name = headers[col_idx - 1]
                
                if col_name in ['Stock', 'Symbol', 'Timeframe', 'Signal Time', 'Entry Time', 'Exit Time']:
                    cell.alignment = align_center
                    if 'Time' in col_name:
                        cell.number_format = 'yyyy-mm-dd hh:mm'
                elif col_name in ['SL', 'TP', 'RR', 'SL %', 'TP %', 'Sharpe', 'Sortino', 'Recovery', 'Calmar', 'Profit Factor', 'Entry Price', 'Exit Price', 'SL Price', 'TP Price']:
                    cell.alignment = align_right
                    cell.number_format = '0.00'
                elif col_name in ['Trades', 'Wins', 'Losses', 'Total Trades', 'Total Winning Trades', 'Total Losing Trades', 'Number of Stocks', 'Value']:
                    cell.alignment = align_right
                    if sheet_name == 'Overall Summary' and row_idx in [6, 7, 8, 9, 10]: # Percentages in summary
                        cell.number_format = '0.00"%"'
                    else:
                        cell.number_format = '#,##0'
                elif col_name in ['Win Rate', 'Net Profit', 'CAGR', 'Drawdown', 'PnL %']:
                    cell.alignment = align_right
                    cell.number_format = '0.00"%"'
                elif col_name in ['Average Hold', 'Average Holding Candles', 'Holding Candles']:
                    cell.alignment = align_right
                    cell.number_format = '0.0'
                elif col_name in ['Holding Minutes', 'Holding Days', 'Holding Time (mins)']:
                    cell.alignment = align_right
                    cell.number_format = '#,##0.00'
                else:
                    cell.alignment = align_left
                    
                if sheet_name == 'Overall Summary' and col_idx == 1:
                    cell.font = bold_data_font
                    
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                val = str(cell.value or '')
                if isinstance(cell.value, float):
                    val = f"{cell.value:.2f}"
                elif isinstance(cell.value, int):
                    val = f"{cell.value:,}"
                max_len = max(max_len, len(val))
            ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
            
        ws.auto_filter.ref = f"A1:{get_column_letter(max_col)}1"
        
    wb.save(OUTPUT_FILE)
    wb.close()
    log.info("Dev Backtest Workbook saved successfully!")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════
def main():
    t_total = time.time()
    log.info("=" * 80)
    log.info("  CHARTINK INSTITUTIONAL DEV BACKTESTING ENGINE")
    log.info("  Config Excel     : %s", CONFIG_EXCEL_PATH)
    log.info("  Start Date       : %s", START_DATE)
    log.info("  Output Workbook  : %s", OUTPUT_FILE)
    log.info("=" * 80)

    # 1. Load stock configurations
    stock_configs = load_stock_configs(CONFIG_EXCEL_PATH)
    symbols = sorted(list(stock_configs.keys()))

    # 2. Build task list
    args_list = []
    for sym in symbols:
        tf = stock_configs[sym]['timeframe']
        htf_path = locate_htf_file(sym, tf)
        m5_path = locate_5min_file(sym)
        if not htf_path:
            log.warning(f"HTF file not found for {sym} ({tf}). Skipping.")
            continue
        if not m5_path:
            log.warning(f"5m file not found for {sym}. Skipping.")
            continue
            
        sl = stock_configs[sym]['sl_pct']
        tp = stock_configs[sym]['tp_pct']
        args_list.append((sym, htf_path, m5_path, sl, tp, tf, START_DATE))

    log.info(f"Prepared {len(args_list)} symbols for backtest processing.")
    if not args_list:
        log.error("No valid symbol files found to process. Exiting.")
        sys.exit(1)

    # 3. Run parallel processing
    metrics_list = []
    trades_list = []
    completed_count = 0
    total_tasks = len(args_list)

    log.info("PHASE 1 — Launching Parallel Worker Processing (stock-by-stock)...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_symbol_worker, args): args[0] for args in args_list}
        
        for future in as_completed(futures):
            sym = futures[future]
            try:
                res = future.result()
                if res:
                    metrics_list.append(res['metrics'])
                    trades_list.extend(res['trades'])
            except Exception as e:
                log.error("Error processing stock %s: %s", sym, e)
                
            completed_count += 1
            if completed_count % 20 == 0 or completed_count == total_tasks:
                log.info("Progress: %d/%d stocks processed (%.1f%%)", 
                          completed_count, total_tasks, (completed_count / total_tasks) * 100)

    if not metrics_list:
        log.error("No backtest results generated. Exiting.")
        sys.exit(1)

    # 4. Generate summary and write to Excel
    log.info("PHASE 2 — Generating output files...")
    df_metrics = pd.DataFrame(metrics_list)
    df_trades = pd.DataFrame(trades_list)
    write_single_workbook(df_metrics, df_trades)

    log.info("=" * 80)
    log.info("  DEV BACKTEST RUN COMPLETED SUCCESSFULLY!")
    log.info("  Total Stocks Processed     : %d", len(metrics_list))
    log.info("  Total Trades Generated     : %d", len(df_trades))
    log.info("  Total Elapsed Run Time     : %.1fs", time.time() - t_total)
    log.info("=" * 80)

if __name__ == "__main__":
    main()
