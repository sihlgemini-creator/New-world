"""
=============================================================================
chartink_volatility_scanner_short.py
-----------------------------------------------------------------------------
A high-performance Python stock scanner that replicates Chartink conditions,
mirrored for SHORT/SELL trades:
  1. Volatility Expansion: Range (H-L) > each of the previous 7 candles.
  2. Candle Strength:      Close < Open AND Close < Previous Close.
  3. Volume Filter:        Previous Candle Volume > 10,000.
  4. Trend Filter:         SMA20 < SMA40 < SMA60.
  5. Volume Expansion:     Current Volume > Previous Volume * 1.25.

Intraday TIMEFRAME - switches candle period dynamically:
  Supported values: "1D", "4H", "1H", "30min", "15min", "10min", "5min"
  (1H is highly recommended based on backtest results with fixed 1.0% SL/TP)

Calculates percentile-based rankings using:
  Rank Score = 0.40 * Percentile(Range Expansion Ratio)
             + 0.30 * Percentile(Volume Expansion Ratio)
             + 0.30 * Percentile(Bearish 20-Candle Momentum)
Returns the Top 20 stocks and exports them to a styled Excel sheet
with exact 1:1 Risk-Reward execution levels (Entry, Stop Loss, Target Profit).
============================================================================="""

import os
import time
import glob
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from tqdm import tqdm
from tabulate import tabulate

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ChartinkShortScanner")

# ─────────────────────────────────────────────────────────────────────────────
# 2. CONFIGURATION SECTION
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_DATA_FOLDER = r"e:\automation stocks folders\data\stock data"
if not os.path.exists(DEFAULT_DATA_FOLDER):
    DEFAULT_DATA_FOLDER = r"f:\stocks data convertor\Data"
if not os.path.exists(DEFAULT_DATA_FOLDER):
    DEFAULT_DATA_FOLDER = r"C:\Stocks"

# ─────────────────────────────────────────────────────────────────────────────
# TIMEFRAME SELECTOR  ← Change only this one variable to switch candle period
# ─────────────────────────────────────────────────────────────────────────────
# Supported values: "1D"  "4H"  "1H"  "30min"  "15min"  "10min"  "5min"
# 1H and 30min are shown to produce the highest profit factors and win rates in backtests.
TIMEFRAME = "1H"

CONFIG = {
    "DATA_FOLDER": DEFAULT_DATA_FOLDER,
    "OUTPUT_FILE": "scanner_results_short.xlsx",
    "MAX_WORKERS": 16,            # Number of threads for parallel processing
    "MIN_CANDLES_REQUIRED": 61,   # Minimum candles required for SMA60 + shift(1) on the chosen timeframe
    "TOP_N_RANK": 20,             # Number of top ranked stocks to print in console
    "SCAN_HISTORICAL": True,       # True to scan all dates since START_DATE, False for single date / latest candle only
    "START_DATE": "2021-01-01",    # Starting date for scan
    "SCAN_DATE": None,             # Set to a date (e.g. "2026-03-12") to scan that specific day, "LATEST" for latest day, or None for historical scan
    
    # ── RISK-REWARD CONFIGURATION (1:1 Ratio) ──
    "RR_MODE": "fixed_pct",        # Options: "fixed_pct" (fixed percentage) or "candle_high" (signal candle high)
    "RR_PCT": 1.0                  # Stop Loss & Target percentage used when RR_MODE is "fixed_pct"
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. TIMEFRAME RESAMPLING HELPER
# ─────────────────────────────────────────────────────────────────────────────
# Maps user-friendly timeframe strings to pandas resample / groupby rules.
_TF_RESAMPLE_RULES = {
    "1D"   : None,          # No intraday resampling needed for daily data
    "4H"   : "4h",
    "1H"   : "1h",
    "30min": "30min",
    "15min": "15min",
    "10min": "10min",
    "5min" : "5min",
}

def resample_to_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Resamples a raw intraday or daily OHLCV DataFrame to the requested timeframe.
    The function is a pure transformation: the input DataFrame is never modified.
    """
    rule = _TF_RESAMPLE_RULES.get(timeframe)

    if timeframe == "1D":
        # ── Daily path: group by date exactly as before ──────────────────────
        is_intraday = df.index.to_series().diff().dropna().median() < pd.Timedelta(hours=2)
        if is_intraday:
            df = df[df.index.dayofweek < 5]
            df = df.between_time('09:15', '15:30')
            if df.empty:
                return df
            return df.groupby(df.index.normalize()).agg(
                open=('open', 'first'),
                high=('high', 'max'),
                low=('low', 'min'),
                close=('close', 'last'),
                volume=('volume', 'sum')
            )
        else:
            out = df.copy()
            out.index = out.index.normalize()
            return out

    # ── Intraday path ─────────────────────────────────────────────────────────
    if rule is None:
        raise ValueError(f"Unsupported TIMEFRAME: '{timeframe}'. "
                         f"Choose from: {list(_TF_RESAMPLE_RULES.keys())}")

    # Filter to NSE market hours and weekdays
    df = df[df.index.dayofweek < 5]
    df = df.between_time('09:15', '15:30')
    if df.empty:
        return df

    # Resample: anchor each bar to the *start* of the interval (label='left')
    ohlcv = df.resample(rule, origin='start_day', offset='15min', label='left', closed='left').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        volume=('volume', 'sum')
    )

    # Drop incomplete resample edge bars outside NSE hours
    ohlcv = ohlcv.between_time('09:15', '15:29')

    # Drop bars with no volume
    ohlcv = ohlcv[ohlcv['volume'] > 0]
    ohlcv.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)

    return ohlcv


# ─────────────────────────────────────────────────────────────────────────────
# 4. TECHNICAL INDICATORS & CONDITIONS (FULLY VECTORIZED)
# ─────────────────────────────────────────────────────────────────────────────
def calculate_indicators(df_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all technical indicators on a daily OHLCV DataFrame in a fully vectorized manner.
    """
    df = df_daily.copy()
    
    # 1. Daily Candle Range
    df['range'] = df['high'] - df['low']
    
    # 2. Volatility Expansion: max range of the previous 7 days
    df['prev_7_ranges_max'] = df['range'].shift(1).rolling(7).max()
    df['cond_vol_exp'] = df['range'] > df['prev_7_ranges_max']
    
    # 3. Daily Strength: Close < Open AND Close < Previous Close
    df['cond_daily_strength'] = (df['close'] < df['open']) & (df['close'] < df['close'].shift(1))
    
    # 4. Volume Filter: Previous Day Volume > 10,000
    df['cond_volume_filter'] = df['volume'].shift(1) > 10000
    
    # 5. Trend Filter: SMA20 < SMA40 AND SMA40 < SMA60 (Bearish trend)
    df['sma20'] = df['close'].rolling(20).mean()
    df['sma40'] = df['close'].rolling(40).mean()
    df['sma60'] = df['close'].rolling(60).mean()
    df['cond_trend_filter'] = (df['sma20'] < df['sma40']) & (df['sma40'] < df['sma60'])
    
    # 6. Volume Expansion: Today Volume > Previous Volume * 1.25
    df['cond_volume_exp'] = df['volume'] > df['volume'].shift(1) * 1.25
    
    # Master Signal: True only when all 5 conditions are satisfied
    df['signal'] = (
        df['cond_vol_exp'] &
        df['cond_daily_strength'] &
        df['cond_volume_filter'] &
        df['cond_trend_filter'] &
        df['cond_volume_exp']
    )
    
    # 7. Ranking Indicators (to be percentile ranked dynamically across stocks)
    df['range_exp_ratio'] = df['range'] / df['prev_7_ranges_max'].replace(0, np.nan)
    df['range_exp_ratio'] = df['range_exp_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    df['vol_exp_ratio'] = df['volume'] / df['volume'].shift(1).replace(0, np.nan)
    df['vol_exp_ratio'] = df['vol_exp_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    # 20-Day Momentum = (Close_20_Days_Ago - Close) / Close_20_Days_Ago
    df['mom_20_ratio'] = (df['close'].shift(20) - df['close']) / df['close'].shift(20).replace(0, np.nan)
    df['mom_20_ratio'] = df['mom_20_ratio'].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Range Expansion %
    df['range_exp_pct'] = (df['range'] / df['range'].shift(1).replace(0, np.nan) - 1.0) * 100.0
    df['range_exp_pct'] = df['range_exp_pct'].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Volume Expansion %
    df['vol_exp_pct'] = (df['vol_exp_ratio'] - 1.0) * 100.0
    
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 5. SINGLE FILE SCANNER ENGINE (ROBUST PARSING & MULTI-TIMEFRAME HANDLING)
# ─────────────────────────────────────────────────────────────────────────────
def scan_single_file(file_path: str) -> list:
    """
    Parses a single stock file (CSV or Parquet), resamples to the globally
    configured TIMEFRAME, calculates indicators, generates 1:1 entry, SL, TP levels,
    and returns all metrics matching the scan conditions.
    """
    try:
        # Extract symbol from filename
        filename = os.path.basename(file_path)
        symbol = filename.split('_')[0]
        if '_' not in filename:
            symbol = os.path.splitext(filename)[0]
            
        # Load file dynamically based on extension
        if file_path.endswith('.parquet'):
            df = pd.read_parquet(file_path)
        elif file_path.endswith('.csv'):
            df = pd.read_csv(file_path, low_memory=False)
        else:
            return []
            
        if df.empty:
            return []
            
        # Standardize column headers to lowercase
        df.columns = [c.lower() for c in df.columns]
        
        # Identify date/time column
        time_col = None
        for col in ['date', 'datetime', 'time', 'timestamp']:
            if col in df.columns:
                time_col = col
                break
                
        if time_col is None:
            if isinstance(df.index, pd.DatetimeIndex):
                pass
            else:
                return []
        else:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
            df.dropna(subset=[time_col], inplace=True)
            df.set_index(time_col, inplace=True)
            
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep='last')]
        
        if len(df) < 2:
            return []
            
        # Resample raw data to the configured TIMEFRAME
        df_daily = resample_to_timeframe(df, TIMEFRAME)

        if df_daily.empty:
            return []

        # Clean numeric values
        cols_to_numeric = ['open', 'high', 'low', 'close', 'volume']
        for c in cols_to_numeric:
            if c in df_daily.columns:
                df_daily[c] = pd.to_numeric(df_daily[c], errors='coerce')
        df_daily.dropna(subset=cols_to_numeric, inplace=True)

        # Verify enough candles are available
        if len(df_daily) < CONFIG["MIN_CANDLES_REQUIRED"]:
            return []
            
        # Run vectorized indicator script
        df_indicators = calculate_indicators(df_daily)
        
        results = []
        start_date = pd.to_datetime(CONFIG.get("START_DATE", "2021-01-01"))
        resolved_date_str = CONFIG.get("SCAN_DATE_RESOLVED")

        # Row building helper function
        def build_row_dict(row, idx, timestamp_label):
            # Calculate Entry Price (Open of the next candle in history, or Close of current if latest)
            if idx < len(df_indicators) - 1:
                entry_price = float(df_indicators['open'].iloc[idx + 1])
            else:
                entry_price = float(row['close'])
                
            # Calculate 1:1 SL & TP
            if CONFIG["RR_MODE"] == "fixed_pct":
                sl_val = entry_price * (1.0 + CONFIG["RR_PCT"] / 100.0)
                tp_val = entry_price * (1.0 - CONFIG["RR_PCT"] / 100.0)
            else:  # candle_high
                sl_val = float(row['high'])
                if sl_val <= entry_price:
                    sl_val = entry_price * 1.01
                tp_val = entry_price - (sl_val - entry_price)
                
            return {
                'Symbol': symbol,
                'Date': timestamp_label,
                'Entry Price': entry_price,
                'Stop Loss (SL)': sl_val,
                'Target Profit (TP)': tp_val,
                'RR': '1:1',
                'Close': float(row['close']),
                'Volume': int(row['volume']),
                "Today's Range": float(row['range']),
                'Range Expansion %': float(row['range_exp_pct']),
                'Volume Expansion %': float(row['vol_exp_pct']),
                'SMA20': float(row['sma20']),
                'SMA40': float(row['sma40']),
                'SMA60': float(row['sma60']),
                'range_exp_ratio': float(row['range_exp_ratio']),
                'vol_exp_ratio': float(row['vol_exp_ratio']),
                'mom_20_ratio': float(row['mom_20_ratio'])
            }

        if resolved_date_str:
            target_date = pd.to_datetime(resolved_date_str)
            if TIMEFRAME == "1D":
                mask = df_indicators.index == target_date
            else:
                mask = df_indicators.index.normalize() == target_date.normalize()
            matched = df_indicators[mask]
            if not matched.empty:
                signal_rows = matched[matched['signal']]
                if not signal_rows.empty:
                    # Use last candle of the day that triggered the signal
                    row = signal_rows.iloc[-1]
                    idx = df_indicators.index.get_loc(row.name)
                    bar_label = row.name.strftime('%Y-%m-%d %H:%M') if TIMEFRAME != "1D" else resolved_date_str
                    results.append(build_row_dict(row, idx, bar_label))
        elif CONFIG.get("SCAN_HISTORICAL", False):
            # Find all matching signals since START_DATE
            df_signals = df_indicators[(df_indicators.index >= start_date) & df_indicators['signal']]
            date_fmt = '%Y-%m-%d %H:%M' if TIMEFRAME != "1D" else '%Y-%m-%d'
            for date, row in df_signals.iterrows():
                idx = df_indicators.index.get_loc(date)
                results.append(build_row_dict(row, idx, date.strftime(date_fmt)))
        else:
            # Check only the latest candle
            latest_row = df_indicators.iloc[-1]
            latest_date = df_indicators.index[-1]
            date_fmt = '%Y-%m-%d %H:%M' if TIMEFRAME != "1D" else '%Y-%m-%d'
            if latest_row['signal'] and latest_date >= start_date:
                idx = len(df_indicators) - 1
                results.append(build_row_dict(latest_row, idx, latest_date.strftime(date_fmt)))
                
        return results
            
    except Exception as e:
        pass
        
    return []

def get_global_latest_date(data_folder: str) -> str:
    """Scans a few stock files to determine the global latest date in the dataset."""
    files = glob.glob(os.path.join(data_folder, "*.parquet")) + glob.glob(os.path.join(data_folder, "*.csv"))
    if not files:
        return None
        
    latest_dates = []
    for f in files[:5]:
        try:
            if f.endswith('.parquet'):
                try:
                    df = pd.read_parquet(f, columns=['date'])
                except Exception:
                    try:
                        df = pd.read_parquet(f, columns=['datetime'])
                    except Exception:
                        df = pd.read_parquet(f)
            else:
                df = pd.read_csv(f, nrows=100)
            
            if df.empty:
                continue
                
            df.columns = [c.lower() for c in df.columns]
            time_col = None
            for col in ['date', 'datetime', 'time', 'timestamp']:
                if col in df.columns:
                    time_col = col
                    break
            if time_col:
                latest_dates.append(pd.to_datetime(df[time_col]).max())
        except Exception:
            pass
            
    if latest_dates:
        return max(latest_dates).strftime('%Y-%m-%d')
    return None

# ─────────────────────────────────────────────────────────────────────────────
# 6. MULTI-THREADED SCANNER ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def run_scanner(data_folder: str) -> pd.DataFrame:
    """
    Scans all stock files in the given directory using ThreadPoolExecutor for speed,
    filters candidates, ranks them using the percentile rank formula, and returns matching candidates.
    """
    logger.info(f"Scanning directory: {data_folder}")
    
    parquet_files = glob.glob(os.path.join(data_folder, "*.parquet"))
    csv_files = glob.glob(os.path.join(data_folder, "*.csv"))
    
    # Deduplicate files (prefer Parquet over CSV)
    parquet_symbols = {os.path.splitext(os.path.basename(f))[0].split('_')[0] for f in parquet_files}
    filtered_csv = [f for f in csv_files if os.path.splitext(os.path.basename(f))[0].split('_')[0] not in parquet_symbols]
    all_files = parquet_files + filtered_csv
    
    # Resolve scan date settings
    scan_date_str = CONFIG.get("SCAN_DATE")
    if scan_date_str == "LATEST":
        resolved_date = get_global_latest_date(data_folder)
        logger.info(f"Resolved 'LATEST' scan date to: {resolved_date}")
        CONFIG["SCAN_DATE_RESOLVED"] = resolved_date
    elif scan_date_str:
        CONFIG["SCAN_DATE_RESOLVED"] = pd.to_datetime(scan_date_str).strftime('%Y-%m-%d')
        logger.info(f"Scan date configured to: {CONFIG['SCAN_DATE_RESOLVED']}")
    else:
        CONFIG["SCAN_DATE_RESOLVED"] = None
    
    if not all_files:
        logger.error(f"No CSV or Parquet data files found in {data_folder}!")
        return pd.DataFrame()
        
    logger.info(f"Found {len(all_files)} total stock files to analyze.")
    
    matched_stocks = []
    
    workers = CONFIG["MAX_WORKERS"]
    logger.info(f"Spawning ThreadPoolExecutor with {workers} workers...")
    
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(scan_single_file, f): f for f in all_files}
        
        with tqdm(total=len(all_files), desc="Scanning Stocks", unit="file") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result:
                    matched_stocks.extend(result)
                pbar.update(1)
                
    elapsed = time.time() - start_time
    logger.info(f"Scan complete in {elapsed:.2f} seconds. Found {len(matched_stocks)} signals matching all conditions.")
    
    if not matched_stocks:
        return pd.DataFrame()
        
    df_results = pd.DataFrame(matched_stocks)
    
    # Calculate percentile-based ranking scores dynamically across matches
    df_results['range_score'] = df_results['range_exp_ratio'].rank(pct=True)
    df_results['volume_score'] = df_results['vol_exp_ratio'].rank(pct=True)
    df_results['momentum_score'] = df_results['mom_20_ratio'].rank(pct=True)
    
    # Rank Score formula: 40% range + 30% volume + 30% momentum percentile ranks
    df_results['Rank Score'] = (
        0.40 * df_results['range_score'] +
        0.30 * df_results['volume_score'] +
        0.30 * df_results['momentum_score']
    )
    
    # Sort highest to lowest by Rank Score
    df_results.sort_values(by='Rank Score', ascending=False, inplace=True)
    df_results.reset_index(drop=True, inplace=True)
    
    if CONFIG.get("SCAN_DATE_RESOLVED") or CONFIG.get("SCAN_HISTORICAL", False):
        df_top_n = df_results.copy()
    else:
        df_top_n = df_results.head(CONFIG["TOP_N_RANK"]).copy()
    
    # Keep only the requested columns in the final output
    cols_to_keep = [
        'Symbol', 'Date', 'Entry Price', 'Stop Loss (SL)', 'Target Profit (TP)', 'RR',
        'Close', 'Volume', "Today's Range", 'Range Expansion %', 'Volume Expansion %',
        'SMA20', 'SMA40', 'SMA60'
    ]
    
    return df_top_n[cols_to_keep]

# ─────────────────────────────────────────────────────────────────────────────
# 7. STYLED EXCEL EXPORT (PREMIUM INSTITUTIONAL STYLING)
# ─────────────────────────────────────────────────────────────────────────────
def save_and_style_excel(df: pd.DataFrame, output_path: str):
    """
    Saves the final DataFrame to Excel and applies styled headers, borders,
    zebra row highlights, and alignments to execution levels.
    """
    logger.info(f"Exporting results to Excel: {output_path}")
    
    success = False
    current_path = output_path
    
    for attempt in range(1, 6):
        try:
            df.to_excel(current_path, index=False)
            
            wb = openpyxl.load_workbook(current_path)
            ws = wb.active
            ws.title = "Scanner Matches"
            
            # Styling variables (Modern Dark Slate Palette)
            header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
            alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
            normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
            
            header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
            data_font = Font(name="Segoe UI", size=10, color="1E293B")
            level_font = Font(name="Segoe UI", size=10, bold=True, color="0F172A") # Bold entry levels
            
            align_center = Alignment(horizontal="center", vertical="center")
            align_right = Alignment(horizontal="right", vertical="center")
            
            thin_border_side = Side(style='thin', color='E2E8F0')
            cell_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
            
            ws.freeze_panes = "A2"
            ws.row_dimensions[1].height = 28
            
            max_col = ws.max_column
            headers = [ws.cell(1, c).value for c in range(1, max_col + 1)]
            
            # Style Header Row
            for col_idx in range(1, max_col + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = align_center
                cell.border = cell_border
                
            # Style Data Rows
            for row_idx in range(2, ws.max_row + 1):
                ws.row_dimensions[row_idx].height = 20
                row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
                
                for col_idx in range(1, max_col + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.fill = row_fill
                    cell.font = data_font
                    cell.border = cell_border
                    
                    col_name = headers[col_idx - 1]
                    
                    # Highlight execution target levels
                    if col_name in ['Entry Price', 'Stop Loss (SL)', 'Target Profit (TP)']:
                        cell.font = level_font
                        
                    # Formats and alignments
                    if col_name in ['Symbol', 'Date', 'RR']:
                        cell.alignment = align_center
                    elif col_name in ['Entry Price', 'Stop Loss (SL)', 'Target Profit (TP)', 'Close', "Today's Range", 'SMA20', 'SMA40', 'SMA60']:
                        cell.alignment = align_right
                        cell.number_format = '#,##0.00'
                    elif col_name in ['Volume']:
                        cell.alignment = align_right
                        cell.number_format = '#,##0'
                    elif col_name in ['Range Expansion %', 'Volume Expansion %']:
                        cell.alignment = align_right
                        cell.number_format = '+0.00%;-0.00%;0.00%'
                        if isinstance(cell.value, (int, float)):
                            cell.value = cell.value / 100.0
                            
            # Auto-adjust column widths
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
                
            wb.save(current_path)
            wb.close()
            logger.info("Excel formatting and save completed successfully.")
            success = True
            break
            
        except Exception as e:
            logger.warning(f"[Attempt {attempt}/5] File {current_path} is locked: {e}")
            if attempt < 5:
                time.sleep(3)
                
    if not success:
        fallback_path = output_path.replace(".xlsx", f"_fallback_{int(time.time())}.xlsx")
        logger.error(f"Failed to overwrite. Saving fallback copy to: {fallback_path}")
        try:
            df.to_excel(fallback_path, index=False)
            wb = openpyxl.load_workbook(fallback_path)
            ws = wb.active
            ws.title = "Scanner Matches"
            for col_idx in range(1, ws.max_column + 1):
                ws.cell(row=1, column=col_idx).font = Font(bold=True)
            wb.save(fallback_path)
            wb.close()
        except Exception as fallback_err:
            logger.error(f"Fallback save failed: {fallback_err}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 80)
    logger.info("  CHARTINK STRATEGY REPLICA SHORT SCANNER  |  VOLATILITY & MOMENTUM EXPANSION")
    logger.info(f"  TIMEFRAME : {TIMEFRAME}")
    logger.info(f"  RISK-REWARD LEVEL SETUP: 1:1 SHORT ({CONFIG['RR_MODE'].upper()})")
    logger.info("=" * 80)
    
    data_folder = CONFIG["DATA_FOLDER"]
    
    if not os.path.exists(data_folder):
        logger.error(f"Data folder '{data_folder}' does not exist! Please check configuration.")
        return
        
    df_all_matches = run_scanner(data_folder)
    
    if df_all_matches.empty:
        logger.warning("No stocks satisfied all Chartink scanner conditions.")
        cols = [
            'Symbol', 'Date', 'Entry Price', 'Stop Loss (SL)', 'Target Profit (TP)', 'RR',
            'Close', 'Volume', "Today's Range", 'Range Expansion %', 'Volume Expansion %',
            'SMA20', 'SMA40', 'SMA60'
        ]
        df_empty = pd.DataFrame(columns=cols)
        
        for attempt in range(1, 6):
            try:
                df_empty.to_excel(CONFIG["OUTPUT_FILE"], index=False)
                logger.info(f"Saved empty template spreadsheet to {CONFIG['OUTPUT_FILE']}.")
                break
            except Exception:
                time.sleep(2)
        return
        
    # Log Table to Console
    if CONFIG.get("SCAN_DATE_RESOLVED"):
        display_limit = len(df_all_matches)
        logger.info("\n" + "=" * 125 + "\n" + f"  DISPLAYING ALL MATCHES FOR {CONFIG['SCAN_DATE_RESOLVED']} (Total {display_limit})" + "\n" + "=" * 125)
    else:
        display_limit = min(len(df_all_matches), CONFIG["TOP_N_RANK"])
        logger.info("\n" + "=" * 125 + "\n" + f"  DISPLAYING TOP {display_limit} MATCHES (Sorted by Percentile-based Rank Score)" + "\n" + "=" * 125)
    
    # Format table for print
    print_df = df_all_matches.head(display_limit).copy()
    print_df['Range Expansion %'] = print_df['Range Expansion %'].apply(lambda x: f"{x:+.2f}%")
    print_df['Volume Expansion %'] = print_df['Volume Expansion %'].apply(lambda x: f"{x:+.2f}%")
    print_df['Entry Price'] = print_df['Entry Price'].apply(lambda x: f"{x:,.2f}")
    print_df['Stop Loss (SL)'] = print_df['Stop Loss (SL)'].apply(lambda x: f"{x:,.2f}")
    print_df['Target Profit (TP)'] = print_df['Target Profit (TP)'].apply(lambda x: f"{x:,.2f}")
    print_df['Close'] = print_df['Close'].apply(lambda x: f"{x:,.2f}")
    print_df['Volume'] = print_df['Volume'].apply(lambda x: f"{x:,}")
    
    print(tabulate(print_df, headers='keys', tablefmt='psql', showindex=False))
    print("=" * 125 + "\n")
    
    # Save styled results Excel
    save_and_style_excel(df_all_matches, CONFIG["OUTPUT_FILE"])
    
    logger.info(f"Process complete! Output results (Total {len(df_all_matches)} rows) saved in: {CONFIG['OUTPUT_FILE']}")

if __name__ == "__main__":
    main()
