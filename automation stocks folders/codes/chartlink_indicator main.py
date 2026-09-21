"""
=============================================================================
chartink_volatility_scanner.py
-----------------------------------------------------------------------------
A high-performance Python stock scanner that replicates Chartink conditions:
  1. Volatility Expansion: Range (H-L) > each of the previous 7 candles.
  2. Candle Strength:      Close > Open AND Close > Previous Close.
  3. Volume Filter:        Previous Candle Volume > 10,000.
  4. Trend Filter:         SMA20 > SMA40 > SMA60.
  5. Volume Expansion:     Current Volume > Previous Volume * 1.25.

Configurable TIMEFRAME — all indicators automatically use the selected period:
  Supported values: "1D", "4H", "1H", "30min", "15min", "10min", "5min"

Calculates percentile-based rankings using:
  Rank Score = 0.40 * Percentile(Range Expansion Ratio)
             + 0.30 * Percentile(Volume Expansion Ratio)
             + 0.30 * Percentile(20-Candle Momentum)
Returns the Top 20 stocks and exports them to a styled Excel sheet.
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
logger = logging.getLogger("ChartinkScanner")

# ─────────────────────────────────────────────────────────────────────────────
# 2. CONFIGURATION SECTION
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_DATA_FOLDER = r"f:\stocks data convertor\Data"
if not os.path.exists(DEFAULT_DATA_FOLDER):
    DEFAULT_DATA_FOLDER = r"C:\Stocks"

# ─────────────────────────────────────────────────────────────────────────────
# TIMEFRAME SELECTOR  ← Change only this one variable to switch candle period
# ─────────────────────────────────────────────────────────────────────────────
# Supported values: "1D"  "4H"  "1H"  "30min"  "15min"  "10min"  "5min"
# When set to "1D" the output is identical to the original daily-only version.
TIMEFRAME = "1D"

CONFIG = {
    "DATA_FOLDER": DEFAULT_DATA_FOLDER,
    "OUTPUT_FILE": "scanner_results.xlsx",
    "MAX_WORKERS": 16,            # Number of threads for parallel processing
    "MIN_CANDLES_REQUIRED": 61,   # Minimum candles required for SMA60 + shift(1) on the chosen timeframe
    "TOP_N_RANK": 20,             # Number of top ranked stocks to print in console
    "SCAN_HISTORICAL": True,       # True to scan all dates since START_DATE, False for single date / latest candle only
    "START_DATE": "2021-01-01",    # Starting date for scan
    "SCAN_DATE": None              # Set to a date (e.g. "2026-03-12") to scan that specific day, "LATEST" for latest day, or None for historical scan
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

# Intraday timeframes that require filtering to market hours before resampling
_INTRADAY_TIMEFRAMES = {"4H", "1H", "30min", "15min", "10min", "5min"}


def resample_to_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Resamples a raw intraday or daily OHLCV DataFrame to the requested timeframe.

    Rules
    -----
    * "1D"     → group by calendar date (identical to the original daily path)
    * intraday → filter to NSE market hours (09:15–15:30, Mon–Fri), then resample
                 using standard OHLCV aggregation (first-open, max-high, min-low,
                 last-close, sum-volume) — exactly like professional trading platforms.

    The function is a pure transformation: the input DataFrame is never modified.
    """
    rule = _TF_RESAMPLE_RULES.get(timeframe)

    if timeframe == "1D":
        # ── Daily path: group by date exactly as before ──────────────────────
        # Works whether the source data is already daily OR is intraday 1-min data.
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
    # closed='left' so a 30-min bar starting at 09:15 includes [09:15, 09:44]
    ohlcv = df.resample(rule, label='left', closed='left').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        volume=('volume', 'sum')
    )

    # Drop incomplete bars (those outside 09:15–15:30 produced by resample edges)
    ohlcv = ohlcv.between_time('09:15', '15:30')

    # Drop bars with no trades (volume == 0 means the exchange was closed)
    ohlcv = ohlcv[ohlcv['volume'] > 0]
    ohlcv.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)

    return ohlcv


# ─────────────────────────────────────────────────────────────────────────────
# 4. TECHNICAL INDICATORS & CONDITIONS (FULLY VECTORIZED)
# ─────────────────────────────────────────────────────────────────────────────
def calculate_indicators(df_daily: pd.DataFrame) -> pd.DataFrame:  # name kept for backward compat
    """
    Computes all technical indicators on a daily OHLCV DataFrame in a fully vectorized manner.
    """
    df = df_daily.copy()
    
    # 1. Daily Candle Range
    df['range'] = df['high'] - df['low']
    
    # 2. Volatility Expansion: max range of the previous 7 days
    # Range must be greater than each of the previous 7 days (i.e. shifts 1 to 7)
    df['prev_7_ranges_max'] = df['range'].shift(1).rolling(7).max()
    df['cond_vol_exp'] = df['range'] > df['prev_7_ranges_max']
    
    # 3. Daily Strength: Close > Open AND Close > Previous Close
    df['cond_daily_strength'] = (df['close'] > df['open']) & (df['close'] > df['close'].shift(1))
    
    # 4. Volume Filter: Previous Day Volume > 10,000
    df['cond_volume_filter'] = df['volume'].shift(1) > 10000
    
    # 5. Trend Filter: SMA20 > SMA40 AND SMA40 > SMA60
    df['sma20'] = df['close'].rolling(20).mean()
    df['sma40'] = df['close'].rolling(40).mean()
    df['sma60'] = df['close'].rolling(60).mean()
    df['cond_trend_filter'] = (df['sma20'] > df['sma40']) & (df['sma40'] > df['sma60'])
    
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
    # Range Expansion Ratio = Today Range / max(previous 7 days ranges)
    df['range_exp_ratio'] = df['range'] / df['prev_7_ranges_max'].replace(0, np.nan)
    df['range_exp_ratio'] = df['range_exp_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    # Volume Expansion Ratio = Today Volume / Previous Day Volume
    df['vol_exp_ratio'] = df['volume'] / df['volume'].shift(1).replace(0, np.nan)
    df['vol_exp_ratio'] = df['vol_exp_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    # 20-Day Momentum = (Close - Close_20_Days_Ago) / Close_20_Days_Ago
    df['mom_20_ratio'] = (df['close'] - df['close'].shift(20)) / df['close'].shift(20).replace(0, np.nan)
    df['mom_20_ratio'] = df['mom_20_ratio'].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Range Expansion % (compared to previous day range)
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
    configured TIMEFRAME using resample_to_timeframe(), calculates indicators,
    and returns all metrics matching the scan conditions.
    """
    try:
        # Extract symbol from filename (e.g., RELIANCE_minute.parquet -> RELIANCE)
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
            
        # ── Resample raw data to the configured TIMEFRAME ────────────────────
        # resample_to_timeframe() handles both intraday and daily source data
        # and produces proper OHLCV candles for whatever period is selected.
        df_daily = resample_to_timeframe(df, TIMEFRAME)

        if df_daily.empty:
            return []

        # Clean numeric values
        cols_to_numeric = ['open', 'high', 'low', 'close', 'volume']
        for c in cols_to_numeric:
            if c in df_daily.columns:
                df_daily[c] = pd.to_numeric(df_daily[c], errors='coerce')
        df_daily.dropna(subset=cols_to_numeric, inplace=True)

        # Verify enough candles are available for SMA60 + lookback
        if len(df_daily) < CONFIG["MIN_CANDLES_REQUIRED"]:
            return []
            
        # Run vectorized indicator script
        df_indicators = calculate_indicators(df_daily)
        
        results = []
        start_date = pd.to_datetime(CONFIG.get("START_DATE", "2021-01-01"))
        resolved_date_str = CONFIG.get("SCAN_DATE_RESOLVED")

        # For intraday timeframes, the "date" label on each bar is a full datetime.
        # We normalise the target date lookup so SCAN_DATE still works as expected.
        if resolved_date_str:
            target_date = pd.to_datetime(resolved_date_str)
            # For intraday TFs, match any bar whose *date portion* equals the target
            if TIMEFRAME == "1D":
                mask = df_indicators.index == target_date
            else:
                mask = df_indicators.index.normalize() == target_date.normalize()
            matched = df_indicators[mask]
            if matched.empty:
                pass
            else:
                # Use the last bar of that day that fired a signal (if any)
                signal_rows = matched[matched['signal']]
                if not signal_rows.empty:
                    row = signal_rows.iloc[-1]
                    bar_label = row.name.strftime('%Y-%m-%d %H:%M') if TIMEFRAME != "1D" else resolved_date_str
                    results.append({
                        'Symbol': symbol,
                        'Date': bar_label,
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
                    })
        elif CONFIG.get("SCAN_HISTORICAL", False):
            # Find all matching signals since START_DATE
            df_signals = df_indicators[(df_indicators.index >= start_date) & df_indicators['signal']]

            date_fmt = '%Y-%m-%d %H:%M' if TIMEFRAME != "1D" else '%Y-%m-%d'
            for date, row in df_signals.iterrows():
                results.append({
                    'Symbol': symbol,
                    'Date': date.strftime(date_fmt),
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
                })
        else:
            # Check only the latest candle
            latest_row = df_indicators.iloc[-1]
            latest_date = df_indicators.index[-1]

            date_fmt = '%Y-%m-%d %H:%M' if TIMEFRAME != "1D" else '%Y-%m-%d'
            if latest_row['signal'] and latest_date >= start_date:
                results.append({
                    'Symbol': symbol,
                    'Date': latest_date.strftime(date_fmt),
                    'Close': float(latest_row['close']),
                    'Volume': int(latest_row['volume']),
                    "Today's Range": float(latest_row['range']),
                    'Range Expansion %': float(latest_row['range_exp_pct']),
                    'Volume Expansion %': float(latest_row['vol_exp_pct']),
                    'SMA20': float(latest_row['sma20']),
                    'SMA40': float(latest_row['sma40']),
                    'SMA60': float(latest_row['sma60']),
                    'range_exp_ratio': float(latest_row['range_exp_ratio']),
                    'vol_exp_ratio': float(latest_row['vol_exp_ratio']),
                    'mom_20_ratio': float(latest_row['mom_20_ratio'])
                })
                
        return results
            
    except Exception as e:
        # Fail silently for individual file anomalies to avoid halting the engine
        pass
        
    return []

def get_global_latest_date(data_folder: str) -> str:
    """
    Scans a few stock files to determine the global latest date in the dataset.
    """
    files = glob.glob(os.path.join(data_folder, "*.parquet")) + glob.glob(os.path.join(data_folder, "*.csv"))
    if not files:
        return None
        
    latest_dates = []
    # Check up to 5 files to find the maximum latest date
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
    
    # Locate all Parquet and CSV files in the folder
    parquet_files = glob.glob(os.path.join(data_folder, "*.parquet"))
    csv_files = glob.glob(os.path.join(data_folder, "*.csv"))
    
    # Deduplicate files (if both CSV and Parquet exist for a symbol, prefer Parquet)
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
    
    # Execute scan parallelly across files
    workers = CONFIG["MAX_WORKERS"]
    logger.info(f"Spawning ThreadPoolExecutor with {workers} workers...")
    
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Submit tasks
        futures = {executor.submit(scan_single_file, f): f for f in all_files}
        
        # Display progress using tqdm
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
        
    # Convert list of matches to a DataFrame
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
        # Keep all matching records for the specific date or historical run
        df_top_n = df_results.copy()
    else:
        # Keep only Top N for generic daily latest run
        df_top_n = df_results.head(CONFIG["TOP_N_RANK"]).copy()
    
    # Keep only the requested columns in the final output
    cols_to_keep = [
        'Symbol', 'Date', 'Close', 'Volume', "Today's Range",
        'Range Expansion %', 'Volume Expansion %', 'SMA20', 'SMA40', 'SMA60'
    ]
    
    return df_top_n[cols_to_keep]

# ─────────────────────────────────────────────────────────────────────────────
# 7. STYLED EXCEL EXPORT (PREMIUM INSTITUTIONAL STYLING)
# ─────────────────────────────────────────────────────────────────────────────
def save_and_style_excel(df: pd.DataFrame, output_path: str):
    """
    Saves the final DataFrame to Excel and applies a stunning, professional dark slate
    styling using openpyxl (Segoe UI font, Slate header, zebra rows, right-aligned numbers).
    Wraps both the write and formatting process in a retry loop to tolerate open file locks.
    """
    logger.info(f"Exporting results to Excel: {output_path}")
    
    success = False
    current_path = output_path
    
    for attempt in range(1, 6):
        try:
            # Write to Excel
            df.to_excel(current_path, index=False)
            
            # Load workbook for styling
            wb = openpyxl.load_workbook(current_path)
            ws = wb.active
            ws.title = "Scanner Matches"
            
            # Styling variables (Modern Slate Palette)
            header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid") # Tailwind Slate 800
            alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid") # Tailwind Slate 50
            normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
            
            header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
            data_font = Font(name="Segoe UI", size=10, color="1E293B")
            
            align_center = Alignment(horizontal="center", vertical="center")
            align_right = Alignment(horizontal="right", vertical="center")
            
            thin_border_side = Side(style='thin', color='E2E8F0') # Tailwind Slate 200
            cell_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
            
            # Freeze the top header row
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
                    
                    # Formats and alignments
                    if col_name in ['Symbol', 'Date']:
                        cell.alignment = align_center
                    elif col_name in ['Close', "Today's Range", 'SMA20', 'SMA40', 'SMA60']:
                        cell.alignment = align_right
                        cell.number_format = '#,##0.00'
                    elif col_name in ['Volume']:
                        cell.alignment = align_right
                        cell.number_format = '#,##0'
                    elif col_name in ['Range Expansion %', 'Volume Expansion %']:
                        cell.alignment = align_right
                        cell.number_format = '+0.00%;-0.00%;0.00%'  # Shows clear positive/negative trends
                        
                        # Convert raw percentages to fractional formats for excel display
                        if isinstance(cell.value, (int, float)):
                            cell.value = cell.value / 100.0
                            
            # Auto-adjust column widths based on cell text length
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
            logger.warning(f"[Attempt {attempt}/5] File {current_path} is currently locked or open in Excel: {e}")
            if attempt < 5:
                logger.info("Retrying in 3 seconds...")
                time.sleep(3)
                
    if not success:
        # Fallback to unique name if locked
        fallback_path = output_path.replace(".xlsx", f"_fallback_{int(time.time())}.xlsx")
        logger.error(f"Failed to overwrite {output_path} after 5 attempts. Saving fallback copy to: {fallback_path}")
        try:
            df.to_excel(fallback_path, index=False)
            wb = openpyxl.load_workbook(fallback_path)
            ws = wb.active
            ws.title = "Scanner Matches"
            
            # Simple column header styling for fallback to ensure usability
            for col_idx in range(1, ws.max_column + 1):
                ws.cell(row=1, column=col_idx).font = Font(bold=True)
                
            wb.save(fallback_path)
            wb.close()
            logger.info("Excel fallback save completed successfully.")
        except Exception as fallback_err:
            logger.error(f"Fallback save failed: {fallback_err}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 80)
    logger.info("  CHARTINK STRATEGY REPLICA SCANNER  |  VOLATILITY & MOMENTUM EXPANSION")
    logger.info(f"  TIMEFRAME : {TIMEFRAME}")
    logger.info("=" * 80)
    
    data_folder = CONFIG["DATA_FOLDER"]
    
    if not os.path.exists(data_folder):
        logger.error(f"Data folder '{data_folder}' does not exist! Please check configuration.")
        return
        
    # Run the scanner
    df_all_matches = run_scanner(data_folder)
    
    if df_all_matches.empty:
        logger.warning("No stocks satisfied all Chartink scanner conditions.")
        # Create an empty template Excel file
        cols = [
            'Symbol', 'Date', 'Close', 'Volume', "Today's Range",
            'Range Expansion %', 'Volume Expansion %', 'SMA20', 'SMA40', 'SMA60'
        ]
        df_empty = pd.DataFrame(columns=cols)
        
        # Safe save for empty template as well
        for attempt in range(1, 6):
            try:
                df_empty.to_excel(CONFIG["OUTPUT_FILE"], index=False)
                logger.info(f"Saved empty template spreadsheet to {CONFIG['OUTPUT_FILE']}.")
                break
            except Exception as e:
                time.sleep(2)
        return
        
    # Log Ranked console table (Show Top 20 overall if historical, or all if fewer/single day)
    if CONFIG.get("SCAN_DATE_RESOLVED"):
        display_limit = len(df_all_matches)
        logger.info("\n" + "=" * 85 + "\n" + f"  DISPLAYING ALL MATCHES FOR {CONFIG['SCAN_DATE_RESOLVED']} (Total {display_limit})" + "\n" + "=" * 85)
    else:
        display_limit = min(len(df_all_matches), CONFIG["TOP_N_RANK"])
        logger.info("\n" + "=" * 85 + "\n" + f"  DISPLAYING TOP {display_limit} MATCHES (Sorted by Percentile-based Rank Score)" + "\n" + "=" * 85)
    
    # Format table for print
    print_df = df_all_matches.head(display_limit).copy()
    # Format percentages and columns for CLI display
    print_df['Range Expansion %'] = print_df['Range Expansion %'].apply(lambda x: f"{x:+.2f}%")
    print_df['Volume Expansion %'] = print_df['Volume Expansion %'].apply(lambda x: f"{x:+.2f}%")
    print_df['Close'] = print_df['Close'].apply(lambda x: f"{x:,.2f}")
    print_df['Volume'] = print_df['Volume'].apply(lambda x: f"{x:,}")
    
    print(tabulate(print_df, headers='keys', tablefmt='psql', showindex=False))
    print("=" * 85 + "\n")
    
    # Save the output to Excel and style it (saves all matches to Excel)
    save_and_style_excel(df_all_matches, CONFIG["OUTPUT_FILE"])
    
    logger.info(f"Process complete! Output results (Total {len(df_all_matches)} rows) saved in: {CONFIG['OUTPUT_FILE']}")

if __name__ == "__main__":
    main()