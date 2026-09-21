import pandas as pd
import numpy as np
import os
import datetime
from datetime import time, timedelta
from pathlib import Path
import warnings
from numba import njit, prange
import concurrent.futures

warnings.filterwarnings("ignore")

# ================= CONFIGURATION =================
INPUT_TRADES_FILE = r"e:\imp files\vwap trdaes itm3 option_WITH_HAWKES_AND_HMM.xlsx"
OPTIONS_DATA_ROOT = r"e:\option data"
BASE_OUTPUT_DIR   = r"e:\option data"
OUTPUT_FINAL_FILE = os.path.join(BASE_OUTPUT_DIR, 'nifty_naked_otm_optimization_results.xlsx')

if not os.path.exists(BASE_OUTPUT_DIR):
    os.makedirs(BASE_OUTPUT_DIR)

# Dynamic scenarios combinations limits
SL_VALUES = list(range(20, 101, 20))   # 20, 40, 60, 80, 100
TP_VALUES = list(range(20, 121, 5))    # 20, 25, 30, ..., 120

# ITM & OTM Offsets (negative = ITM, 0 = ATM, positive = OTM)
OTM_OFFSETS = [-3, -2, -1, 0, 1, 2, 3]

MARKET_CLOSE_TIME = time(15, 29)

# ================= HELPERS =================
_options_path_cache = {}

def get_options_filepath(date_obj):
    if date_obj is None or pd.isna(date_obj): 
        return None
    date_str = date_obj.strftime('%d%m%Y')
    if date_str in _options_path_cache:
        return _options_path_cache[date_str]
    pattern = f"*{date_str}.csv"
    matches = list(Path(OPTIONS_DATA_ROOT).rglob(pattern))
    if matches:
        res = str(matches[0])
        _options_path_cache[date_str] = res
        return res
    return None

def get_calculated_expiry_date(entry_date):
    entry_date_only = entry_date.date() if hasattr(entry_date, 'date') else entry_date
    holidays = {
        # 2019
        datetime.date(2019, 3, 21): datetime.date(2019, 3, 20),
        datetime.date(2019, 8, 15): datetime.date(2019, 8, 14),
        # 2020
        datetime.date(2020, 4, 2): datetime.date(2020, 4, 1),
        # 2021
        datetime.date(2021, 3, 11): datetime.date(2021, 3, 10),
        datetime.date(2021, 5, 13): datetime.date(2021, 5, 12),
        datetime.date(2021, 8, 19): datetime.date(2021, 8, 18),
        datetime.date(2021, 11, 4): datetime.date(2021, 11, 3),
        # 2022
        datetime.date(2022, 4, 14): datetime.date(2022, 4, 13),
        # 2023
        datetime.date(2023, 1, 26): datetime.date(2023, 1, 25),
        datetime.date(2023, 3, 30): datetime.date(2023, 3, 29),
        datetime.date(2023, 6, 29): datetime.date(2023, 6, 28),
        datetime.date(2023, 9, 28): datetime.date(2023, 9, 27),
        # 2024
        datetime.date(2024, 4, 11): datetime.date(2024, 4, 10),
        datetime.date(2024, 8, 15): datetime.date(2024, 8, 14),
        # 2025
        datetime.date(2025, 4, 10): datetime.date(2025, 4, 9),
        datetime.date(2025, 5, 1): datetime.date(2025, 4, 30),
        datetime.date(2025, 10, 21): datetime.date(2025, 10, 20),
        # 2026 Holidays
        datetime.date(2026, 1, 26): datetime.date(2026, 1, 23),
        datetime.date(2026, 3, 3): datetime.date(2026, 3, 2),
        datetime.date(2026, 3, 26): datetime.date(2026, 3, 25),
        datetime.date(2026, 3, 31): datetime.date(2026, 3, 30),
        datetime.date(2026, 4, 3): datetime.date(2026, 4, 1),
        datetime.date(2026, 4, 14): datetime.date(2026, 4, 13),
        datetime.date(2026, 5, 1): datetime.date(2026, 4, 30),
        datetime.date(2026, 5, 28): datetime.date(2026, 5, 27),
        datetime.date(2026, 6, 26): datetime.date(2026, 6, 25),
        datetime.date(2026, 9, 14): datetime.date(2026, 9, 11),
        datetime.date(2026, 10, 2): datetime.date(2026, 10, 1),
        datetime.date(2026, 10, 20): datetime.date(2026, 10, 19),
        datetime.date(2026, 11, 10): datetime.date(2026, 11, 9),
        datetime.date(2026, 11, 24): datetime.date(2026, 11, 23),
        datetime.date(2026, 12, 25): datetime.date(2026, 12, 24),
    }
    
    if entry_date_only <= datetime.date(2025, 9, 1):
        target_weekday = 3 # Thursday
        special_dist = 2   # Tue to Thu gap
    else:
        target_weekday = 1 # Tuesday
        special_dist = 4   # Fri to Tue gap
        
    weekday = entry_date_only.weekday()
    days_to_target = (target_weekday - weekday) % 7
    scheduled_expiry = entry_date_only + timedelta(days=days_to_target)
    actual_expiry = holidays.get(scheduled_expiry, scheduled_expiry)
    dist = (actual_expiry.weekday() - weekday) % 7
    
    is_special = (dist == special_dist)
    is_roll_only = (dist < special_dist)
    
    if is_special or is_roll_only:
        next_scheduled = scheduled_expiry + timedelta(days=7)
        final_expiry = holidays.get(next_scheduled, next_scheduled)
    else:
        final_expiry = actual_expiry
        
    return final_expiry

_loaded_csv_cache = {}
_ticker_set_cache = {}

def get_monthly_expiry_date(entry_date):
    entry_date_only = entry_date.date() if hasattr(entry_date, 'date') else entry_date
    y, m = entry_date_only.year, entry_date_only.month
    target_weekday = 3 # Thursday
    
    import calendar
    last_day = calendar.monthrange(y, m)[1]
    candidate = datetime.date(y, m, last_day)
    while candidate.weekday() != target_weekday:
        candidate -= timedelta(days=1)
        
    if entry_date_only > candidate:
        nm = m + 1
        ny = y
        if nm > 12:
            nm = 1
            ny += 1
        last_day = calendar.monthrange(ny, nm)[1]
        candidate = datetime.date(ny, nm, last_day)
        while candidate.weekday() != target_weekday:
            candidate -= timedelta(days=1)
            
    return candidate

def load_options_csv_cached(file_path):
    if file_path in _loaded_csv_cache:
        return _loaded_csv_cache[file_path]
        
    with open(file_path, 'r') as f:
        first_line = f.readline()
    
    standard_cols = ['Ticker', 'Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume', 'OpenInterest']
    has_headers = False
    first_line_cleaned = first_line.lower().strip()
    if 'ticker' in first_line_cleaned or 'date' in first_line_cleaned or 'time' in first_line_cleaned or 'open' in first_line_cleaned:
        has_headers = True
        
    if has_headers:
        day_df = pd.read_csv(file_path, engine='c', on_bad_lines='skip')
        col_map = {}
        for col in day_df.columns:
            cleaned_col = str(col).strip().lower().replace(' ', '').replace('_', '')
            if 'ticker' in cleaned_col or 'symbol' in cleaned_col:
                col_map[col] = 'Ticker'
            elif 'date' in cleaned_col:
                col_map[col] = 'Date'
            elif 'time' in cleaned_col:
                col_map[col] = 'Time'
            elif 'open' in cleaned_col:
                col_map[col] = 'Open'
            elif 'high' in cleaned_col:
                col_map[col] = 'High'
            elif 'low' in cleaned_col:
                col_map[col] = 'Low'
            elif 'close' in cleaned_col:
                col_map[col] = 'Close'
        day_df = day_df.rename(columns=col_map)
    else:
        day_df = pd.read_csv(file_path, header=None, engine='c', on_bad_lines='skip')
        if len(day_df.columns) >= len(standard_cols):
            day_df.columns = standard_cols[:len(day_df.columns)]
        else:
            day_df.columns = standard_cols[:len(day_df.columns)]
            
    if 'Ticker' in day_df.columns:
        day_df['Ticker'] = day_df['Ticker'].astype(str).str.strip()
        day_df = day_df[day_df['Ticker'].str.upper() != 'TICKER']
        
    day_df = day_df.loc[:, ~day_df.columns.duplicated()]
    
    for col in ['Open', 'High', 'Low', 'Close']:
        if col in day_df.columns:
            if isinstance(day_df[col], pd.DataFrame):
                day_df[col] = pd.to_numeric(day_df[col].iloc[:, 0], errors='coerce')
            else:
                day_df[col] = pd.to_numeric(day_df[col], errors='coerce')
            
    if 'Date' in day_df.columns:
        day_df['Date'] = day_df['Date'].astype(str).str.strip()
    if 'Time' in day_df.columns:
        day_df['Time'] = day_df['Time'].astype(str).str.strip()
        
    _loaded_csv_cache[file_path] = day_df
    _ticker_set_cache[file_path] = set(day_df['Ticker'].unique()) if 'Ticker' in day_df.columns else set()
    return day_df

def apply_professional_format(writer, df, sheet_name):
    workbook = writer.book
    worksheet = writer.sheets[sheet_name]
    header_format = workbook.add_format({'bold': True, 'bg_color': '#D7E4BC', 'border': 1, 'align': 'center'})
    for col_num, value in enumerate(df.columns.values):
        worksheet.write(0, col_num, value, header_format)
        if not df.empty:
            series = df[value].dropna().astype(str)
            if not series.empty:
                max_len = max(series.map(len).max(), len(value)) + 2
            else:
                max_len = len(value) + 2
        else:
            max_len = len(value) + 2
        worksheet.set_column(col_num, col_num, max_len)

# ================= JIT COMPILED SWEEP & HELPERS =================
@njit(parallel=True, cache=True)
def run_grid_sweep_jit(
    flat_candles,
    trade_start_indices,
    trade_lengths,
    entry_prices,
    max_exit_ts_list,
    max_exit_types,
    sl_values,
    tp_values
):
    num_sl = len(sl_values)
    num_tp = len(tp_values)
    num_trades = len(entry_prices)
    
    pnls = np.zeros((num_sl, num_tp), dtype=np.float64)
    wins = np.zeros((num_sl, num_tp), dtype=np.int32)
    losses = np.zeros((num_sl, num_tp), dtype=np.int32)
    
    for s_idx in prange(num_sl):
        sl = sl_values[s_idx]
        for t_idx in range(num_tp):
            tp = tp_values[t_idx]
            
            total_pnl = 0.0
            total_wins = 0
            total_losses = 0
            
            for i in range(num_trades):
                ep = entry_prices[i]
                tp_level = ep + tp
                sl_level = ep - sl
                
                max_ts = max_exit_ts_list[i]
                
                start_c = trade_start_indices[i]
                len_c = trade_lengths[i]
                
                pnl = 0.0
                if len_c > 0:
                    exit_price = 0.0
                    found_exit = False
                    for j in range(len_c):
                        idx = start_c + j
                        c_ts = flat_candles[idx, 0]
                        c_open = flat_candles[idx, 1]
                        c_high = flat_candles[idx, 2]
                        c_low = flat_candles[idx, 3]
                        c_close = flat_candles[idx, 4]
                        
                        if c_ts >= max_ts:
                            exit_price = c_close
                            found_exit = True
                            break
                            
                        if c_close <= sl_level:
                            exit_price = c_close
                            found_exit = True
                            break
                            
                        if c_high >= tp_level:
                            if c_open >= tp_level:
                                exit_price = c_open
                            else:
                                exit_price = tp_level
                            found_exit = True
                            break
                    
                    if not found_exit:
                        exit_price = flat_candles[start_c + len_c - 1, 4]
                    
                    pnl = exit_price - ep
                    
                total_pnl += pnl
                if pnl > 0:
                    total_wins += 1
                elif pnl < 0:
                    total_losses += 1
            
            pnls[s_idx, t_idx] = total_pnl
            wins[s_idx, t_idx] = total_wins
            losses[s_idx, t_idx] = total_losses
            
    return pnls, wins, losses

def get_detailed_rows(trade_data_list, sl, tp):
    detailed_rows = []
    for t_data in trade_data_list:
        monitoring_candles = t_data['monitoring_candles']
        entry_price = t_data['entry_price']
        
        tp_level = entry_price + tp
        sl_level = entry_price - sl
        
        exit_type = None
        exit_price = None
        exit_time = None
        
        target_exit_ts = t_data['target_exit_ts']
        intraday_exit_ts = datetime.datetime.combine(t_data['actual_entry_time'].date(), MARKET_CLOSE_TIME)
        
        if target_exit_ts and target_exit_ts < intraday_exit_ts:
            max_exit_ts = target_exit_ts
            max_exit_type = "NEW_TRADE_EXIT"
        else:
            max_exit_ts = intraday_exit_ts
            max_exit_type = "INTRADAY_EXIT"
            
        for candle in monitoring_candles:
            c_ts = candle[0]
            
            if c_ts >= max_exit_ts:
                exit_type = max_exit_type
                exit_price = float(candle[4])
                exit_time = c_ts
                break
                
            if float(candle[4]) <= sl_level:
                exit_type = "SL"
                exit_price = float(candle[4])
                exit_time = c_ts
                break
                
            if float(candle[2]) >= tp_level:
                exit_type = "TP"
                if float(candle[1]) >= tp_level:
                    exit_price = float(candle[1])
                else:
                    exit_price = tp_level
                exit_time = c_ts
                break
                
        if exit_type is None and monitoring_candles:
            last_candle = monitoring_candles[-1]
            exit_type = "INTRADAY_EXIT"
            exit_price = float(last_candle[4])
            exit_time = last_candle[0]
            
        pnl = exit_price - entry_price if exit_price is not None else 0.0
            
        detailed_rows.append({
            'Date_Time': t_data['trade_date_time'],
            'Signal_Direction': t_data['direction'],
            'Type': t_data['target_type'],
            'Strike': t_data['target_strike'],
            'Calculated_Expiry': t_data['calc_expiry'].strftime('%Y-%m-%d'),
            'Option_Ticker': t_data['target_ticker'],
            'Spot_Nifty': t_data['banknifty_spot'],
            'Signal_Time': t_data['signal_time'].strftime('%Y-%m-%d %H:%M:%S'),
            'Signal_Open_Price': t_data['marked_open_price'],
            'Entry_Time': t_data['actual_entry_time'].strftime('%Y-%m-%d %H:%M:%S'),
            'Entry_Price': entry_price,
            'Exit_Time': exit_time.strftime('%Y-%m-%d %H:%M:%S') if exit_time else None,
            'Exit_Price': exit_price,
            'Exit_Type': exit_type,
            'PnL': pnl
        })
    return detailed_rows

# ================= CORE STRATEGY =================
def main():
    print("Loading Nifty Spot 1-minute data from combined sources...")
    nifty_spot_dict = {}
    
    # Spot files on drive f: are removed since option data has spot price or we load it from options.

    print(f"Loading Entry signals from: {INPUT_TRADES_FILE}...")
    try:
        excel_file = pd.ExcelFile(INPUT_TRADES_FILE)
        sheet_name = 'Dev Trades' if 'Dev Trades' in excel_file.sheet_names else excel_file.sheet_names[0]
        trades_input = pd.read_excel(INPUT_TRADES_FILE, sheet_name=sheet_name)
    except Exception as e:
        print(f"[ERROR] Trades load fail: {e}")
        return
        
    date_col = None
    dir_col = None
    
    if 'Date_Time' in trades_input.columns:
        date_col = 'Date_Time'
    if 'Signal_Direction' in trades_input.columns:
        dir_col = 'Signal_Direction'
        
    if not date_col or not dir_col:
        for c in trades_input.columns:
            c_clean = str(c).strip().lower()
            if 'date' in c_clean or 'time' in c_clean:
                date_col = c
            elif 'signal' in c_clean or 'type' in c_clean:
                dir_col = c
                
    if not date_col:
        date_col = 'Date and time' if 'Date and time' in trades_input.columns else None
    if not dir_col:
        dir_col = 'type ' if 'type ' in trades_input.columns else ('type' if 'type' in trades_input.columns else None)

    spot_col = 'Spot_Nifty' if 'Spot_Nifty' in trades_input.columns else ('Open Price' if 'Open Price' in trades_input.columns else None)
    
    if not date_col or not dir_col:
        print("[ERROR] Required columns missing. Found:", trades_input.columns.tolist())
        return
        
    parsed_timestamps = []
    for idx, row in trades_input.iterrows():
        d_val = row[date_col]
        t_col = 'Date and time.1' if 'Date and time.1' in trades_input.columns else ('Time' if 'Time' in trades_input.columns else None)
        t_val = row[t_col] if t_col else None
        
        if pd.isna(d_val):
            parsed_timestamps.append(pd.NaT)
            continue
            
        d_dt = pd.to_datetime(d_val)
        if pd.isna(t_val):
            parsed_timestamps.append(d_dt)
            continue
            
        try:
            if isinstance(t_val, (datetime.datetime, pd.Timestamp)):
                t_time = t_val.time()
            elif isinstance(t_val, datetime.time):
                t_time = t_val
            else:
                t_time = pd.to_datetime(str(t_val).strip()).time()
            parsed_timestamps.append(datetime.datetime.combine(d_dt.date(), t_time))
        except Exception:
            parsed_timestamps.append(d_dt)
            
    trades_input[date_col] = parsed_timestamps
    cleaned_trades = trades_input.dropna(subset=[date_col, dir_col]).copy()
    cleaned_trades = cleaned_trades.sort_values(date_col).reset_index(drop=True)
    
    total_trades = len(cleaned_trades)
    print(f"[INFO] Total trades sorted: {total_trades}")
    
    # -----------------------------------------------------------------
    # PHASE 1: PRE-EXTRACT OPTION CANDLES
    # -----------------------------------------------------------------
    print("\n[PHASE 1] Parallel Pre-extracting option candles & evaluating Entry (Immediate - No Momentum)...")
    
    OTM_candles = {offset: [] for offset in OTM_OFFSETS}
    
    # Group rows by date for efficient parallel reading (avoiding duplicate load contention)
    trades_by_date = {}
    for i in range(total_trades):
        row = cleaned_trades.iloc[i]
        entry_ts = row[date_col]
        trade_date = entry_ts.date()
        next_entry_ts = cleaned_trades.iloc[i+1][date_col] if i < total_trades - 1 else None
        trades_by_date.setdefault(trade_date, []).append((row, entry_ts, next_entry_ts))
        
    def process_single_date(trade_date, date_trades):
        local_OTM_candles = {offset: [] for offset in OTM_OFFSETS}
        scan_csv = get_options_filepath(trade_date)
        if not scan_csv:
            return local_OTM_candles
            
        try:
            scan_day_df = load_options_csv_cached(scan_csv)
            unique_tickers = _ticker_set_cache.get(scan_csv, set())
            
            for row, entry_ts, next_entry_ts in date_trades:
                direction = str(row[dir_col]).strip().upper()
                target_type = 'CE' if ('CALL' in direction or 'CE' in direction) else 'PE'
                
                nifty_spot = float(row[spot_col]) if spot_col and not pd.isna(row[spot_col]) else nifty_spot_dict.get(entry_ts, None)
                if nifty_spot is None:
                    # Look for NIFTY spot index or future price at entry time in the loaded dataframe
                    try:
                        entry_ts_str = entry_ts.strftime('%H:%M')
                        potential_spot_df = scan_day_df[
                            scan_day_df['Ticker'].str.contains('NIFTY', case=False, na=False) & 
                            (~scan_day_df['Ticker'].str.contains('CE', case=False, na=False)) & 
                            (~scan_day_df['Ticker'].str.contains('PE', case=False, na=False))
                        ]
                        if not potential_spot_df.empty:
                            time_match = potential_spot_df[potential_spot_df['Time'] == entry_ts_str]
                            if not time_match.empty:
                                nifty_spot = float(time_match.iloc[0]['Open'])
                            else:
                                nifty_spot = float(potential_spot_df.iloc[0]['Open'])
                    except Exception:
                        pass
                        
                if nifty_spot is None:
                    nifty_spot = 17000.0
                    
                atm_strike = int(round(nifty_spot / 50.0) * 50)
                
                # Resolve expiry date
                scheduled_expiry = get_calculated_expiry_date(entry_ts)
                actual_expiry = None
                monthly_expiry_date = get_monthly_expiry_date(entry_ts)
                
                for offset_days in range(5):
                    candidate_date = scheduled_expiry - timedelta(days=offset_days)
                    weekly_str = candidate_date.strftime('%d%b%y').upper()
                    weekly_prefix = f"NIFTY{weekly_str}"
                    
                    found = False
                    if candidate_date == monthly_expiry_date:
                        monthly_str = candidate_date.strftime('%y%b').upper()
                        monthly_prefix = f"NIFTY{monthly_str}"
                        for ticker in unique_tickers:
                            if ticker.startswith(weekly_prefix) or ticker.startswith(monthly_prefix):
                                found = True
                                break
                    else:
                        for ticker in unique_tickers:
                            if ticker.startswith(weekly_prefix):
                                found = True
                                break
                    if found:
                        actual_expiry = candidate_date
                        break
                        
                if actual_expiry is None:
                    actual_expiry = scheduled_expiry
                    
                for offset in OTM_OFFSETS:
                    resolved_expiry = actual_expiry
                    if target_type == 'CE':
                        target_strike = atm_strike + (offset * 50)
                    else:
                        target_strike = atm_strike - (offset * 50)
                        
                    # Try finding the weekly or monthly ticker
                    weekly_str = resolved_expiry.strftime('%d%b%y').upper()
                    weekly_ticker = f"NIFTY{weekly_str}{target_strike}{target_type}.NFO"
                    
                    target_ticker = None
                    if weekly_ticker in unique_tickers:
                        target_ticker = weekly_ticker
                    else:
                        # Try monthly
                        monthly_str = resolved_expiry.strftime('%y%b').upper()
                        monthly_ticker = f"NIFTY{monthly_str}{target_strike}{target_type}.NFO"
                        if monthly_ticker in unique_tickers:
                            target_ticker = monthly_ticker
                            
                    if not target_ticker:
                        # Let's also check the scheduled monthly expiry just in case
                        monthly_sched = get_monthly_expiry_date(entry_ts)
                        monthly_str_sched = monthly_sched.strftime('%y%b').upper()
                        monthly_ticker_sched = f"NIFTY{monthly_str_sched}{target_strike}{target_type}.NFO"
                        if monthly_ticker_sched in unique_tickers:
                            target_ticker = monthly_ticker_sched
                            resolved_expiry = monthly_sched
                            
                    if not target_ticker:
                        continue
                        
                    scan_opt_data = scan_day_df[scan_day_df['Ticker'] == target_ticker]
                    if scan_opt_data.empty:
                        continue
                        
                    scan_opt_data = scan_opt_data.copy()
                    scan_opt_data['timestamp'] = pd.to_datetime(scan_opt_data['Date'] + " " + scan_opt_data['Time'], dayfirst=True)
                    scan_opt_data = scan_opt_data.sort_values('timestamp')
                    
                    entry_ts_candle = entry_ts.replace(second=0, microsecond=0)
                    scan_candles = scan_opt_data[scan_opt_data['timestamp'] >= entry_ts_candle]
                    if scan_candles.empty:
                        continue
                        
                    signal_row = scan_candles.iloc[0]
                    marked_open_price = float(signal_row['Open'])
                    cols = ['timestamp', 'Open', 'High', 'Low', 'Close']
                    monitoring_candles = scan_candles[cols].values.tolist()
                    
                    entry_candle = monitoring_candles[0]
                    entry_price = float(entry_candle[1])
                    actual_entry_time = entry_candle[0]
                    target_exit_ts = None
                    
                    local_OTM_candles[offset].append({
                        'monitoring_candles': monitoring_candles,
                        'entry_price': entry_price,
                        'actual_entry_time': actual_entry_time,
                        'target_strike': target_strike,
                        'calc_expiry': resolved_expiry,
                        'target_ticker': target_ticker,
                        'banknifty_spot': nifty_spot,
                        'direction': direction,
                        'target_type': target_type,
                        'marked_open_price': marked_open_price,
                        'signal_time': entry_ts_candle,
                        'trade_date_time': entry_ts,
                        'target_exit_ts': target_exit_ts
                    })
        except Exception as e:
            pass
        return local_OTM_candles

    # Run multi-worker processing
    max_workers = min(32, os.cpu_count() or 4)
    print(f"[INFO] Using {max_workers} worker threads for loading CSVs concurrently.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_date, dt, trades): dt for dt, trades in trades_by_date.items()}
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            for offset in OTM_OFFSETS:
                OTM_candles[offset].extend(res[offset])
                
    print("\nPre-extraction finished. Valid Trades triggered per OTM type:")
    for offset in OTM_OFFSETS:
        offset_name = "ATM" if offset == 0 else (f"ITM{abs(offset)}" if offset < 0 else f"OTM{offset}")
        print(f"  - {offset_name}: {len(OTM_candles[offset])} trades triggered.")
    
    # -----------------------------------------------------------------
    # PHASE 2: JIT OPTIMIZED PARAMETER SWEEP OPTIMIZATION
    # -----------------------------------------------------------------
    print("\n[PHASE 2] Running extremely fast parallel multi-scenario sweep (Numba JIT)...")
    
    sl_values = np.array(SL_VALUES, dtype=np.float64)
    tp_values = np.array(TP_VALUES, dtype=np.float64)
    print(f"[INFO] Testing {len(sl_values) * len(tp_values)} unique StopLoss/TakeProfit combinations for each OTM...")
    
    comparison_summary_rows = []
    detailed_best_dataframes = {}
    
    for offset in OTM_OFFSETS:
        offset_name = "ATM" if offset == 0 else (f"ITM{abs(offset)}" if offset < 0 else f"OTM{offset}")
        trade_data_list = OTM_candles[offset]
        
        if not trade_data_list:
            print(f"\n[WARNING] No trades triggered for {offset_name}. Skipping scan.")
            continue
            
        print(f"\nScanning scenarios for {offset_name} using JIT compilation...")
        
        flat_list = []
        trade_start_indices = []
        trade_lengths = []
        entry_prices = []
        max_exit_ts_list = []
        max_exit_types = []
        
        current_idx = 0
        for t_data in trade_data_list:
            candles = t_data['monitoring_candles']
            numeric_candles = []
            for candle in candles:
                ts_float = candle[0].timestamp()
                numeric_candles.append([ts_float, float(candle[1]), float(candle[2]), float(candle[3]), float(candle[4])])
            
            if numeric_candles:
                numeric_candles_arr = np.array(numeric_candles, dtype=np.float64)
                flat_list.append(numeric_candles_arr)
                trade_start_indices.append(current_idx)
                trade_lengths.append(len(candles))
                current_idx += len(candles)
            else:
                trade_start_indices.append(current_idx)
                trade_lengths.append(0)
                
            entry_prices.append(float(t_data['entry_price']))
            
            target_exit_ts = t_data['target_exit_ts']
            intraday_exit_ts = datetime.datetime.combine(t_data['actual_entry_time'].date(), MARKET_CLOSE_TIME)
            
            if target_exit_ts and target_exit_ts < intraday_exit_ts:
                max_ts = target_exit_ts.timestamp()
                max_type = 1
            else:
                max_ts = intraday_exit_ts.timestamp()
                max_type = 0
                
            max_exit_ts_list.append(max_ts)
            max_exit_types.append(max_type)
            
        flat_candles = np.vstack(flat_list) if flat_list else np.empty((0, 5), dtype=np.float64)
        trade_start_indices = np.array(trade_start_indices, dtype=np.int64)
        trade_lengths = np.array(trade_lengths, dtype=np.int64)
        entry_prices = np.array(entry_prices, dtype=np.float64)
        max_exit_ts_list = np.array(max_exit_ts_list, dtype=np.float64)
        max_exit_types = np.array(max_exit_types, dtype=np.int32)
        
        pnls, wins, losses = run_grid_sweep_jit(
            flat_candles,
            trade_start_indices,
            trade_lengths,
            entry_prices,
            max_exit_ts_list,
            max_exit_types,
            sl_values,
            tp_values
        )
        
        sl_grid, tp_grid = np.meshgrid(sl_values, tp_values, indexing='ij')
        
        offset_df = pd.DataFrame({
            'Option_Type': offset_name,
            'SL': sl_grid.flatten().astype(int),
            'TP': tp_grid.flatten().astype(int),
            'Total_Trades': len(trade_data_list),
            'Wins': wins.flatten(),
            'Losses': losses.flatten(),
            'Win_Rate_%': (wins.flatten() / len(trade_data_list)) * 100.0 if len(trade_data_list) else 0.0,
            'Total_Points_PnL': pnls.flatten(),
            'Avg_Points_Per_Trade': pnls.flatten() / len(trade_data_list) if len(trade_data_list) else 0.0
        })
        offset_df = offset_df.sort_values('Total_Points_PnL', ascending=False)
        
        offset_df_limited = offset_df.head(20000)
        comparison_summary_rows.append(offset_df_limited)
        
        best_row = offset_df.iloc[0]
        best_sl = int(best_row['SL'])
        best_tp = int(best_row['TP'])
        best_pnl_val = float(best_row['Total_Points_PnL'])
        
        best_detailed_rows_overall = get_detailed_rows(trade_data_list, best_sl, best_tp)
        
        detailed_best_dataframes[offset_name] = {
            'df': pd.DataFrame(best_detailed_rows_overall),
            'sl': best_sl,
            'tp': best_tp,
            'pnl': best_pnl_val
        }
        print(f"[FINISHED {offset_name}] Best: SL={best_sl}, TP={best_tp} with PnL: {best_pnl_val:.2f}")

    if comparison_summary_rows:
        final_optimizer_summary = pd.concat(comparison_summary_rows).sort_values('Total_Points_PnL', ascending=False).reset_index(drop=True)
        
        print("\n" + "="*70)
        print("             TOP 15 PARAMETERS COMBINATION ACROSS ALL OTMs")
        print("="*70)
        print(final_optimizer_summary.head(15).to_string(index=False))
        print("="*70)
        
        # ================= SAVE TO EXCEL =================
        try:
            with pd.ExcelWriter(OUTPUT_FINAL_FILE, engine='xlsxwriter') as writer:
                final_optimizer_summary.to_excel(writer, sheet_name='OTM_Sweep_Summary', index=False)
                apply_professional_format(writer, final_optimizer_summary, 'OTM_Sweep_Summary')
                
                for offset_lbl, dat in detailed_best_dataframes.items():
                    sheet_lbl = f"{offset_lbl}_Best_Details"
                    dat['df'].to_excel(writer, sheet_name=sheet_lbl, index=False)
                    apply_professional_format(writer, dat['df'], sheet_lbl)
                    
            print(f"\n[SUCCESS] Parallel OTM Param Sweeps without Momentum Complete!")
            print(f"Results workbook saved to: {OUTPUT_FINAL_FILE}")
        except PermissionError:
            alt_output = OUTPUT_FINAL_FILE.replace('.xlsx', '_1.xlsx')
            print(f"\n[WARNING] Permission denied to write to {OUTPUT_FINAL_FILE}. (Is the file open in Excel?)")
            print(f"Saving to alternative path instead: {alt_output}")
            with pd.ExcelWriter(alt_output, engine='xlsxwriter') as writer:
                final_optimizer_summary.to_excel(writer, sheet_name='OTM_Sweep_Summary', index=False)
                apply_professional_format(writer, final_optimizer_summary, 'OTM_Sweep_Summary')
                
                for offset_lbl, dat in detailed_best_dataframes.items():
                    sheet_lbl = f"{offset_lbl}_Best_Details"
                    dat['df'].to_excel(writer, sheet_name=sheet_lbl, index=False)
                    apply_professional_format(writer, dat['df'], sheet_lbl)
            print(f"[SUCCESS] Results workbook saved to: {alt_output}")
    else:
        print("\n[WARNING] No trades were processed.")

if __name__ == "__main__":
    main()
