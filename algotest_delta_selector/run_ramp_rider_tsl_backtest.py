import pandas as pd
import numpy as np
import os
import datetime
from datetime import time, timedelta
from pathlib import Path
import warnings
import re
import math
from functools import lru_cache

warnings.filterwarnings("ignore")

# ================= CONFIGURATION & PATH FALLBACKS =================
BASE_DIR = Path(__file__).parent

# Input File Candidates
INPUT_CANDIDATES = [
    str(BASE_DIR / 'delta_selected_strikes_ramp_rider_fixed.xlsx'),
    str(BASE_DIR / 'delta_selected_strikes_070_030_ramp_rider_FINAL.xlsx'),
    str(BASE_DIR / 'delta_selected_strikes_070_030_ramp_rider.xlsx'),
    str(BASE_DIR / 'delta_selected_strikes_ramp_rider_20250825.xlsx'),
    str(BASE_DIR / 'delta_selected_strikes_ramp_rider_20250801.xlsx'),
    r"C:\Users\dev00\Downloads\delta_selected_strikes_070_030_ramp_rider.xlsx"
]

INPUT_TRADES_FILE = None
for candidate in INPUT_CANDIDATES:
    if os.path.exists(candidate):
        INPUT_TRADES_FILE = candidate
        break

if not INPUT_TRADES_FILE:
    INPUT_TRADES_FILE = INPUT_CANDIDATES[0]

# Options Data Root Candidates
OPTIONS_ROOT_CANDIDATES = [
    r"E:\option data",
    r"d:\exit time option\option data"
]

OPTIONS_DATA_ROOT = None
for candidate in OPTIONS_ROOT_CANDIDATES:
    if os.path.exists(candidate):
        OPTIONS_DATA_ROOT = candidate
        break

if not OPTIONS_DATA_ROOT:
    OPTIONS_DATA_ROOT = OPTIONS_ROOT_CANDIDATES[0]

BASE_OUTPUT_DIR = str(BASE_DIR)
OUTPUT_FINAL_FILE = os.path.join(BASE_OUTPUT_DIR, 'Ramp_Rider_070_030_Dynamic_TSL_Backtest.xlsx')

LOT_SIZE = 50  # NIFTY lot size

# ================= 1. EXACT REFERENCE EXPIRY LOGIC =================
def get_expiry_date(entry_date):
    holidays = {
        # 2024 Holidays
        datetime.date(2024, 4, 11): datetime.date(2024, 4, 10),
        datetime.date(2024, 8, 15): datetime.date(2024, 8, 14),
        # 2025 Holidays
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

    entry_date_only = entry_date.date() if hasattr(entry_date, 'date') else entry_date

    # Transition Override (Aug 26 - Aug 31, 2025)
    if datetime.date(2025, 8, 26) <= entry_date_only <= datetime.date(2025, 8, 31):
        target_expiry = datetime.date(2025, 9, 2)
        return holidays.get(target_expiry, target_expiry)

    weekday = entry_date_only.weekday() # Mon=0, Tue=1, Wed=2, Thu=3, Fri=4, Sat=5, Sun=6

    if entry_date_only < datetime.date(2025, 9, 1):
        # Thursday Regime
        days_to_thu = (3 - weekday) % 7
        upcoming_thu = entry_date_only + timedelta(days=days_to_thu)
        if weekday in [1, 2, 3]: # Tue, Wed, Thu
            target_expiry = upcoming_thu + timedelta(days=7)
        else: # Fri, Sat, Sun, Mon
            target_expiry = upcoming_thu
    else:
        # Tuesday Regime
        days_to_tue = (1 - weekday) % 7
        upcoming_tue = entry_date_only + timedelta(days=days_to_tue)
        if weekday in [4, 5, 6, 0, 1]: # Fri, Sat, Sun, Mon, Tue
            target_expiry = upcoming_tue + timedelta(days=7)
        else: # Wed, Thu
            target_expiry = upcoming_tue

    return holidays.get(target_expiry, target_expiry)

# Pre-indexing options data folder
def build_options_path_cache(options_data_root):
    print("Pre-indexing options data folder...", flush=True)
    cache = {}
    for root, _, files in os.walk(options_data_root):
        for f in files:
            if f.lower().endswith('.csv'):
                m = re.search(r'(\d{8})\.csv$', f, re.IGNORECASE)
                if m:
                    cache[m.group(1)] = os.path.join(root, f)
    print(f"Pre-indexed {len(cache)} options CSV files.", flush=True)
    return cache

@lru_cache(maxsize=100)
def load_options_csv_fast(csv_path):
    with open(csv_path, 'r') as f:
        first_line = f.readline()
    
    has_headers = 'ticker' in first_line.lower() or 'date' in first_line.lower()
        
    if has_headers:
        day_df = pd.read_csv(csv_path, engine='c', on_bad_lines='skip')
        col_map = {}
        for col in day_df.columns:
            cleaned_col = str(col).strip().lower().replace(' ', '').replace('_', '')
            if 'ticker' in cleaned_col or 'symbol' in cleaned_col: col_map[col] = 'Ticker'
            elif 'date' in cleaned_col: col_map[col] = 'Date'
            elif 'time' in cleaned_col: col_map[col] = 'Time'
            elif 'open' in cleaned_col: col_map[col] = 'Open'
            elif 'close' in cleaned_col: col_map[col] = 'Close'
        day_df = day_df.rename(columns=col_map)
        needed = [c for c in ['Ticker', 'Date', 'Time', 'Open', 'Close'] if c in day_df.columns]
        day_df = day_df[needed]
    else:
        day_df = pd.read_csv(csv_path, header=None, engine='c', on_bad_lines='skip', usecols=[0, 1, 2, 3, 6])
        day_df.columns = ['Ticker', 'Date', 'Time', 'Open', 'Close'][:len(day_df.columns)]

    day_df = day_df.loc[:, ~day_df.columns.duplicated()]

    if 'Ticker' in day_df.columns:
        day_df['Ticker'] = day_df['Ticker'].astype(str).str.strip()
        day_df = day_df[~day_df['Ticker'].str.upper().isin(['TICKER', 'SYMBOL'])]

    if 'Date' in day_df.columns:
        day_df['Date'] = day_df['Date'].astype(str).str.strip()
        day_df = day_df[~day_df['Date'].str.upper().isin(['DATE'])]

    if 'Time' in day_df.columns:
        day_df['Time'] = day_df['Time'].astype(str).str.strip()
        day_df = day_df[~day_df['Time'].str.upper().isin(['TIME'])]

    ticker_set = set(day_df['Ticker'].unique()) if 'Ticker' in day_df.columns else set()
    return day_df[['Ticker', 'Date', 'Time', 'Open', 'Close']], ticker_set

def get_ticker_candles(day_df, ticker):
    sub = day_df[day_df['Ticker'] == ticker].copy()
    if sub.empty:
        return sub
    
    sub['Open'] = pd.to_numeric(sub['Open'], errors='coerce')
    sub['Close'] = pd.to_numeric(sub['Close'], errors='coerce')
    sub['timestamp'] = pd.to_datetime(sub['Date'] + " " + sub['Time'], dayfirst=True, errors='coerce')
    sub = sub.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    return sub[['timestamp', 'Open', 'Close']]

def process_single_trade(trade_info, options_cache):
    entry_ts = trade_info['entry_ts']
    direction = trade_info['direction']
    
    if pd.isna(trade_info.get('strike_070')) or pd.isna(trade_info.get('strike_030')):
        return None

    strike_070 = int(float(trade_info['strike_070']))  # Sell leg
    strike_030 = int(float(trade_info['strike_030']))  # Buy leg
    next_entry_ts = trade_info['next_entry_ts']
    excel_expiry = trade_info.get('expiry', None)

    trade_date = entry_ts.date()
    calculated_exp = get_expiry_date(entry_ts)
    target_exp = calculated_exp

    exp_str = target_exp.strftime('%d%b%y').upper()
    
    opt_type = trade_info.get('option_type', None)
    if not opt_type or pd.isna(opt_type):
        opt_type = 'PE' if ('LONG' in direction or 'BUY' in direction) else 'CE'

    leg1_ticker = f"NIFTY{exp_str}{strike_030}{opt_type}.NFO" # Buy 0.30 Delta
    leg2_ticker = f"NIFTY{exp_str}{strike_070}{opt_type}.NFO" # Sell 0.70 Delta

    current_d = trade_date
    leg1_all_candles = []
    leg2_all_candles = []

    while current_d <= target_exp:
        d_str = current_d.strftime('%d%m%Y')
        csv_p = options_cache.get(d_str, None)
        if csv_p:
            day_df, ticker_set = load_options_csv_fast(csv_p)

            # Fallback ticker check
            if leg1_ticker not in ticker_set or leg2_ticker not in ticker_set:
                calc_exp_str = calculated_exp.strftime('%d%b%y').upper()
                alt_l1 = f"NIFTY{calc_exp_str}{strike_030}{opt_type}.NFO"
                alt_l2 = f"NIFTY{calc_exp_str}{strike_070}{opt_type}.NFO"
                if alt_l1 in ticker_set and alt_l2 in ticker_set:
                    leg1_ticker, leg2_ticker = alt_l1, alt_l2
                    exp_str = calc_exp_str

            l1_sub = get_ticker_candles(day_df, leg1_ticker)
            l2_sub = get_ticker_candles(day_df, leg2_ticker)

            if not l1_sub.empty and not l2_sub.empty:
                leg1_all_candles.append(l1_sub)
                leg2_all_candles.append(l2_sub)

        current_d += timedelta(days=1)

    if not leg1_all_candles or not leg2_all_candles:
        return None

    leg1_combined = pd.concat(leg1_all_candles).sort_values('timestamp').reset_index(drop=True)
    leg2_combined = pd.concat(leg2_all_candles).sort_values('timestamp').reset_index(drop=True)

    entry_ts_candle = entry_ts.replace(second=0, microsecond=0)
    leg1_candles = leg1_combined[leg1_combined['timestamp'] >= entry_ts_candle]
    leg2_candles = leg2_combined[leg2_combined['timestamp'] >= entry_ts_candle]

    if leg1_candles.empty or leg2_candles.empty:
        return None

    p_leg1_buy_entry = float(leg1_candles.iloc[0]['Open'])  # Buy 0.30 Delta
    p_leg2_sell_entry = float(leg2_candles.iloc[0]['Open']) # Sell 0.70 Delta
    actual_entry_time = leg1_candles.iloc[0]['timestamp']

    entry_spread_price = p_leg2_sell_entry - p_leg1_buy_entry
    initial_credit_rupees = entry_spread_price * LOT_SIZE
    
    # Planned Initial SL: Fixed -₹3,000 SL Rule
    initial_sl_rupees = -3000.0

    common_ts = sorted(list(
        set(leg1_candles['timestamp']) &
        set(leg2_candles['timestamp'])
    ))

    if not common_ts:
        return None

    map1 = dict(zip(leg1_candles['timestamp'], leg1_candles['Close']))
    map2 = dict(zip(leg2_candles['timestamp'], leg2_candles['Close']))

    # ================= DYNAMIC TSL STATE ENGINE =================
    highest_profit_reached = -999999.0
    tsl_active = False
    active_locked_profit = None
    exit_time = None
    exit_type = None
    exit_p1, exit_p2 = None, None

    # Monitoring window: Entry Time -> min(Next Signal Time, Calculated Expiry)
    for ts in common_ts:
        p1_c, p2_c = map1[ts], map2[ts]

        # 1. Next Signal Exit Check
        if next_entry_ts and ts >= next_entry_ts:
            exit_time = ts
            exit_type = "SIGNAL_CHANGE_EXIT"
            exit_p1, exit_p2 = p1_c, p2_c
            break

        # Calculate current real-time spread PnL in Rupees
        # Spread PnL = (p_leg2_sell_entry - p2_c) + (p1_c - p_leg1_buy_entry) * LOT_SIZE
        pnl_points = (p_leg2_sell_entry - p2_c) + (p1_c - p_leg1_buy_entry)
        current_profit_rupees = pnl_points * LOT_SIZE

        # Invariant: highest_profit_reached = max(previous_highest_profit, current_profit)
        if current_profit_rupees > highest_profit_reached:
            highest_profit_reached = current_profit_rupees

        # 2. Check Target Max Profit (₹3,000) Exit Immediately
        if current_profit_rupees >= 3000.0 or highest_profit_reached >= 3000.0:
            exit_time = ts
            exit_type = "TARGET_3000_HIT"
            exit_p1, exit_p2 = p1_c, p2_c
            break

        # 3. Dynamic TSL Activation & Lock Calculation (Threshold = ₹2,000)
        if highest_profit_reached >= 2000.0:
            tsl_active = True
            calculated_lock = math.floor(highest_profit_reached / 100.0) * 100.0 - 1900.0
            
            # Monotonic update: active_locked_profit can ONLY increase
            if active_locked_profit is None:
                active_locked_profit = max(100.0, calculated_lock)
            else:
                active_locked_profit = max(active_locked_profit, calculated_lock)

        # 4. Check Dynamic TSL Trigger Condition: current_profit_rupees <= active_locked_profit
        if tsl_active and active_locked_profit is not None:
            if current_profit_rupees <= active_locked_profit:
                exit_time = ts
                exit_type = "DYNAMIC_TSL_HIT"
                exit_p1, exit_p2 = p1_c, p2_c
                break

        # 5. Check Initial SL Breach (Before TSL activation)
        if not tsl_active and current_profit_rupees <= initial_sl_rupees:
            exit_time = ts
            exit_type = "INITIAL_SL_HIT"
            exit_p1, exit_p2 = p1_c, p2_c
            break

    # Expiry / Data End Fallback
    if exit_time is None and common_ts:
        last_ts = common_ts[-1]
        exit_time = last_ts
        if last_ts.date() >= target_exp:
            exit_type = "EXPIRY_EXIT"
        else:
            exit_type = "END_OF_DATA_EXIT"
        exit_p1, exit_p2 = map1[last_ts], map2[last_ts]

    # Final PnL Calculation
    exit_spread_price = exit_p2 - exit_p1
    pnl_points = (p_leg2_sell_entry - exit_p2) + (exit_p1 - p_leg1_buy_entry)
    pnl_rupees = pnl_points * LOT_SIZE

    return {
        'Signal_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
        'Direction': direction,
        'Option_Type': opt_type,
        'Expiry_Date': exp_str,
        'Strike_070_Sell': strike_070,
        'Strike_030_Buy': strike_030,
        'Entry_Time': actual_entry_time.strftime('%Y-%m-%d %H:%M:%S'),
        'Exit_Time': exit_time.strftime('%Y-%m-%d %H:%M:%S'),
        'Exit_Type': exit_type,
        'TSL_Activated': tsl_active,
        'Highest_Profit_Reached_Rs': round(highest_profit_reached, 2),
        'Active_Locked_Profit_Rs': round(active_locked_profit, 2) if active_locked_profit is not None else 0.0,
        'Entry_Spread_Price': round(entry_spread_price, 2),
        'Exit_Spread_Price': round(exit_spread_price, 2),
        'Leg1_Buy_030_Ticker': leg1_ticker,
        'Leg1_Buy_Entry_Price': p_leg1_buy_entry,
        'Leg1_Buy_Exit_Price': exit_p1,
        'Leg2_Sell_070_Ticker': leg2_ticker,
        'Leg2_Sell_Entry_Price': p_leg2_sell_entry,
        'Leg2_Sell_Exit_Price': exit_p2,
        'Trade_PnL_Points': round(pnl_points, 2),
        'Trade_PnL_Rupees': round(pnl_rupees, 2)
    }

def apply_professional_format(writer, df, sheet_name):
    workbook = writer.book
    worksheet = writer.sheets[sheet_name]
    header_format = workbook.add_format({'bold': True, 'bg_color': '#D7E4BC', 'border': 1, 'align': 'center'})
    pnl_format_pos = workbook.add_format({'font_color': '#006100', 'bg_color': '#C6EFCE'})
    pnl_format_neg = workbook.add_format({'font_color': '#9C0006', 'bg_color': '#FFC7CE'})
    
    for col_num, value in enumerate(df.columns.values):
        worksheet.write(0, col_num, value, header_format)
        if not df.empty:
            series = df[value].dropna().astype(str)
            if not series.empty:
                max_len = max(series.map(len).max(), len(value)) + 3
            else:
                max_len = len(value) + 3
        else:
            max_len = len(value) + 3
        worksheet.set_column(col_num, col_num, max_len)
        
    pnl_col_idx = list(df.columns).index('Trade_PnL_Rupees') if 'Trade_PnL_Rupees' in df.columns else -1
    if pnl_col_idx >= 0:
        worksheet.conditional_format(1, pnl_col_idx, len(df), pnl_col_idx, {
            'type': 'cell', 'criteria': '>', 'value': 0, 'format': pnl_format_pos
        })
        worksheet.conditional_format(1, pnl_col_idx, len(df), pnl_col_idx, {
            'type': 'cell', 'criteria': '<', 'value': 0, 'format': pnl_format_neg
        })

def run_backtest(input_file: str, output_file: str):
    print("======================================================================", flush=True)
    print("  RAMP RIDER 070-030 CREDIT SPREAD BACKTESTER WITH DYNAMIC TSL ENGINE", flush=True)
    print("======================================================================", flush=True)
    print(f"Options Data Directory: {OPTIONS_DATA_ROOT}", flush=True)
    print(f"Input Trades File     : {input_file}", flush=True)

    options_cache = build_options_path_cache(OPTIONS_DATA_ROOT)

    print(f"\nLoading trades from: {input_file}...", flush=True)
    trades_df = pd.read_excel(input_file)
    print(f"Total raw trade signals: {len(trades_df)}", flush=True)

    # Clean NaNs in essential columns
    trades_df = trades_df.dropna(subset=['confirmation_time', 'strike_070', 'strike_030']).reset_index(drop=True)
    print(f"Valid trade signals after filtering NaNs: {len(trades_df)}", flush=True)

    trades_df['confirmation_time'] = pd.to_datetime(trades_df['confirmation_time'])
    
    if 'expiry' in trades_df.columns:
        trades_df['expiry'] = pd.to_datetime(trades_df['expiry'], errors='coerce')
    else:
        trades_df['expiry'] = None

    trades_df = trades_df.sort_values('confirmation_time').reset_index(drop=True)

    results = []
    total_valid = len(trades_df)
    print(f"\nSimulating {total_valid} trades sequentially...", flush=True)

    for i in range(total_valid):
        row = trades_df.iloc[i]
        next_ts = trades_df.iloc[i+1]['confirmation_time'] if i < total_valid - 1 else None
        
        info = {
            'entry_ts': row['confirmation_time'],
            'direction': row['signal_direction'],
            'option_type': row.get('option_type', None),
            'expiry': row.get('expiry', None),
            'strike_070': row['strike_070'],
            'strike_030': row['strike_030'],
            'next_entry_ts': next_ts
        }
        res = process_single_trade(info, options_cache)
        if res is not None:
            results.append(res)
        
        if (i + 1) % 50 == 0 or (i + 1) == total_valid:
            print(f"  Processed {i + 1}/{total_valid} trades ({len(results)} successful)...", flush=True)

    print(f"\nSuccessfully simulated {len(results)} trades.", flush=True)
    if not results:
        print("[WARNING] No trades were successfully processed.")
        return

    df_results = pd.DataFrame(results)

    # Performance Summary Statistics
    total_trades = len(df_results)
    wins = (df_results['Trade_PnL_Rupees'] > 0).sum()
    losses = (df_results['Trade_PnL_Rupees'] < 0).sum()
    win_rate = (wins / total_trades) * 100.0 if total_trades else 0
    total_pnl_pts = df_results['Trade_PnL_Points'].sum()
    total_pnl_rs = df_results['Trade_PnL_Rupees'].sum()
    avg_pnl_rs = df_results['Trade_PnL_Rupees'].mean()

    df_summary = pd.DataFrame([{
        'Total_Trades': total_trades,
        'Wins': wins,
        'Losses': losses,
        'Win_Rate_%': round(win_rate, 2),
        'Total_PnL_Points': round(total_pnl_pts, 2),
        'Total_PnL_Rupees': round(total_pnl_rs, 2),
        'Avg_PnL_Per_Trade_Rupees': round(avg_pnl_rs, 2)
    }])

    print("\n" + "="*70)
    print("             DYNAMIC TSL SPREAD PERFORMANCE SUMMARY")
    print("="*70)
    print(df_summary.to_string(index=False))
    print("="*70)

    # Exit Type Breakdown
    print("\nBreakdown by Exit Type:")
    exit_type_summary = df_results.groupby('Exit_Type').agg(
        Trades=('Trade_PnL_Rupees', 'count'),
        Total_PnL_Rs=('Trade_PnL_Rupees', 'sum'),
        Avg_PnL_Rs=('Trade_PnL_Rupees', 'mean')
    ).reset_index()
    print(exit_type_summary.to_string(index=False))

    print(f"\nSaving results to Excel: {output_file}...")
    target_path = output_file
    try:
        with pd.ExcelWriter(target_path, engine='xlsxwriter') as writer:
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            apply_professional_format(writer, df_summary, 'Summary')
            
            exit_type_summary.to_excel(writer, sheet_name='Exit_Type_Breakdown', index=False)
            apply_professional_format(writer, exit_type_summary, 'Exit_Type_Breakdown')

            df_results.to_excel(writer, sheet_name='Trade_Details', index=False)
            apply_professional_format(writer, df_results, 'Trade_Details')
            
        print(f"[SUCCESS] Results workbook saved: {target_path}")
    except PermissionError:
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        target_path = output_file.replace('.xlsx', f'_{ts_str}.xlsx')
        print(f"[WARNING] Permission denied for {output_file} (file is open in Excel). Saving to {target_path}...")
        with pd.ExcelWriter(target_path, engine='xlsxwriter') as writer:
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            apply_professional_format(writer, df_summary, 'Summary')
            
            exit_type_summary.to_excel(writer, sheet_name='Exit_Type_Breakdown', index=False)
            apply_professional_format(writer, exit_type_summary, 'Exit_Type_Breakdown')

            df_results.to_excel(writer, sheet_name='Trade_Details', index=False)
            apply_professional_format(writer, df_results, 'Trade_Details')
        print(f"[SUCCESS] Results workbook saved: {target_path}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Credit Spread Backtest Engine")
    parser.add_argument("--input", default=INPUT_TRADES_FILE, help="Path to input Excel file with trades and strikes")
    parser.add_argument("--output", default=OUTPUT_FINAL_FILE, help="Path to output Excel file for backtest results")
    args = parser.parse_args()

    run_backtest(args.input, args.output)

if __name__ == "__main__":
    main()
