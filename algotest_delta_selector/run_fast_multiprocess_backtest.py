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
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")

# ================= CONFIGURATION =================
BASE_DIR = Path(__file__).parent

INPUT_TRADES_FILE = str(BASE_DIR / 'delta_selected_strikes_070_030_ramp_rider.xlsx')
OPTIONS_DATA_ROOT = r"E:\option data" if os.path.exists(r"E:\option data") else r"d:\exit time option\option data"
OUTPUT_FINAL_FILE = str(BASE_DIR / 'Ramp_Rider_070_030_Fast_Multiprocess_Backtest.xlsx')

LOT_SIZE = 65  # NIFTY lot size set to 65 as requested

# ================= EXPIRY LOGIC =================
def get_expiry_date(entry_date):
    """
    Combined Expiry Logic:
    1. Thursday Regime (until Aug 30, 2025):
       - Tue, Wed, Thu -> Next Week's Thursday.
       - Fri, Mon -> This Week's Thursday.
    2. Tuesday Regime (from Sep 1, 2025):
       - Wed, Thu -> Upcoming Tuesday (same week).
       - Fri, Mon, Tue -> Next Week's Tuesday.
    3. Transition Point:
       - Aug 26 to Aug 30, 2025 -> Sep 2, 2025.
    4. Holiday Expiry Shift:
       - Falls back to the previous trading day if the expiry is a holiday.
    """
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

    # 1. Transition Override (Aug 26 - Aug 31, 2025)
    if datetime.date(2025, 8, 26) <= entry_date_only <= datetime.date(2025, 8, 31):
        target_expiry = datetime.date(2025, 9, 2)
        final_expiry = holidays.get(target_expiry, target_expiry)
        return final_expiry, False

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

    # Apply holiday shifts
    final_expiry = holidays.get(target_expiry, target_expiry)
    return final_expiry, False

def build_options_path_cache(options_data_root):
    cache = {}
    for root, _, files in os.walk(options_data_root):
        for f in files:
            if f.lower().endswith('.csv'):
                m = re.search(r'(\d{8})\.csv$', f, re.IGNORECASE)
                if m:
                    cache[m.group(1)] = os.path.join(root, f)
    return cache

@lru_cache(maxsize=8)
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
            elif 'high' in cleaned_col: col_map[col] = 'High'
            elif 'low' in cleaned_col: col_map[col] = 'Low'
            elif 'close' in cleaned_col: col_map[col] = 'Close'
        day_df = day_df.rename(columns=col_map)
        needed = [c for c in ['Ticker', 'Date', 'Time', 'Open', 'High', 'Low', 'Close'] if c in day_df.columns]
        day_df = day_df[needed]
    else:
        day_df = pd.read_csv(csv_path, header=None, engine='c', on_bad_lines='skip', usecols=[0, 1, 2, 3, 4, 5, 6])
        day_df.columns = ['Ticker', 'Date', 'Time', 'Open', 'High', 'Low', 'Close'][:len(day_df.columns)]

    day_df = day_df.loc[:, ~day_df.columns.duplicated()]

    if 'Ticker' in day_df.columns:
        day_df['Ticker'] = day_df['Ticker'].astype(str).str.strip()
        day_df = day_df[day_df['Ticker'].str.startswith('NIFTY') & (~day_df['Ticker'].str.upper().isin(['TICKER', 'SYMBOL']))]

    if 'Date' in day_df.columns:
        day_df['Date'] = day_df['Date'].astype(str).str.strip()
        day_df = day_df[~day_df['Date'].str.upper().isin(['DATE'])]

    if 'Time' in day_df.columns:
        day_df['Time'] = day_df['Time'].astype(str).str.strip()
        day_df = day_df[~day_df['Time'].str.upper().isin(['TIME'])]

    ticker_set = set(day_df['Ticker'].unique()) if 'Ticker' in day_df.columns else set()
    return day_df, ticker_set

def get_ticker_candles(day_df, ticker):
    sub = day_df[day_df['Ticker'] == ticker].copy()
    if sub.empty:
        return sub
    
    sub['Open'] = pd.to_numeric(sub['Open'], errors='coerce')
    sub['High'] = pd.to_numeric(sub.get('High', sub['Open']), errors='coerce')
    sub['Low'] = pd.to_numeric(sub.get('Low', sub['Open']), errors='coerce')
    sub['Close'] = pd.to_numeric(sub['Close'], errors='coerce')
    sub['timestamp'] = pd.to_datetime(sub['Date'] + " " + sub['Time'], dayfirst=True, errors='coerce')
    sub = sub.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    return sub[['timestamp', 'Open', 'High', 'Low', 'Close']]

def process_single_trade_worker(trade_info, options_cache):
    entry_ts = pd.to_datetime(trade_info['entry_ts'])
    direction = trade_info['direction']
    
    if pd.isna(trade_info.get('strike_070')) or pd.isna(trade_info.get('strike_030')):
        return None

    strike_070 = int(float(trade_info['strike_070']))  # Sell leg
    strike_030 = int(float(trade_info['strike_030']))  # Buy leg
    next_entry_ts = pd.to_datetime(trade_info['next_entry_ts']) if trade_info.get('next_entry_ts') else None

    trade_date = entry_ts.date()
    target_exp, _ = get_expiry_date(entry_ts)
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
                calc_exp_str = target_exp.strftime('%d%b%y').upper()
                alt_l1 = f"NIFTY{calc_exp_str}{strike_030}{opt_type}.NFO"
                alt_l2 = f"NIFTY{calc_exp_str}{strike_070}{opt_type}.NFO"
                if alt_l1 in ticker_set and alt_l2 in ticker_set:
                    leg1_ticker, leg2_ticker = alt_l1, alt_l2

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

    # RULE 1: ENTRY TIME HANDLING (09:15 - 09:20 Window)
    # If entry timestamp is between 09:15:00 and 09:20:00, take entry at 09:20:00 OPEN
    entry_ts_candle = entry_ts.replace(second=0, microsecond=0)
    if time(9, 15) <= entry_ts_candle.time() <= time(9, 20):
        entry_target_time = entry_ts_candle.replace(hour=9, minute=20, second=0)
    else:
        entry_target_time = entry_ts_candle

    leg1_candles = leg1_combined[leg1_combined['timestamp'] >= entry_target_time]
    leg2_candles = leg2_combined[leg2_combined['timestamp'] >= entry_target_time]

    if leg1_candles.empty or leg2_candles.empty:
        return None

    # Entry price is OPEN price at entry_target_time
    p_leg1_buy_entry = float(leg1_candles.iloc[0]['Open'])  # Buy 0.30 Delta
    p_leg2_sell_entry = float(leg2_candles.iloc[0]['Open']) # Sell 0.70 Delta
    actual_entry_time = leg1_candles.iloc[0]['timestamp']

    entry_spread_price = p_leg2_sell_entry - p_leg1_buy_entry
    initial_credit_rupees = entry_spread_price * LOT_SIZE
    
    # Initial SL: Fixed -₹3,000 SL Rule
    initial_sl_rupees = -3000.0

    common_ts = sorted(list(
        set(leg1_candles['timestamp']) &
        set(leg2_candles['timestamp'])
    ))

    if not common_ts:
        return None

    map1_open = dict(zip(leg1_candles['timestamp'], leg1_candles['Open']))
    map1_close = dict(zip(leg1_candles['timestamp'], leg1_candles['Close']))
    map1_low = dict(zip(leg1_candles['timestamp'], leg1_candles['Low']))

    map2_open = dict(zip(leg2_candles['timestamp'], leg2_candles['Open']))
    map2_close = dict(zip(leg2_candles['timestamp'], leg2_candles['Close']))
    map2_low = dict(zip(leg2_candles['timestamp'], leg2_candles['Low']))

    # ================= DYNAMIC TSL STATE ENGINE =================
    highest_profit_reached = -999999.0
    tsl_active = False
    active_locked_profit = None
    exit_time = None
    exit_type = None
    exit_p1, exit_p2 = None, None

    for ts in common_ts:
        is_morning = (time(9, 15) <= ts.time() <= time(9, 20))
        m_ts = ts.replace(hour=9, minute=20, second=0) if is_morning else ts
        
        # Check Next Signal Exit
        if next_entry_ts and ts >= next_entry_ts:
            exit_time = m_ts if is_morning else ts
            exit_type = "SIGNAL_CHANGE_EXIT"
            exit_p1 = map1_close.get(m_ts, map1_close[ts])
            exit_p2 = map2_close.get(m_ts, map2_close[ts])
            break

        # Evaluate real-time spread PnL on CLOSE price
        pnl_points_close = (p_leg2_sell_entry - map2_close[ts]) + (map1_close[ts] - p_leg1_buy_entry)
        current_profit_rupees = pnl_points_close * LOT_SIZE

        if current_profit_rupees > highest_profit_reached:
            highest_profit_reached = current_profit_rupees

        # 1. Check Target Max Profit (₹3,000) Exit (evaluates on CLOSE price)
        if current_profit_rupees >= 3000.0 or highest_profit_reached >= 3000.0:
            exit_time = m_ts if is_morning else ts
            exit_type = "TARGET_3000_HIT"
            exit_p1 = map1_close.get(m_ts, map1_close[ts]) if is_morning else map1_close[ts]
            exit_p2 = map2_close.get(m_ts, map2_close[ts]) if is_morning else map2_close[ts]
            break

        # 2. Dynamic TSL Activation & Lock Calculation (Threshold = ₹2,000)
        if highest_profit_reached >= 2000.0:
            tsl_active = True
            calculated_lock = math.floor(highest_profit_reached / 100.0) * 100.0 - 1900.0
            if active_locked_profit is None:
                active_locked_profit = max(100.0, calculated_lock)
            else:
                active_locked_profit = max(active_locked_profit, calculated_lock)

        # 3. Check Dynamic TSL Trigger Condition: current_profit_rupees <= active_locked_profit
        if tsl_active and active_locked_profit is not None:
            if current_profit_rupees <= active_locked_profit:
                exit_time = m_ts if is_morning else ts
                exit_type = "DYNAMIC_TSL_HIT"
                exit_p1 = map1_close.get(m_ts, map1_close[ts]) if is_morning else map1_close[ts]
                exit_p2 = map2_close.get(m_ts, map2_close[ts]) if is_morning else map2_close[ts]
                break

        # 4. Check Initial SL Breach (Before TSL activation)
        if not tsl_active and current_profit_rupees <= initial_sl_rupees:
            exit_time = m_ts if is_morning else ts
            exit_type = "INITIAL_SL_HIT"
            exit_p1 = map1_close.get(m_ts, map1_close[ts]) if is_morning else map1_close[ts]
            exit_p2 = map2_close.get(m_ts, map2_close[ts]) if is_morning else map2_close[ts]
            break

    # Expiry / Data End Fallback
    if exit_time is None and common_ts:
        last_ts = common_ts[-1]
        is_morning_last = (time(9, 15) <= last_ts.time() <= time(9, 20))
        m_ts_last = last_ts.replace(hour=9, minute=20, second=0) if is_morning_last else last_ts
        exit_time = m_ts_last
        if last_ts.date() >= target_exp:
            exit_type = "EXPIRY_EXIT"
        else:
            exit_type = "END_OF_DATA_EXIT"
        exit_p1 = map1_close.get(m_ts_last, map1_close[last_ts])
        exit_p2 = map2_close.get(m_ts_last, map2_close[last_ts])

    # Final PnL Calculation with LOT_SIZE = 65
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
        'Lot_Size': LOT_SIZE,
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

def main():
    print("======================================================================", flush=True)
    print("  FAST MULTIPROCESS RAMP RIDER 070-030 BACKTESTER (LOT SIZE = 65)", flush=True)
    print("======================================================================", flush=True)

    options_cache = build_options_path_cache(OPTIONS_DATA_ROOT)

    print(f"\nLoading trades from: {INPUT_TRADES_FILE}...", flush=True)
    trades_df = pd.read_excel(INPUT_TRADES_FILE)
    print(f"Total raw trade signals: {len(trades_df)}", flush=True)

    trades_df = trades_df.dropna(subset=['confirmation_time', 'strike_070', 'strike_030']).reset_index(drop=True)
    trades_df['confirmation_time'] = pd.to_datetime(trades_df['confirmation_time'])
    trades_df = trades_df.sort_values('confirmation_time').reset_index(drop=True)

    total_valid = len(trades_df)
    trade_tasks = []

    for i in range(total_valid):
        row = trades_df.iloc[i]
        next_ts = trades_df.iloc[i+1]['confirmation_time'] if i < total_valid - 1 else None
        
        info = {
            'entry_ts': str(row['confirmation_time']),
            'direction': row['signal_direction'],
            'option_type': row.get('option_type', None),
            'expiry': str(row['expiry']) if pd.notna(row.get('expiry')) else None,
            'strike_070': row['strike_070'],
            'strike_030': row['strike_030'],
            'next_entry_ts': str(next_ts) if next_ts else None
        }
        trade_tasks.append(info)

    max_workers = min(os.cpu_count() or 4, 16)
    print(f"\nLaunching fast backtest across {max_workers} CPU worker processes...", flush=True)

    results = []
    completed_count = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_trade_worker, info, options_cache) for info in trade_tasks]
        for f in as_completed(futures):
            completed_count += 1
            res = f.result()
            if res is not None:
                results.append(res)
            if completed_count % 100 == 0 or completed_count == total_valid:
                print(f"  Processed {completed_count}/{total_valid} trades ({len(results)} successful)...", flush=True)

    print(f"\nSuccessfully simulated {len(results)} trades.", flush=True)
    if not results:
        print("[WARNING] No trades were successfully processed.")
        return

    df_results = pd.DataFrame(results).sort_values('Signal_Time').reset_index(drop=True)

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
        'Lot_Size': LOT_SIZE,
        'Total_PnL_Rupees': round(total_pnl_rs, 2),
        'Avg_PnL_Per_Trade_Rupees': round(avg_pnl_rs, 2)
    }])

    print("\n" + "="*70)
    print("      FAST MULTIPROCESS SPREAD PERFORMANCE SUMMARY (LOT SIZE = 65)")
    print("="*70)
    print(df_summary.to_string(index=False))
    print("="*70)

    exit_type_summary = df_results.groupby('Exit_Type').agg(
        Trades=('Trade_PnL_Rupees', 'count'),
        Total_PnL_Rs=('Trade_PnL_Rupees', 'sum'),
        Avg_PnL_Rs=('Trade_PnL_Rupees', 'mean')
    ).reset_index()
    print("\nBreakdown by Exit Type:")
    print(exit_type_summary.to_string(index=False))

    target_path = OUTPUT_FINAL_FILE
    try:
        with pd.ExcelWriter(target_path, engine='xlsxwriter') as writer:
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            apply_professional_format(writer, df_summary, 'Summary')
            exit_type_summary.to_excel(writer, sheet_name='Exit_Type_Breakdown', index=False)
            apply_professional_format(writer, exit_type_summary, 'Exit_Type_Breakdown')
            df_results.to_excel(writer, sheet_name='Trade_Details', index=False)
            apply_professional_format(writer, df_results, 'Trade_Details')
        print(f"\n[SUCCESS] Results saved to: {target_path}")
    except PermissionError:
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        target_path = OUTPUT_FINAL_FILE.replace('.xlsx', f'_{ts_str}.xlsx')
        print(f"\n[WARNING] File open in Excel. Saving to {target_path}...")
        with pd.ExcelWriter(target_path, engine='xlsxwriter') as writer:
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            apply_professional_format(writer, df_summary, 'Summary')
            exit_type_summary.to_excel(writer, sheet_name='Exit_Type_Breakdown', index=False)
            apply_professional_format(writer, exit_type_summary, 'Exit_Type_Breakdown')
            df_results.to_excel(writer, sheet_name='Trade_Details', index=False)
            apply_professional_format(writer, df_results, 'Trade_Details')
        print(f"[SUCCESS] Results saved to: {target_path}")

if __name__ == "__main__":
    main()
