import pandas as pd
import numpy as np
import os
import datetime
from datetime import time, timedelta
import re
import warnings
from collections import OrderedDict
import gc
import numba
from numba import njit, prange

warnings.filterwarnings("ignore")

MAX_WORKER_THREADS = min(8, max(1, (os.cpu_count() or 4) - 2))
numba.set_num_threads(MAX_WORKER_THREADS)
print(f"[CONFIG] Numba parallel worker threads set to: {MAX_WORKER_THREADS}")

# ================= CONFIGURATION =================
BASE_DIR = r"E:\option data"
INPUT_SIGNALS_FILE = os.path.join(BASE_DIR, "client strategy kishan bhai", "optimizer_engine", "results", "signals_config1_240M_30M.csv")
OPTIONS_DATA_ROOT = BASE_DIR  # year/month folders with GFDLNFO_OPTIONS_DDMMYYYY.csv
BASE_OUTPUT_DIR = os.path.join(BASE_DIR, "client strategy kishan bhai", "optimizer_output")
OUTPUT_FINAL_FILE = os.path.join(BASE_OUTPUT_DIR, 'strike_opt_config1_240M_30M.xlsx')

SIGNAL_START_YEAR = 2024

if not os.path.exists(BASE_OUTPUT_DIR):
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

SL_VALUES = list(range(10, 101, 5))
TP_VALUES = list(range(10, 101, 5))

OTM_OFFSETS = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]

MARKET_CLOSE_TIME = time(15, 29)
EXPIRY_ROLLOVER_TIME = time(9, 30)

TICKER_REGEX = re.compile(r'^NIFTY(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)\.NFO$')
DATE_REGEX = re.compile(r'(\d{8})\.csv$', re.IGNORECASE)

# ================= HELPERS & FAST INDEXING =================
_options_file_index = {}
_exp_cache = {}
_loaded_csv_cache = OrderedDict()
MAX_CACHE_FILES = 30


def build_options_index(options_data_root):
    global _options_file_index
    _options_file_index = {}
    for root, dirs, files in os.walk(options_data_root):
        if 'SENSEX' in root.upper():
            continue
        for f in files:
            if f.endswith('.csv') and 'SENSEX' not in f.upper():
                m = DATE_REGEX.search(f)
                if m:
                    date_key = m.group(1)
                    _options_file_index[date_key] = os.path.join(root, f)
    print(f"[OK] Indexed {len(_options_file_index):,} daily options CSV files.", flush=True)


def get_options_filepath(date_obj):
    if date_obj is None or pd.isna(date_obj):
        return None
    date_str = date_obj.strftime('%d%m%Y')
    return _options_file_index.get(date_str, None)


def get_available_expiries_for_date(csv_path):
    if not csv_path or not os.path.exists(csv_path):
        return {}
    if csv_path in _exp_cache:
        return _exp_cache[csv_path]
    exp_map = {}
    try:
        with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
            header = f.readline()  # skip header
            if not header.startswith('NIFTY'):
                f.seek(0)
            for line in f:
                if line.startswith('NIFTY'):
                    comma_pos = line.find(',')
                    if comma_pos != -1:
                        tick = line[:comma_pos].strip()
                        m = TICKER_REGEX.match(tick)
                        if m:
                            exp_str = m.group(1)
                            if exp_str not in exp_map.values():
                                try:
                                    dt = datetime.datetime.strptime(exp_str, '%d%b%y').date()
                                    exp_map[dt] = exp_str
                                except Exception:
                                    pass
    except Exception:
        pass
    _exp_cache[csv_path] = exp_map
    return exp_map


def get_actual_historical_monthly_expiry(entry_date, available_exp_map):
    if not available_exp_map:
        return None, None
    entry_d = entry_date.date() if hasattr(entry_date, 'date') else entry_date
    entry_time_val = entry_date.time() if hasattr(entry_date, 'time') else time(9, 15)

    y, m = entry_d.year, entry_d.month

    curr_month_exps = [d for d in available_exp_map.keys() if d.year == y and d.month == m]
    if curr_month_exps:
        curr_monthly = max(curr_month_exps)
        if entry_d < curr_monthly or (entry_d == curr_monthly and entry_time_val < EXPIRY_ROLLOVER_TIME):
            return curr_monthly, available_exp_map[curr_monthly]

    nm = m + 1
    ny = y
    if nm > 12:
        nm = 1
        ny += 1
    next_month_exps = [d for d in available_exp_map.keys() if d.year == ny and d.month == nm]
    if next_month_exps:
        next_monthly = max(next_month_exps)
        return next_monthly, available_exp_map[next_monthly]

    future_exps = [d for d in available_exp_map.keys() if d > entry_d or (d == entry_d and entry_time_val < EXPIRY_ROLLOVER_TIME)]
    if future_exps:
        fut_monthly = min(future_exps)
        return fut_monthly, available_exp_map[fut_monthly]
    return None, None


def load_options_csv_cached(file_path):
    if not file_path or not os.path.exists(file_path):
        return None
    if file_path in _loaded_csv_cache:
        _loaded_csv_cache.move_to_end(file_path)
        return _loaded_csv_cache[file_path]
    try:
        day_df = pd.read_csv(file_path, engine='c', on_bad_lines='skip')
        if len(day_df.columns) >= 7:
            day_df = day_df.iloc[:, :7]
            day_df.columns = ['Ticker', 'Date', 'Time', 'Open', 'High', 'Low', 'Close']
            day_df['Ticker'] = day_df['Ticker'].astype(str).str.strip()
            for col in ['Open', 'High', 'Low', 'Close']:
                day_df[col] = pd.to_numeric(day_df[col], errors='coerce')
            day_df['Date'] = pd.to_datetime(day_df['Date'], dayfirst=True, errors='coerce').dt.date

            _loaded_csv_cache[file_path] = day_df
            _loaded_csv_cache.move_to_end(file_path)

            if len(_loaded_csv_cache) > MAX_CACHE_FILES:
                _loaded_csv_cache.popitem(last=False)
            return day_df
    except Exception:
        pass
    return None


def apply_professional_format(writer, df, sheet_name):
    workbook = writer.book
    worksheet = writer.sheets[sheet_name]
    header_format = workbook.add_format({'bold': True, 'bg_color': '#D7E4BC', 'border': 1, 'align': 'center'})
    for col_num, value in enumerate(df.columns.values):
        worksheet.write(0, col_num, value, header_format)
        if not df.empty:
            series = df[value].dropna().astype(str)
            if not series.empty:
                max_len = max(series.map(len).max(), len(str(value))) + 2
            else:
                max_len = len(str(value)) + 2
        else:
            max_len = len(str(value)) + 2
        worksheet.set_column(col_num, col_num, min(max_len, 45))


# ================= NUMBA JIT MULTI-LEG PARALLEL OPTIMIZER =================
@njit(parallel=True, cache=True)
def run_grid_sweep_jit(
    flat_candles,
    leg_start_indices,
    leg_lengths,
    leg_entry_prices,
    leg_max_ts_list,
    leg_is_rollover,
    trade_leg_offsets,
    trade_num_legs,
    sl_values,
    tp_values
):
    num_sl = len(sl_values)
    num_tp = len(tp_values)
    num_trades = len(trade_num_legs)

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
                num_legs = trade_num_legs[i]
                start_l_idx = trade_leg_offsets[i]

                trade_pnl = 0.0
                for l in range(num_legs):
                    leg_idx = start_l_idx + l
                    ep = leg_entry_prices[leg_idx]
                    tp_level = ep + tp
                    sl_level = ep - sl

                    max_ts = leg_max_ts_list[leg_idx]
                    is_rollover = leg_is_rollover[leg_idx]

                    start_c = leg_start_indices[leg_idx]
                    len_c = leg_lengths[leg_idx]

                    leg_exit_price = 0.0
                    leg_exit_type = 0

                    if len_c > 0:
                        for j in range(len_c):
                            idx = start_c + j
                            c_ts = flat_candles[idx, 0]
                            c_open = flat_candles[idx, 1]
                            c_high = flat_candles[idx, 2]
                            c_low = flat_candles[idx, 3]
                            c_close = flat_candles[idx, 4]

                            if c_low <= sl_level:
                                leg_exit_price = c_open if c_open <= sl_level else sl_level
                                leg_exit_type = 1
                                break

                            if c_high >= tp_level:
                                leg_exit_price = c_open if c_open >= tp_level else tp_level
                                leg_exit_type = 2
                                break

                            if max_ts > 0 and c_ts >= max_ts:
                                leg_exit_price = c_open if c_ts == max_ts else c_close
                                leg_exit_type = 3 if is_rollover == 1 else 4
                                break

                        if leg_exit_type == 0:
                            leg_exit_price = flat_candles[start_c + len_c - 1, 4]

                        leg_pnl = leg_exit_price - ep
                        trade_pnl += leg_pnl

                        if leg_exit_type in (1, 2, 4):
                            break

                total_pnl += trade_pnl
                if trade_pnl > 0:
                    total_wins += 1
                elif trade_pnl < 0:
                    total_losses += 1

            pnls[s_idx, t_idx] = total_pnl
            wins[s_idx, t_idx] = total_wins
            losses[s_idx, t_idx] = total_losses

    return pnls, wins, losses


def get_detailed_rows(trade_data_list, sl, tp):
    detailed_rows = []
    for t_data in trade_data_list:
        legs = t_data['legs']
        trade_pnl = 0.0
        final_exit_type = None
        final_exit_time = None
        last_exit_price = None
        legs_info = []

        for l_idx, leg in enumerate(legs):
            monitoring_candles = leg['candles']
            entry_price = leg['entry_price']
            tp_level = entry_price + tp
            sl_level = entry_price - sl

            target_exit_ts = leg['target_exit_ts']
            max_ts = target_exit_ts.timestamp() if target_exit_ts else 0
            is_rollover = leg['is_rollover']

            leg_exit_type = None
            leg_exit_price = None
            leg_exit_time = None

            for candle in monitoring_candles:
                c_ts_float = candle[0]
                c_dt = datetime.datetime.utcfromtimestamp(c_ts_float)
                c_open = candle[1]
                c_high = candle[2]
                c_low = candle[3]
                c_close = candle[4]

                if c_low <= sl_level:
                    leg_exit_type = "SL"
                    leg_exit_price = c_open if c_open <= sl_level else sl_level
                    leg_exit_time = c_dt
                    break

                if c_high >= tp_level:
                    leg_exit_type = "TP"
                    leg_exit_price = c_open if c_open >= tp_level else tp_level
                    leg_exit_time = c_dt
                    break

                if max_ts > 0 and c_ts_float >= max_ts:
                    leg_exit_type = "EXPIRY_ROLLOVER_0930" if is_rollover else "SIGNAL_EXIT"
                    leg_exit_price = c_open if c_ts_float == max_ts else c_close
                    leg_exit_time = c_dt
                    break

            if leg_exit_type is None and monitoring_candles:
                last_c = monitoring_candles[-1]
                leg_exit_type = "DATA_END"
                leg_exit_price = float(last_c[4])
                leg_exit_time = datetime.datetime.utcfromtimestamp(last_c[0])

            leg_pnl = leg_exit_price - entry_price if leg_exit_price is not None else 0.0
            trade_pnl += leg_pnl

            legs_info.append(f"Leg{l_idx+1}:{leg['ticker']} (Entry:{entry_price:.2f}, Exit:{leg_exit_price:.2f}, Type:{leg_exit_type}, PnL:{leg_pnl:.2f})")

            final_exit_type = leg_exit_type
            final_exit_time = leg_exit_time
            last_exit_price = leg_exit_price

            if leg_exit_type in ("SL", "TP", "SIGNAL_EXIT", "DATA_END"):
                break

        detailed_rows.append({
            'Trade_Number': t_data['trade_number'],
            'Date_Time': t_data['trade_date_time'],
            'Signal_Direction': t_data['direction'],
            'Type': t_data['target_type'],
            'Strike': t_data['target_strike'],
            'Spot_Nifty': t_data['nifty_spot'],
            'Total_Legs': len(legs),
            'Initial_Option_Ticker': legs[0]['ticker'],
            'Initial_Entry_Time': legs[0]['actual_entry_time'].strftime('%Y-%m-%d %H:%M:%S') if legs[0]['actual_entry_time'] else None,
            'Signal_Exit_Time': t_data['signal_exit_ts'].strftime('%Y-%m-%d %H:%M:%S') if t_data['signal_exit_ts'] else None,
            'Final_Exit_Time': final_exit_time.strftime('%Y-%m-%d %H:%M:%S') if final_exit_time else None,
            'Final_Exit_Price': last_exit_price,
            'Final_Exit_Type': final_exit_type,
            'Total_Trade_PnL': round(trade_pnl, 2),
            'Leg_Execution_Details': " | ".join(legs_info)
        })
    return detailed_rows


# ================= CORE MAIN ENGINE =================
def main():
    print("==========================================================================")
    print("  NIFTY STRIKE OPTIMIZER — SIGNALS 2024-2026 — SL/TP 10..100")
    print("  (09:30 AM MONTHLY EXPIRY ROLLOVER, EXIT ON NEXT OPPOSITE SIGNAL)")
    print("==========================================================================")

    build_options_index(OPTIONS_DATA_ROOT)

    print(f"\nLoading signals from: {INPUT_SIGNALS_FILE}...")
    df_sig = pd.read_csv(INPUT_SIGNALS_FILE)
    print(f"[INFO] Raw signals in file: {len(df_sig)}")

    df_sig['Signal_Timestamp'] = pd.to_datetime(df_sig['Trade_Entry_Time_Next_Candle_Open'], errors='coerce')
    df_sig['NIFTY_Close'] = pd.to_numeric(df_sig['Trade_Entry_Price_Next_Candle_Open'], errors='coerce')
    df_sig = df_sig.dropna(subset=['Signal_Timestamp', 'NIFTY_Close'])
    # Strip timezone (+05:30) if present
    if df_sig['Signal_Timestamp'].dt.tz is not None:
        df_sig['Signal_Timestamp'] = df_sig['Signal_Timestamp'].dt.tz_localize(None)
    df_sig = df_sig.sort_values('Signal_Timestamp').reset_index(drop=True)

    # Keep only signals from 2024 onwards
    df_sig = df_sig[df_sig['Signal_Timestamp'].dt.year >= SIGNAL_START_YEAR].reset_index(drop=True)
    print(f"[INFO] Signals kept (2024 onwards): {len(df_sig)}")

    # Build trades POSITIONAL: exit = next opposite signal (hold overnight,
    # expiry rollover legs active). Entry = next-5M-open timestamp.
    trades = []
    current_trade = None
    for _, row in df_sig.iterrows():
        ts = row['Signal_Timestamp']
        sig = str(row['Signal_Type']).strip().upper()
        spot = float(row['NIFTY_Close'])
        if current_trade is None:
            current_trade = {'entry_ts': ts, 'sig': sig, 'entry_spot': spot}
        else:
            if sig != current_trade['sig']:
                current_trade['exit_ts'] = ts
                trades.append(current_trade)
                current_trade = {'entry_ts': ts, 'sig': sig, 'entry_spot': spot}
            # same-direction signals while in trade: ignored (position already open)
    if current_trade is not None:
        current_trade['exit_ts'] = None  # open at end; legs use rollover logic
        trades.append(current_trade)

    print(f"[INFO] Trades built from signals: {len(trades)}")
    if trades:
        print(f"         First: {trades[0]['entry_ts']}  Last: {trades[-1]['entry_ts']}")

    total_trades = len(trades)

    print("\nPre-extracting multiday option candles & chaining rollover legs...")

    OTM_candles = {offset: [] for offset in OTM_OFFSETS}

    for i in range(total_trades):
        if (i + 1) % 25 == 0 or i + 1 == total_trades or i == 0:
            print(f"  [PROGRESS] Extracting trade {i + 1}/{total_trades} ({(i + 1)/total_trades*100:.1f}%)...", flush=True)

        trade = trades[i]
        t_no = i + 1
        entry_ts = trade['entry_ts']
        exit_ts = trade['exit_ts']
        spot_val = trade['entry_spot']

        sig_raw = trade['sig']
        target_type = 'CE' if 'BUY' in sig_raw else 'PE'
        direction = 'LONG' if target_type == 'CE' else 'SHORT'

        atm_strike = int(np.floor((float(spot_val) + 25.0) / 50.0)) * 50

        for offset in OTM_OFFSETS:
            t_strike = atm_strike + (offset * 50) if target_type == 'CE' else atm_strike - (offset * 50)

            trade_legs = []
            curr_leg_start_ts = entry_ts

            while True:
                curr_leg_start_date = curr_leg_start_ts.date()
                csv_path = get_options_filepath(curr_leg_start_date)
                if not csv_path or not os.path.exists(csv_path):
                    break

                avail_exp_map = get_available_expiries_for_date(csv_path)
                exp_date, exp_str = get_actual_historical_monthly_expiry(curr_leg_start_ts, avail_exp_map)

                if not exp_str or not exp_date:
                    break

                t_ticker = f"NIFTY{exp_str}{t_strike}{target_type}.NFO"
                rollover_ts = datetime.datetime.combine(exp_date, EXPIRY_ROLLOVER_TIME)

                if exit_ts is not None and pd.notna(exit_ts):
                    if exit_ts <= rollover_ts:
                        leg_target_exit_ts = exit_ts
                        is_rollover = False
                    else:
                        leg_target_exit_ts = rollover_ts
                        is_rollover = True
                else:
                    leg_target_exit_ts = rollover_ts
                    is_rollover = True

                effective_search_end_date = leg_target_exit_ts.date()

                search_dates = []
                d_c = curr_leg_start_date
                while d_c <= effective_search_end_date:
                    search_dates.append(d_c)
                    d_c += timedelta(days=1)

                leg_candles = []
                leg_entry_price = None
                leg_actual_entry_time = None

                for s_date in search_dates:
                    f_path = get_options_filepath(s_date)
                    if not f_path or not os.path.exists(f_path):
                        continue
                    day_df = load_options_csv_cached(f_path)
                    if day_df is None or day_df.empty:
                        continue
                    opt_data = day_df[day_df['Ticker'] == t_ticker]
                    if opt_data.empty:
                        continue

                    opt_data = opt_data.copy()
                    opt_data['ts'] = pd.to_datetime(
                        opt_data['Date'].astype(str) + ' ' + opt_data['Time'].astype(str),
                        errors='coerce')
                    opt_data = opt_data.dropna(subset=['ts']).sort_values('ts')

                    if s_date == curr_leg_start_date:
                        opt_data = opt_data[opt_data['ts'] >= curr_leg_start_ts]
                        if opt_data.empty:
                            continue
                        if leg_entry_price is None:
                            leg_entry_price = float(opt_data.iloc[0]['Open'])
                            leg_actual_entry_time = opt_data.iloc[0]['ts']

                    vals = opt_data[['ts', 'Open', 'High', 'Low', 'Close']].values
                    for v in vals:
                        leg_candles.append([v[0].timestamp(), float(v[1]), float(v[2]), float(v[3]), float(v[4])])

                if leg_candles and leg_entry_price is not None:
                    trade_legs.append({
                        'ticker': t_ticker,
                        'calc_expiry': exp_date,
                        'candles': leg_candles,
                        'entry_price': leg_entry_price,
                        'actual_entry_time': leg_actual_entry_time,
                        'target_exit_ts': leg_target_exit_ts,
                        'is_rollover': is_rollover
                    })
                else:
                    break

                if not is_rollover:
                    break
                else:
                    curr_leg_start_ts = rollover_ts

            if trade_legs:
                OTM_candles[offset].append({
                    'trade_number': t_no,
                    'legs': trade_legs,
                    'target_strike': t_strike,
                    'nifty_spot': spot_val,
                    'direction': direction,
                    'target_type': target_type,
                    'trade_date_time': entry_ts,
                    'signal_exit_ts': exit_ts
                })

    print("\nPre-extraction finished. Valid Trades triggered per OTM type:")
    for offset in OTM_OFFSETS:
        offset_name = "ATM" if offset == 0 else (f"ITM{abs(offset)}" if offset < 0 else f"OTM{offset}")
        print(f"  - {offset_name}: {len(OTM_candles[offset])} trades triggered.")

    _loaded_csv_cache.clear()
    gc.collect()
    print("[OK] CSV cache cleared and garbage collection run.")

    # -----------------------------------------------------------------
    # PHASE 2: MULTI-LEG NUMBA JIT PARALLEL OPTIMIZATION
    # -----------------------------------------------------------------
    print(f"\nRunning Multi-leg JIT parallel parameter sweep ({len(SL_VALUES)}x{len(TP_VALUES)} combinations)...")

    sl_values = np.array(SL_VALUES, dtype=np.float64)
    tp_values = np.array(TP_VALUES, dtype=np.float64)

    comparison_summary_rows = []
    detailed_best_dataframes = {}

    for offset in OTM_OFFSETS:
        offset_name = "ATM" if offset == 0 else (f"ITM{abs(offset)}" if offset < 0 else f"OTM{offset}")
        trade_data_list = OTM_candles[offset]

        if not trade_data_list:
            print(f"\n[WARNING] No trades triggered for {offset_name}. Skipping scan.")
            continue

        print(f"\nScanning grid scenarios for {offset_name}...")

        flat_candles_list = []
        leg_start_indices = []
        leg_lengths = []
        leg_entry_prices = []
        leg_max_ts_list = []
        leg_is_rollover = []

        trade_leg_offsets = []
        trade_num_legs = []

        current_candle_idx = 0
        current_leg_idx = 0

        for t_data in trade_data_list:
            legs = t_data['legs']
            trade_leg_offsets.append(current_leg_idx)
            trade_num_legs.append(len(legs))

            for leg in legs:
                candles = leg['candles']
                if candles:
                    c_arr = np.array(candles, dtype=np.float64)
                    flat_candles_list.append(c_arr)
                    leg_start_indices.append(current_candle_idx)
                    leg_lengths.append(len(candles))
                    current_candle_idx += len(candles)
                else:
                    leg_start_indices.append(current_candle_idx)
                    leg_lengths.append(0)

                leg_entry_prices.append(float(leg['entry_price']))
                t_exit_ts = leg['target_exit_ts']
                leg_max_ts_list.append(t_exit_ts.timestamp() if t_exit_ts else 0.0)
                leg_is_rollover.append(1 if leg['is_rollover'] else 0)
                current_leg_idx += 1

        flat_candles = np.vstack(flat_candles_list) if flat_candles_list else np.empty((0, 5), dtype=np.float64)
        leg_start_indices = np.array(leg_start_indices, dtype=np.int64)
        leg_lengths = np.array(leg_lengths, dtype=np.int64)
        leg_entry_prices = np.array(leg_entry_prices, dtype=np.float64)
        leg_max_ts_list = np.array(leg_max_ts_list, dtype=np.float64)
        leg_is_rollover = np.array(leg_is_rollover, dtype=np.int32)
        trade_leg_offsets = np.array(trade_leg_offsets, dtype=np.int64)
        trade_num_legs = np.array(trade_num_legs, dtype=np.int64)

        pnls, wins, losses = run_grid_sweep_jit(
            flat_candles,
            leg_start_indices,
            leg_lengths,
            leg_entry_prices,
            leg_max_ts_list,
            leg_is_rollover,
            trade_leg_offsets,
            trade_num_legs,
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

        comparison_summary_rows.append(offset_df)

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
        print(f"[FINISHED {offset_name}] Best: SL={best_sl}, TP={best_tp} with Total PnL: {best_pnl_val:.2f} pts")

    if comparison_summary_rows:
        final_optimizer_summary = pd.concat(comparison_summary_rows).sort_values('Total_Points_PnL', ascending=False).reset_index(drop=True)

        print("\n" + "=" * 75)
        print("             TOP 15 PARAMETER COMBINATIONS ACROSS ALL OTM/ITM TYPES")
        print("===========================================================================")
        print(final_optimizer_summary.head(15).to_string(index=False))
        print("===========================================================================")

        # Also best row per strike type
        best_per_type = final_optimizer_summary.loc[final_optimizer_summary.groupby('Option_Type')['Total_Points_PnL'].idxmax()]
        print("\nBEST COMBINATION PER STRIKE TYPE:")
        print(best_per_type.to_string(index=False))

        out_file = OUTPUT_FINAL_FILE
        try:
            with pd.ExcelWriter(out_file, engine='xlsxwriter') as writer:
                final_optimizer_summary.to_excel(writer, sheet_name='Strike_Sweep_Summary', index=False)
                apply_professional_format(writer, final_optimizer_summary, 'Strike_Sweep_Summary')

                best_per_type.to_excel(writer, sheet_name='Best_Per_Strike', index=False)
                apply_professional_format(writer, best_per_type, 'Best_Per_Strike')

                for offset_lbl, dat in detailed_best_dataframes.items():
                    sheet_lbl = f"{offset_lbl}_Best_Details"[:31]
                    dat['df'].to_excel(writer, sheet_name=sheet_lbl, index=False)
                    apply_professional_format(writer, dat['df'], sheet_lbl)
        except PermissionError:
            ts_suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = os.path.join(BASE_OUTPUT_DIR, f'strike_optimization_intraday_2024_2026_10_100_{ts_suffix}.xlsx')
            with pd.ExcelWriter(out_file, engine='xlsxwriter') as writer:
                final_optimizer_summary.to_excel(writer, sheet_name='Strike_Sweep_Summary', index=False)
                apply_professional_format(writer, final_optimizer_summary, 'Strike_Sweep_Summary')
                best_per_type.to_excel(writer, sheet_name='Best_Per_Strike', index=False)
                apply_professional_format(writer, best_per_type, 'Best_Per_Strike')
                for offset_lbl, dat in detailed_best_dataframes.items():
                    sheet_lbl = f"{offset_lbl}_Best_Details"[:31]
                    dat['df'].to_excel(writer, sheet_name=sheet_lbl, index=False)
                    apply_professional_format(writer, dat['df'], sheet_lbl)

        print(f"\n[SUCCESS] Strike Optimization Complete!")
        print(f"Results workbook saved to: {out_file}")


if __name__ == "__main__":
    main()
