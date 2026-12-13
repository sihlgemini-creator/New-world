#!/usr/bin/env python3
"""
build_all_three_proper_workbooks.py
=============================================================================
Unified generator for:
1. 'fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx'
   (Proper TV signals + 3pt decay trigger + Raw exits + Spot PnL)
2. 'fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx'
   (Above + Hawkes 15M features mapped strictly at -1 candle)
3. 'fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx'
   (Executive Dashboard + 10 Setting Sheets with Hawkes Sweeps + Complete Option Logs)

All 100% TradingView Style:
- 20M raw signals strictly from '20 min raw signals.xlsx'
- Resampling via build_candles_tv (session 09:15-15:30, tail merged into 14:55)
- Supertrend confirmation at true candle completion (e.g. 09:55:00)
- 3-point decay trigger from DuckDB options
- Raw exits from TradingView strategy export
=============================================================================
"""

import sys
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from numba import njit

# Local imports
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from algotest_delta_selector.expiry_utils import get_expiry_date
from tv_lastcandle_compare import build_candles_tv
from nifty_resample_engine import load_stitched_1m
from build_all_selected_settings_trades_excel import compute_supertrend_jit

# Paths
DUCKDB_DIR = SCRIPT_DIR / "duckdb_greeks"
RAW_SIGNALS_FILE = SCRIPT_DIR / "20 min raw signals.xlsx"
DATA_PARQUET = SCRIPT_DIR / "NIFTY_1M_STITCHED_2021_2026.parquet"
HAWKES_CSV = SCRIPT_DIR.parent / "backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST.csv"

OUT_RAW_EXIT_XLSX = SCRIPT_DIR / "fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx"
OUT_HAWKES_XLSX = SCRIPT_DIR / "fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx"
OUT_MASTER_OPT_XLSX = SCRIPT_DIR / "fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx"

BEST_SETTINGS = [
    {'tf': 3,  'atr': 15, 'mult': 4.75, 'wait': 4, 'decay': 3, 'window': 75, 'name': '3M ATR15 M4.75 W4', 'profile': 'Top Overall (Max Points & Expectancy)'},
    {'tf': 4,  'atr': 13, 'mult': 4.50, 'wait': 7, 'decay': 3, 'window': 75, 'name': '4M ATR13 M4.50 W7', 'profile': 'Best 4M Configuration'},
    {'tf': 5,  'atr': 5,  'mult': 4.50, 'wait': 5, 'decay': 3, 'window': 75, 'name': '5M ATR5 M4.50 W5', 'profile': 'Best 5M Configuration'},
    {'tf': 7,  'atr': 13, 'mult': 3.50, 'wait': 5, 'decay': 3, 'window': 75, 'name': '7M ATR13 M3.50 W5', 'profile': 'Highest Win Rate (51.91%) & High PF (2.49)'},
    {'tf': 8,  'atr': 11, 'mult': 3.00, 'wait': 3, 'decay': 2, 'window': 75, 'name': '8M ATR11 M3.00 W3', 'profile': 'Highest Execution Rate (66.56%)'},
    {'tf': 9,  'atr': 7,  'mult': 2.75, 'wait': 8, 'decay': 3, 'window': 75, 'name': '9M ATR7 M2.75 W8', 'profile': 'Best 9M Configuration'},
    {'tf': 10, 'atr': 9,  'mult': 2.50, 'wait': 4, 'decay': 3, 'window': 75, 'name': '10M ATR9 M2.50 W4', 'profile': 'Top Higher Timeframe (+43,733 pts)'},
    {'tf': 11, 'atr': 15, 'mult': 2.50, 'wait': 4, 'decay': 2, 'window': 60, 'name': '11M ATR15 M2.50 W4', 'profile': 'Best 11M (High Activity & 60m Speed)'},
    {'tf': 13, 'atr': 20, 'mult': 2.00, 'wait': 2, 'decay': 3, 'window': 75, 'name': '13M ATR20 M2.00 W2', 'profile': 'Best 13M Configuration'},
    {'tf': 15, 'atr': 30, 'mult': 2.25, 'wait': 5, 'decay': 3, 'window': 75, 'name': '15M ATR30 M2.25 W5', 'profile': 'Best 15M Configuration (+40,600 pts)'},
]

CANDIDATE_RULES = [
    ("Baseline (No Filter)", lambda df: df),
    ("Ultra Accuracy: Hawkes Int >= 9.0", lambda df: df[df['Hawkes Intensity'] >= 9.0]),
    ("High Accuracy: Int >= 8.5 | Score >= 4", lambda df: df[(df['Hawkes Intensity'] >= 8.5) | (df['Hawkes Score'] >= 4)]),
    ("High Accuracy: Hawkes Int >= 8.5", lambda df: df[df['Hawkes Intensity'] >= 8.5]),
    ("High Conviction: Intensity Score >= 4", lambda df: df[df['Hawkes Score'] >= 4]),
    ("Balanced: Int >= 7.0 OR Score >= 3", lambda df: df[(df['Hawkes Intensity'] >= 7.0) | (df['Hawkes Score'] >= 3)]),
    ("Balanced: Score >= 3 OR Norm >= 0.50", lambda df: df[(df['Hawkes Score'] >= 3) | (df['Hawkes Norm Intensity'] >= 0.50)]),
    ("Norm Intensity >= 0.50", lambda df: df[df['Hawkes Norm Intensity'] >= 0.50]),
    ("Norm Intensity >= 0.40", lambda df: df[df['Hawkes Norm Intensity'] >= 0.40]),
    ("Momentum: Intensity Score >= 3", lambda df: df[df['Hawkes Score'] >= 3]),
    ("Order Flow: Hawkes Int >= 7.0", lambda df: df[df['Hawkes Intensity'] >= 7.0]),
    ("Order Flow: Hawkes Int >= 6.0", lambda df: df[df['Hawkes Intensity'] >= 6.0]),
    ("Volatility Surge (Vol Spike == 1)", lambda df: df[df['Volatility Spike'] == 1]),
    ("Trend Aligned (Breakout/Down == 1)", lambda df: df[
        ((df['Signal Direction'] == 'BUY') & (df['Breakout'] == 1)) |
        ((df['Signal Direction'] == 'SELL') & (df['Breakdown'] == 1))
    ]),
    ("Noise Exclusion: Norm >= 0.25", lambda df: df[df['Hawkes Norm Intensity'] >= 0.25]),
    ("Noise Exclusion: Exclude Score 1 & 2", lambda df: df[~df['Hawkes Score'].isin([1, 2])]),
    ("Directional Contra Filtered", lambda df: df[
        ~(((df['Signal Direction'] == 'BUY') & (df['Breakdown'] == 1)) |
          ((df['Signal Direction'] == 'SELL') & (df['Breakout'] == 1)))
    ]),
]

def format_ticker(exp_dt, strike: int, opt_type: str) -> str:
    month_str = exp_dt.strftime('%b').upper()
    yr_str = exp_dt.strftime('%y')
    day_str = exp_dt.strftime('%d')
    return f"NIFTY{day_str}{month_str}{yr_str}{strike}{opt_type}.NFO"

def get_hawkes_ts(entry_ts: pd.Timestamp) -> pd.Timestamp:
    minute = entry_ts.minute
    bucket_min = (minute // 15) * 15
    f15 = entry_ts.replace(minute=bucket_min, second=0, microsecond=0)
    target = f15 - timedelta(minutes=15)
    floor_930 = entry_ts.replace(hour=9, minute=30, second=0, microsecond=0)
    if target < floor_930:
        target = floor_930
    return target

def load_raw_signals():
    print(f"Loading TradingView raw signals from {RAW_SIGNALS_FILE.name} ...", flush=True)
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('dt').reset_index(drop=True)
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    print(f"Loaded {len(raw_df):,} raw signals ({len(raw_sell)} SELL, {len(raw_buy)} BUY).", flush=True)
    return raw_df, raw_sell, raw_buy

def get_raw_exit(sig_dir: str, conf_dt: datetime, raw_sell: pd.DataFrame, raw_buy: pd.DataFrame):
    src = raw_sell if sig_dir == 'BUY' else raw_buy
    m = src[src['dt'] > conf_dt]
    if not m.empty:
        r = m.iloc[0]
        return r['dt'], float(r['Price']), str(r['Signal'])
    return None, None, None

def compute_decay_trigger(con, conf_dt: pd.Timestamp, sig_dir: str, decay: float, window_mins: int):
    try:
        exp_res = get_expiry_date(conf_dt.date())
        exp_date = exp_res[0] if isinstance(exp_res, tuple) else exp_res
    except Exception:
        exp_date = conf_dt.date() + timedelta(days=(3 - conf_dt.weekday()) % 7)
    exp_str = str(exp_date)
    opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
    target_sell_d = -0.35 if opt_type == 'PE' else 0.35
    target_buy_d = -0.15 if opt_type == 'PE' else 0.15

    t_start = conf_dt.replace(second=0).strftime('%Y-%m-%d %H:%M:%S')
    t_sec59 = conf_dt.replace(second=59).strftime('%Y-%m-%d %H:%M:%S')
    df_s = con.execute(f"""
        SELECT strike, delta, open, close, Ticker
        FROM nifty_options
        WHERE timestamp >= '{t_start}' AND timestamp <= '{t_sec59}'
          AND expiry = '{exp_str}' AND option_type = '{opt_type}'
    """).fetchdf()

    if df_s.empty:
        try:
            res_exp = con.execute(f"""
                SELECT DISTINCT expiry FROM nifty_options
                WHERE timestamp >= '{t_start}' AND timestamp <= '{t_sec59}' AND expiry >= '{conf_dt.date()}'
                ORDER BY expiry LIMIT 1
            """).fetchall()
            if res_exp:
                exp_str = str(res_exp[0][0])
                df_s = con.execute(f"""
                    SELECT strike, delta, open, close, Ticker
                    FROM nifty_options
                    WHERE timestamp >= '{t_start}' AND timestamp <= '{t_sec59}'
                      AND expiry = '{exp_str}' AND option_type = '{opt_type}'
                """).fetchdf()
        except Exception:
            pass

    if df_s.empty:
        return None

    df_s['sd'] = (df_s['delta'] - target_sell_d).abs()
    df_s['bd'] = (df_s['delta'] - target_buy_d).abs()
    s_row = df_s.sort_values('sd').iloc[0]
    b_row = df_s.sort_values('bd').iloc[0]
    sell_k = int(s_row['strike'])
    buy_k = int(b_row['strike'])
    s0 = float(s_row['open']) - float(b_row['open'])
    target = s0 - decay

    t_end = (conf_dt + pd.Timedelta(minutes=window_mins)).replace(second=59).strftime('%Y-%m-%d %H:%M:%S')
    bars = con.execute(f"""
        SELECT timestamp, strike, open, close
        FROM nifty_options
        WHERE timestamp >= '{t_start}' AND timestamp <= '{t_end}'
          AND expiry = '{exp_str}' AND strike IN ({sell_k}, {buy_k}) AND option_type = '{opt_type}'
        ORDER BY timestamp, strike
    """).fetchdf()

    if bars.empty:
        return None

    piv = bars.pivot_table(index='timestamp', columns='strike', values=['open', 'close'])
    piv.columns = [f'{c[0]}_{int(c[1])}' for c in piv.columns]
    if f'close_{sell_k}' not in piv.columns or f'close_{buy_k}' not in piv.columns:
        return None
    piv = piv.ffill()
    sp_close = piv[f'close_{sell_k}'] - piv[f'close_{buy_k}']
    sp_open = piv[f'open_{sell_k}'] - piv[f'open_{buy_k}']

    cand_slice = sp_close.iloc[1:]
    trigs = cand_slice[cand_slice <= target]
    if not trigs.empty:
        trig_ts = trigs.index[0]
        pos = piv.index.get_loc(trig_ts)
        if pos + 1 < len(piv):
            exec_ts = piv.index[pos + 1]
            exec_open = float(sp_open.loc[exec_ts])
        else:
            exec_ts = trig_ts + pd.Timedelta(minutes=1)
            exec_open = float(trigs.iloc[0])
        mins_to_trig = round((trig_ts - conf_dt).total_seconds() / 60.0, 1)
        decay_cap = round(s0 - exec_open, 2)
        return {
            'triggered': True, 'sell_k': sell_k, 'buy_k': buy_k, 's0': s0,
            'target': target, 'trig_ts': trig_ts, 'mins_to_trig': mins_to_trig,
            'exp_str': exp_str, 'exp_dt': pd.to_datetime(exp_str),
            'exec_ts': exec_ts, 'exec_price': exec_open, 'decay_captured': decay_cap
        }
    return {'triggered': False, 'sell_k': sell_k, 'buy_k': buy_k, 's0': s0, 'exp_str': exp_str}

def simulate_trade(con, entry_ts: pd.Timestamp, entry_price: float, sig_dir: str, sell_k: int, buy_k: int, exp_str: str, raw_exit_dt: pd.Timestamp):
    opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
    sl = round(entry_price * 1.25, 2)
    tp = round(entry_price * 0.60, 2)

    exp_dt = pd.to_datetime(exp_str)
    sell_leg = format_ticker(exp_dt, sell_k, opt_type)
    buy_leg = format_ticker(exp_dt, buy_k, opt_type)

    if raw_exit_dt is None or raw_exit_dt <= entry_ts:
        raw_exit_dt = entry_ts + timedelta(days=2)
        raw_exit_dt = raw_exit_dt.replace(hour=15, minute=29, second=0)

    # Expiry close cutoff (15:20 on expiry day)
    exp_close_dt = pd.Timestamp.combine(exp_dt.date(), dtime(15, 20))
    sim_end_dt = min(raw_exit_dt, exp_close_dt)

    t_start = entry_ts.replace(second=0).strftime('%Y-%m-%d %H:%M:%S')
    t_end = sim_end_dt.replace(second=59).strftime('%Y-%m-%d %H:%M:%S')
    bars = con.execute(f"""
        SELECT timestamp, strike, open, close
        FROM nifty_options
        WHERE timestamp >= '{t_start}' AND timestamp <= '{t_end}'
          AND expiry = '{exp_str}' AND strike IN ({sell_k}, {buy_k}) AND option_type = '{opt_type}'
        ORDER BY timestamp, strike
    """).fetchdf()

    if bars.empty:
        return {
            'SellLeg': sell_leg, 'BuyLeg': buy_leg, 'EntryPrice': entry_price,
            'SL': sl, 'TP': tp, 'ExitTimestamp': sim_end_dt,
            'ExitTime': sim_end_dt.strftime('%H:%M:%S'), 'ExitDate': sim_end_dt.date(),
            'ExitPrice': entry_price, 'ExitType': 'NO_DATA', 'OptionPnL': 0.0, 'Return_Pct': 0.0
        }

    piv = bars.pivot_table(index='timestamp', columns='strike', values=['open', 'close'])
    piv.columns = [f'{c[0]}_{int(c[1])}' for c in piv.columns]
    if f'close_{sell_k}' not in piv.columns or f'close_{buy_k}' not in piv.columns:
        return {
            'SellLeg': sell_leg, 'BuyLeg': buy_leg, 'EntryPrice': entry_price,
            'SL': sl, 'TP': tp, 'ExitTimestamp': sim_end_dt,
            'ExitTime': sim_end_dt.strftime('%H:%M:%S'), 'ExitDate': sim_end_dt.date(),
            'ExitPrice': entry_price, 'ExitType': 'MISSING_LEG', 'OptionPnL': 0.0, 'Return_Pct': 0.0
        }

    piv = piv.ffill()
    sp_close = piv[f'close_{sell_k}'] - piv[f'close_{buy_k}']

    exit_ts = None
    exit_price = None
    exit_type = None

    for bar_ts, sc in sp_close.items():
        if bar_ts.time() <= dtime(9, 25):
            if sc <= tp:
                exit_ts = bar_ts
                exit_price = round(float(sc), 2)
                exit_type = 'TP_BREAKOUT_MORNING'
                break
        if sc >= sl:
            exit_ts = bar_ts
            exit_price = round(float(sc), 2)
            exit_type = 'SL'
            break
        elif sc <= tp:
            exit_ts = bar_ts
            exit_price = round(float(sc), 2)
            exit_type = 'TP'
            break

    if exit_type is None:
        exit_ts = sp_close.index[-1]
        exit_price = round(float(sp_close.iloc[-1]), 2)
        exit_type = 'SCHEDULED_EXIT'

    pnl = round(entry_price - exit_price, 2)
    ret_pct = round((pnl / entry_price) * 100, 2) if entry_price > 0 else 0.0

    return {
        'SellLeg': sell_leg, 'BuyLeg': buy_leg, 'EntryPrice': entry_price,
        'SL': sl, 'TP': tp, 'ExitTimestamp': exit_ts,
        'ExitTime': exit_ts.strftime('%H:%M:%S'), 'ExitDate': exit_ts.date(),
        'ExitPrice': exit_price, 'ExitType': exit_type,
        'OptionPnL': pnl, 'Return_Pct': ret_pct
    }

def evaluate_options_sub(sub_df, base_n):
    n = len(sub_df)
    filt_pct = round((1.0 - (n / base_n)) * 100, 1) if base_n else 0.0
    if n == 0:
        return 0, f"{filt_pct}%", "0.00%", "+0.00", "+0.00", "0.00", "+0.00%"
    wins = (sub_df['Option PnL'] > 0).sum()
    wr = round((wins / n) * 100, 2)
    tot_pnl = round(float(sub_df['Option PnL'].sum()), 2)
    exp = round(tot_pnl / n, 2)
    gw = float(sub_df[sub_df['Option PnL'] > 0]['Option PnL'].sum())
    gl = abs(float(sub_df[sub_df['Option PnL'] < 0]['Option PnL'].sum()))
    pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
    avg_ret = round(float(sub_df['Return %'].mean()), 2)
    s_tot = '+' if tot_pnl >= 0 else ''
    s_exp = '+' if exp >= 0 else ''
    s_ret = '+' if avg_ret >= 0 else ''
    return n, f"{filt_pct}%", f"{wr:.2f}%", f"{s_tot}{tot_pnl:,.2f}", f"{s_exp}{exp:,.2f}", f"{pf:.2f}", f"{s_ret}{avg_ret:.2f}%"

def main():
    print("=" * 85, flush=True)
    print("RUNNING PROPER PIPELINE FOR ALL 3 WORKBOOKS (2021-2026)", flush=True)
    print("1. fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx", flush=True)
    print("2. fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx", flush=True)
    print("3. fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx", flush=True)
    print("=" * 85, flush=True)

    df1m = load_stitched_1m(DATA_PARQUET)
    raw_df, raw_sell, raw_buy = load_raw_signals()

    # Hawkes data
    print(f"Loading Hawkes features from {HAWKES_CSV.name} ...", flush=True)
    df_h = pd.read_csv(HAWKES_CSV)
    df_h['dt'] = pd.to_datetime(df_h['datetime'])
    df_h = df_h.drop_duplicates(subset=['dt']).sort_values('dt').set_index('dt')

    # DuckDB connections
    cons = {}
    for yr in ['2021', '2022', '2023', '2024', '2025', '2026']:
        p = DUCKDB_DIR / f"nifty_options_greeks_{yr}.duckdb"
        if p.exists():
            cons[yr] = duckdb.connect(str(p), read_only=True)
            print(f"Connected DuckDB {yr}", flush=True)

    decay_cache = {}
    sim_cache = {}

    # Styles
    font_title = Font(name="Calibri", size=13, bold=True, color="1B365D")
    font_sub = Font(name="Calibri", size=10, italic=True, color="555555")
    font_sec_hdr = Font(name="Calibri", size=11, bold=True, color="1B365D")
    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True)
    font_reg = Font(name="Calibri", size=10)
    font_win = Font(name="Calibri", size=10, bold=True, color="007A3D")
    font_loss = Font(name="Calibri", size=10, bold=True, color="C00000")

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_blue_head = PatternFill(start_color="2B6CB0", end_color="2B6CB0", fill_type="solid")
    fill_gold = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    fill_zebra = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    fill_buy = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
    fill_sell = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")
    fill_pass = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
    fill_fail = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0")
    )

    # Workbooks
    wb_raw_exit = openpyxl.Workbook(); wb_raw_exit.remove(wb_raw_exit.active)
    wb_hawkes = openpyxl.Workbook(); wb_hawkes.remove(wb_hawkes.active)
    wb_opt = openpyxl.Workbook(); wb_opt.remove(wb_opt.active)

    summary_raw_exit = []
    summary_opt = []

    for s_idx, s in enumerate(BEST_SETTINGS, 1):
        s_name = s['name']
        print(f"\n[{s_idx}/10] Processing {s_name} (TF: {s['tf']}M, ATR: {s['atr']}, Mult: {s['mult']}, Wait: {s['wait']}) ...", flush=True)
        t_start = time.time()

        c_tv = build_candles_tv(df1m, s['tf'])
        dirs = compute_supertrend_jit(c_tv['high'].to_numpy(), c_tv['low'].to_numpy(), c_tv['close'].to_numpy(), s['atr'], s['mult'])
        c_tv['st_dir'] = dirs
        c_end = c_tv['bucket_end'].to_numpy()

        trade_rows_raw = []
        trade_rows_hwk = []
        trade_rows_opt = []
        trade_id = 1
        n_raw = len(raw_df)

        for sig_count, (_, r) in enumerate(raw_df.iterrows(), 1):
            if sig_count % 500 == 0:
                print(f"    ... evaluated {sig_count}/{n_raw} signals ({len(trade_rows_raw)} trades executed so far)", flush=True)

            t_sig = np.datetime64(r['dt'])
            sig_dt = pd.to_datetime(r['dt'])
            sig_dir = r['dir']
            side = 1 if sig_dir == 'BUY' else -1

            idx = np.searchsorted(c_end, t_sig, side='right') - 1
            if idx < 0:
                continue

            conf_dt = None
            if dirs[idx] == side:
                conf_dt = sig_dt
            else:
                max_idx = min(idx + s['wait'], len(dirs) - 1)
                for step in range(idx + 1, max_idx + 1):
                    if dirs[step] == side:
                        conf_dt = pd.Timestamp(c_end[step])
                        break

            if conf_dt is None:
                continue

            yr_str = str(conf_dt.year)
            con = cons.get(yr_str)
            if not con:
                continue

            decay_k = (str(conf_dt), sig_dir, s['decay'], s['window'])
            if decay_k not in decay_cache:
                decay_cache[decay_k] = compute_decay_trigger(con, conf_dt, sig_dir, s['decay'], s['window'])
            d_res = decay_cache[decay_k]

            if not d_res or not d_res['triggered']:
                continue

            entry_ts = d_res['exec_ts']
            entry_price = round(d_res['exec_price'], 2)
            sell_k = d_res['sell_k']
            buy_k = d_res['buy_k']
            exp_str = d_res['exp_str']

            # Raw Exit from TradingView signals
            raw_exit_dt, exit_spot, exit_sig = get_raw_exit(sig_dir, conf_dt, raw_sell, raw_buy)

            # Spot price at entry
            entry_spot = float(df1m.loc[entry_ts, 'close']) if entry_ts in df1m.index else float(r['Price'])
            if exit_spot is not None:
                spot_pnl = round(exit_spot - entry_spot if sig_dir == 'BUY' else entry_spot - exit_spot, 2)
                outcome = 'WIN' if spot_pnl > 0 else ('LOSS' if spot_pnl < 0 else 'EVEN')
            else:
                spot_pnl = 0.0
                outcome = 'OPEN'

            dur_hours = round((raw_exit_dt - conf_dt).total_seconds() / 3600.0, 1) if (raw_exit_dt and conf_dt) else "-"

            # Hawkes mapping (-1 candle rule)
            hwk_ts = get_hawkes_ts(entry_ts)
            hwk_m = df_h.loc[:hwk_ts]
            if not hwk_m.empty:
                h_row = hwk_m.iloc[-1]
                h_score = int(h_row['intensity_score'])
                h_int = round(float(h_row['hawkes_intensity']), 2)
                h_norm = round(float(h_row['normalized_intensity']), 2)
                brk_out = int(h_row['breakout'])
                brk_down = int(h_row['breakdown'])
                mom_burst = int(h_row['momentum_burst'])
                vol_spike = int(h_row['volatility_spike'])
                h_open = float(h_row['open']); h_high = float(h_row['high'])
                h_low = float(h_row['low']); h_close = float(h_row['close'])
                h_vol = float(h_row['volume']); h_lret = float(h_row['log_return'])
                h_rvol = float(h_row['rolling_vol']); h_vmean = float(h_row['vol_mean'])
                h_lret_flg = int(h_row['large_return'])
            else:
                h_score = 0; h_int = 0.0; h_norm = 0.0; brk_out = 0; brk_down = 0; mom_burst = 0; vol_spike = 0
                h_open = 0.0; h_high = 0.0; h_low = 0.0; h_close = 0.0; h_vol = 0.0; h_lret = 0.0; h_rvol = 0.0; h_vmean = 0.0; h_lret_flg = 0

            # Option trade simulation
            sim_k = (str(entry_ts), sig_dir, sell_k, buy_k, exp_str, str(raw_exit_dt))
            if sim_k not in sim_cache:
                sim_cache[sim_k] = simulate_trade(con, entry_ts, entry_price, sig_dir, sell_k, buy_k, exp_str, raw_exit_dt)
            sim_res = sim_cache[sim_k]

            opt_outcome = 'WIN' if sim_res['OptionPnL'] > 0 else ('LOSS' if sim_res['OptionPnL'] < 0 else 'EVEN')

            # Row for fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx
            row_raw = {
                'Trade #': trade_id,
                'Signal Direction (Col D)': sig_dir,
                '20M Signal Start Time': sig_dt.strftime('%H:%M:%S'),
                'Supertrend Conf Time (Col E)': conf_dt.strftime('%Y-%m-%d %H:%M:%S'),
                'New Confirm Time (Col T)': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
                'Initial Spread S0': d_res['s0'],
                'Trigger Target (S0-D)': d_res['target'],
                'Trigger Minute Time': d_res['trig_ts'].strftime('%Y-%m-%d %H:%M:%S'),
                'Minutes to Trigger': d_res['mins_to_trig'],
                'Entry Spread Price': entry_price,
                'Decay Captured (Rs)': d_res['decay_captured'],
                'Raw Exit Time': raw_exit_dt.strftime('%Y-%m-%d %H:%M:%S') if raw_exit_dt else '',
                'Exit Direction': 'SELL' if sig_dir == 'BUY' else 'BUY',
                'Exit Raw Signal Name': exit_sig or '',
                'Entry Spot Price': entry_spot,
                'Raw Exit Spot Price': exit_spot if exit_spot else 0.0,
                'Duration (Hours)': dur_hours,
                'PnL Points': spot_pnl,
                'Trade Outcome': outcome
            }
            trade_rows_raw.append(row_raw)

            # Row for fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx
            row_hwk = dict(row_raw)
            row_hwk.update({
                'Hawkes_Candle_Time': hwk_ts.strftime('%Y-%m-%d %H:%M:%S'),
                'Hawkes_open': h_open, 'Hawkes_high': h_high, 'Hawkes_low': h_low, 'Hawkes_close': h_close,
                'Hawkes_volume': h_vol, 'Hawkes_log_return': h_lret, 'Hawkes_rolling_vol': h_rvol,
                'Hawkes_vol_mean': h_vmean, 'Hawkes_large_return': h_lret_flg, 'Hawkes_volatility_spike': vol_spike,
                'Hawkes_breakout': brk_out, 'Hawkes_breakdown': brk_down, 'Hawkes_momentum_burst': mom_burst,
                'Hawkes_intensity_score': h_score, 'Hawkes_hawkes_intensity': h_int, 'Hawkes_normalized_intensity': h_norm
            })
            trade_rows_hwk.append(row_hwk)

            # 1-Click Gate Flags for Options Workbook
            p_ultra = 'PASS' if h_int >= 9.0 else 'FAIL'
            p_high = 'PASS' if (h_int >= 8.5 or h_score >= 4) else 'FAIL'
            p_bal = 'PASS' if (h_score >= 3 or h_norm >= 0.50) else 'FAIL'
            trend_cond = (sig_dir == 'BUY' and brk_out == 1) or (sig_dir == 'SELL' and brk_down == 1)
            p_trend = 'PASS' if trend_cond else 'FAIL'
            p_flow = 'PASS' if h_int >= 7.0 else 'FAIL'

            row_opt = {
                'Trade #': trade_id,
                'Signal Direction': sig_dir,
                'Trade Date': conf_dt.strftime('%Y-%m-%d'),
                'Selection Time': conf_dt.strftime('%H:%M:%S'),
                'Entry Timestamp': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
                'Entry Price': entry_price,
                'Sell Leg': sim_res['SellLeg'],
                'Buy Leg': sim_res['BuyLeg'],
                'SL': sim_res['SL'],
                'TP': sim_res['TP'],
                'Exit Timestamp': sim_res['ExitTimestamp'].strftime('%Y-%m-%d %H:%M:%S') if pd.notnull(sim_res['ExitTimestamp']) else '',
                'Exit Time': sim_res['ExitTime'],
                'Exit Price': sim_res['ExitPrice'],
                'Exit Type': sim_res['ExitType'],
                'Option PnL': sim_res['OptionPnL'],
                'Return %': sim_res['Return_Pct'],
                'Trade Outcome': opt_outcome,
                'Hawkes 15M Time': hwk_ts.strftime('%Y-%m-%d %H:%M:%S'),
                'Hawkes Score': h_score,
                'Hawkes Intensity': h_int,
                'Hawkes Norm Intensity': h_norm,
                'Breakout': brk_out,
                'Breakdown': brk_down,
                'Momentum Burst': mom_burst,
                'Volatility Spike': vol_spike,
                'Pass_Ultra_Accuracy': p_ultra,
                'Pass_High_Accuracy': p_high,
                'Pass_Balanced': p_bal,
                'Pass_Trend_Aligned': p_trend,
                'Pass_Order_Flow': p_flow,
            }
            trade_rows_opt.append(row_opt)
            trade_id += 1

        df_raw_sheet = pd.DataFrame(trade_rows_raw)
        df_hwk_sheet = pd.DataFrame(trade_rows_hwk)
        df_opt_sheet = pd.DataFrame(trade_rows_opt)
        base_n = len(df_raw_sheet)
        print(f"  Trades: {base_n:,} in {time.time()-t_start:.1f}s", flush=True)

        # -------------------------------------------------------------
        # WRITE TO WORKBOOK 1: fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx
        # -------------------------------------------------------------
        ws_r = wb_raw_exit.create_sheet(title=s_name[:31])
        ws_r.views.sheetView[0].showGridLines = True
        ws_r['A1'] = f"{s['tf']} BEST SETTING: {s_name} (Spread Decay: {s['decay']} Rs | Window: {s['window']} min)"
        ws_r['A1'].font = font_title
        ws_r['A2'] = f"New Confirmation Time (Spread Execution) vs 20M Raw Reversal Exit | {s['profile']}"
        ws_r['A2'].font = font_sub

        cols_r = list(df_raw_sheet.columns)
        for c_i, c_name in enumerate(cols_r, 1):
            cell = ws_r.cell(row=4, column=c_i, value=c_name)
            cell.font = font_head; cell.fill = fill_blue; cell.border = thin_border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_i, (_, t_r) in enumerate(df_raw_sheet.iterrows(), 1):
            curr_row = 4 + r_i
            is_even = (r_i % 2 == 0)
            for c_i, col_name in enumerate(cols_r, 1):
                val = t_r[col_name]
                cell = ws_r.cell(row=curr_row, column=c_i, value=val)
                cell.font = font_reg; cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if is_even: cell.fill = fill_zebra
                if col_name == 'Signal Direction (Col D)':
                    cell.fill = fill_buy if val == 'BUY' else fill_sell; cell.font = font_bold
                elif col_name == 'Trade Outcome':
                    cell.font = font_win if val == 'WIN' else font_loss

        # -------------------------------------------------------------
        # WRITE TO WORKBOOK 2: fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx
        # -------------------------------------------------------------
        ws_h = wb_hawkes.create_sheet(title=s_name[:31])
        ws_h.views.sheetView[0].showGridLines = True
        ws_h['A1'] = f"{s['tf']} BEST SETTING: {s_name} with Hawkes 15M Features (-1 Candle Rule)"
        ws_h['A1'].font = font_title
        ws_h['A2'] = f"100% TradingView Style Candles & Signals (2021-2026) | {s['profile']}"
        ws_h['A2'].font = font_sub

        cols_h = list(df_hwk_sheet.columns)
        for c_i, c_name in enumerate(cols_h, 1):
            cell = ws_h.cell(row=4, column=c_i, value=c_name)
            cell.font = font_head; cell.fill = fill_blue; cell.border = thin_border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_i, (_, t_r) in enumerate(df_hwk_sheet.iterrows(), 1):
            curr_row = 4 + r_i
            is_even = (r_i % 2 == 0)
            for c_i, col_name in enumerate(cols_h, 1):
                val = t_r[col_name]
                cell = ws_h.cell(row=curr_row, column=c_i, value=val)
                cell.font = font_reg; cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if is_even: cell.fill = fill_zebra
                if col_name == 'Signal Direction (Col D)':
                    cell.fill = fill_buy if val == 'BUY' else fill_sell; cell.font = font_bold
                elif col_name == 'Trade Outcome':
                    cell.font = font_win if val == 'WIN' else font_loss

        # -------------------------------------------------------------
        # WRITE TO WORKBOOK 3: fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx
        # -------------------------------------------------------------
        ws_opt = wb_opt.create_sheet(title=s_name[:31])
        ws_opt.views.sheetView[0].showGridLines = True
        ws_opt['A1'] = f"{s_name} — Hawkes Model Optimization (Option Backtest PnL)"
        ws_opt['A1'].font = font_title
        ws_opt['A2'] = f"Base Trades: {base_n:,} | Ranked by Win Rate % & Option PnL | 100% TradingView Style Candles & Execution"
        ws_opt['A2'].font = font_sub

        # Section 1: Candidate Rules
        results = []
        for r_name, r_fn in CANDIDATE_RULES:
            try:
                sub = r_fn(df_opt_sheet)
                n, ret_pct_str, wr_str, tot_p, avg_p, pf, avg_r = evaluate_options_sub(sub, base_n)
                wr_val = float(wr_str.replace('%', ''))
                tot_pnl_val = float(tot_p.replace('+', '').replace(',', ''))
                results.append({
                    'rule': r_name, 'n': n, 'filt_pct': ret_pct_str, 'wr_str': wr_str,
                    'wr_val': wr_val, 'tot_pnl_str': tot_p, 'tot_pnl_val': tot_pnl_val,
                    'avg_pnl_str': avg_p, 'pf': pf, 'avg_ret': avg_r
                })
            except Exception as e:
                print(f"    Error rule {r_name}: {e}")

        results_sorted = sorted(results, key=lambda x: (x['wr_val'], x['tot_pnl_val']), reverse=True)

        top_r = results_sorted[0]
        base_r = [r for r in results_sorted if r['rule'] == 'Baseline (No Filter)'][0]
        summary_opt.append({
            'Setting': s_name,
            'Base_Trades': base_r['n'],
            'Base_WR': base_r['wr_str'],
            'Base_PnL': base_r['tot_pnl_str'],
            'Base_PF': base_r['pf'],
            'Top_Rule': top_r['rule'],
            'Top_Trades': top_r['n'],
            'Top_WR': top_r['wr_str'],
            'Top_PnL': top_r['tot_pnl_str'],
            'Top_PF': top_r['pf'],
        })

        sec1_headers = ['Rank', 'Hawkes Filter Rule / Strategy', 'Trades', 'Filtered %', 'Win Rate %', 'Total Option PnL', 'Expectancy (Avg PnL)', 'Profit Factor', 'Avg Return %']
        for c_idx, h_text in enumerate(sec1_headers, 1):
            cell = ws_opt.cell(row=4, column=c_idx, value=h_text)
            cell.font = font_head; cell.fill = fill_blue_head; cell.alignment = Alignment(horizontal="center", vertical="center")

        for r_idx, r_dict in enumerate(results_sorted, 1):
            curr_row = 4 + r_idx
            row_vals = [r_idx, r_dict['rule'], r_dict['n'], r_dict['filt_pct'], r_dict['wr_str'], r_dict['tot_pnl_str'], r_dict['avg_pnl_str'], r_dict['pf'], r_dict['avg_ret']]
            for c_idx, val in enumerate(row_vals, 1):
                cell = ws_opt.cell(row=curr_row, column=c_idx, value=val)
                cell.font = font_reg; cell.border = thin_border
                cell.alignment = Alignment(horizontal="center" if c_idx not in [2] else "left", vertical="center")
                if r_idx == 1:
                    cell.fill = fill_gold; cell.font = font_bold
                elif r_idx % 2 == 0:
                    cell.fill = fill_zebra

        sec2_start = 5 + len(results_sorted) + 2
        ws_opt.cell(row=sec2_start, column=1, value="SECTION 2: COMPLETE EXECUTED OPTION TRADES WITH 1-CLICK HAWKES FILTER GATES").font = font_sec_hdr
        ws_opt.cell(row=sec2_start + 1, column=1, value="Filter on Pass_Ultra_Accuracy == 'PASS' or Pass_High_Accuracy == 'PASS' to isolate high-conviction trades").font = font_sub

        cols_opt = list(df_opt_sheet.columns)
        sec2_head_row = sec2_start + 3

        for c_idx, col_name in enumerate(cols_opt, 1):
            cell = ws_opt.cell(row=sec2_head_row, column=c_idx, value=col_name)
            cell.font = font_head; cell.fill = fill_navy; cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_i, (_, t_row) in enumerate(df_opt_sheet.iterrows(), 1):
            curr_row = sec2_head_row + r_i
            is_even = (r_i % 2 == 0)
            for c_idx, col_name in enumerate(cols_opt, 1):
                val = t_row[col_name]
                cell = ws_opt.cell(row=curr_row, column=c_idx, value=val)
                cell.font = font_reg; cell.border = thin_border; cell.alignment = Alignment(horizontal="center", vertical="center")
                if is_even: cell.fill = fill_zebra
                if col_name == 'Signal Direction':
                    cell.fill = fill_buy if val == 'BUY' else fill_sell; cell.font = font_bold
                elif col_name == 'Trade Outcome':
                    cell.font = font_win if val == 'WIN' else font_loss
                elif col_name in ['Pass_Ultra_Accuracy', 'Pass_High_Accuracy', 'Pass_Balanced', 'Pass_Trend_Aligned', 'Pass_Order_Flow']:
                    cell.fill = fill_pass if val == 'PASS' else fill_fail; cell.font = font_bold

        # Auto-adjust column widths for all 3 sheets
        for ws_target in [ws_r, ws_h, ws_opt]:
            for col in ws_target.columns:
                col_letter = get_column_letter(col[0].column)
                max_len = max(len(str(c.value or '')) for c in col[:50])
                ws_target.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # Executive Dashboard for Workbook 3
    print("\nBuilding Executive Dashboard ...", flush=True)
    ws_dash = wb_opt.create_sheet(title="Executive_Dashboard", index=0)
    ws_dash.views.sheetView[0].showGridLines = True
    ws_dash['A1'] = "FVG Credit Spread Strategy — Hawkes Model Optimization Dashboard"
    ws_dash['A1'].font = font_title
    ws_dash['A2'] = "Side-by-Side Comparison: Baseline vs Top Hawkes Filter per Timeframe (2021 - Nov 2026)"
    ws_dash['A2'].font = font_sub

    dash_headers = [
        'Setting #', 'Timeframe Setting', 'Base Trades', 'Base Win Rate %', 'Base Total PnL', 'Base PF',
        'Top Hawkes Filter Rule', 'Top Trades', 'Top Win Rate %', 'Top Total PnL', 'Top PF'
    ]
    for c_idx, h_text in enumerate(dash_headers, 1):
        cell = ws_dash.cell(row=4, column=c_idx, value=h_text)
        cell.font = font_head; cell.fill = fill_navy; cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, rec in enumerate(summary_opt, 1):
        curr_row = 4 + r_idx
        row_vals = [
            r_idx, rec['Setting'], rec['Base_Trades'], rec['Base_WR'], rec['Base_PnL'], rec['Base_PF'],
            rec['Top_Rule'], rec['Top_Trades'], rec['Top_WR'], rec['Top_PnL'], rec['Top_PF']
        ]
        for c_idx, val in enumerate(row_vals, 1):
            cell = ws_dash.cell(row=curr_row, column=c_idx, value=val)
            cell.font = font_bold if c_idx in [2, 7] else font_reg
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="left" if c_idx in [2, 7] else "center", vertical="center")
            if r_idx % 2 == 0: cell.fill = fill_zebra

    for col in ws_dash.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(c.value or '')) for c in col)
        ws_dash.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # Save all 3 workbooks
    print(f"\nSaving 1: {OUT_RAW_EXIT_XLSX.name} ...", flush=True)
    wb_raw_exit.save(OUT_RAW_EXIT_XLSX)
    print(f"Saving 2: {OUT_HAWKES_XLSX.name} ...", flush=True)
    wb_hawkes.save(OUT_HAWKES_XLSX)
    print(f"Saving 3: {OUT_MASTER_OPT_XLSX.name} ...", flush=True)
    wb_opt.save(OUT_MASTER_OPT_XLSX)
    print("\nSUCCESS: All 3 workbooks generated cleanly with 100% TradingView Style!", flush=True)

if __name__ == "__main__":
    main()
