#!/usr/bin/env python3
"""
build_full_tvstyle_master.py
=============================================================================
Complete end-to-end generator for:
'fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx'

Built strictly with 100% TradingView (TV) Style Candles & Strategy Logic:
- Resampling: build_candles_tv (session 09:15-15:30, tail merged into 14:55 candle).
- Raw Signals: 20 min raw signals.xlsx (ground-truth TradingView strategy export).
- Supertrend Confirmation: Evaluated at true candle completion (e.g. 09:55:00).
- 3-Point Spread Decay: Monitored from confirmation minute, executed on next bar.
- Option Backtest: Sell 0.35 delta, Buy 0.15 delta weekly expiry credit spreads.
- Exits: SL (1.25x), TP (0.60x), Scheduled Exit (raw exit or expiry close).
- Hawkes 15M Integration: Strictly -1 candle rule (e.g. 10:12 -> 09:45).
- Clean Selection Time formatting (HH:MM:SS) for all rows through Nov 2026.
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
OUT_XLSX = SCRIPT_DIR / "fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx"

# The 10 Best Settings
BEST_SETTINGS = [
    {'tf': 3,  'atr': 15, 'mult': 4.75, 'wait': 4, 'decay': 3, 'window': 75, 'name': '3M ATR15 M4.75 W4'},
    {'tf': 4,  'atr': 13, 'mult': 4.50, 'wait': 7, 'decay': 3, 'window': 75, 'name': '4M ATR13 M4.50 W7'},
    {'tf': 5,  'atr': 5,  'mult': 4.50, 'wait': 5, 'decay': 3, 'window': 75, 'name': '5M ATR5 M4.50 W5'},
    {'tf': 7,  'atr': 13, 'mult': 3.50, 'wait': 5, 'decay': 3, 'window': 75, 'name': '7M ATR13 M3.50 W5'},
    {'tf': 8,  'atr': 11, 'mult': 3.00, 'wait': 3, 'decay': 2, 'window': 75, 'name': '8M ATR11 M3.00 W3'},
    {'tf': 9,  'atr': 7,  'mult': 2.75, 'wait': 8, 'decay': 3, 'window': 75, 'name': '9M ATR7 M2.75 W8'},
    {'tf': 10, 'atr': 9,  'mult': 2.50, 'wait': 4, 'decay': 3, 'window': 75, 'name': '10M ATR9 M2.50 W4'},
    {'tf': 11, 'atr': 15, 'mult': 2.50, 'wait': 4, 'decay': 2, 'window': 60, 'name': '11M ATR15 M2.50 W4'},
    {'tf': 13, 'atr': 20, 'mult': 2.00, 'wait': 2, 'decay': 3, 'window': 75, 'name': '13M ATR20 M2.00 W2'},
    {'tf': 15, 'atr': 30, 'mult': 2.25, 'wait': 5, 'decay': 3, 'window': 75, 'name': '15M ATR30 M2.25 W5'},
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
    print(f"Loading TradingView raw signals from {RAW_SIGNALS_FILE.name} ...")
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('dt').reset_index(drop=True)
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    print(f"Loaded {len(raw_df):,} raw signals ({len(raw_sell)} SELL, {len(raw_buy)} BUY).")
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
        # Fallback to nearest expiry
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
        return {
            'triggered': True, 'sell_k': sell_k, 'buy_k': buy_k, 's0': s0,
            'exp_str': exp_str, 'exp_dt': pd.to_datetime(exp_str),
            'exec_ts': exec_ts, 'exec_price': exec_open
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
    print("=" * 85)
    print("BUILDING 100% TRADINGVIEW-STYLE MASTER WORKBOOK")
    print("fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx")
    print("=" * 85)

    df1m = load_stitched_1m(DATA_PARQUET)
    raw_df, raw_sell, raw_buy = load_raw_signals()

    # Load Hawkes
    print(f"Loading Hawkes features from {HAWKES_CSV.name} ...")
    df_h = pd.read_csv(HAWKES_CSV)
    df_h['dt'] = pd.to_datetime(df_h['datetime'])
    df_h = df_h.drop_duplicates(subset=['dt']).sort_values('dt').set_index('dt')
    print(f"Loaded {len(df_h):,} Hawkes rows.")

    # DuckDB connections
    cons = {}
    for yr in ['2021', '2022', '2023', '2024', '2025', '2026']:
        p = DUCKDB_DIR / f"nifty_options_greeks_{yr}.duckdb"
        if p.exists():
            cons[yr] = duckdb.connect(str(p), read_only=True)
            print(f"Connected DuckDB {yr}")

    decay_cache = {}
    sim_cache = {}

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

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
    fill_blue_head = PatternFill(start_color="2B6CB0", end_color="2B6CB0", fill_type="solid")
    fill_teal_head = PatternFill(start_color="2C7A7B", end_color="2C7A7B", fill_type="solid")
    fill_gold = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    fill_zebra = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    fill_buy = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
    fill_sell = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")
    fill_pass = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
    fill_fail = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    fill_sec_bar = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")

    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0")
    )

    summary_records = []

    for s_idx, s in enumerate(BEST_SETTINGS, 1):
        s_name = s['name']
        print(f"\n[{s_idx}/10] Processing {s_name} (TF: {s['tf']}M, ATR: {s['atr']}, Mult: {s['mult']}, Wait: {s['wait']}) ...", flush=True)
        t_start = time.time()

        c_tv = build_candles_tv(df1m, s['tf'])
        dirs = compute_supertrend_jit(c_tv['high'].to_numpy(), c_tv['low'].to_numpy(), c_tv['close'].to_numpy(), s['atr'], s['mult'])
        c_tv['st_dir'] = dirs
        c_end = c_tv['bucket_end'].to_numpy()

        trade_rows = []
        trade_id = 1
        n_raw = len(raw_df)

        for sig_count, (_, r) in enumerate(raw_df.iterrows(), 1):
            if sig_count % 300 == 0:
                print(f"    ... evaluated {sig_count}/{n_raw} signals ({len(trade_rows)} trades executed so far)", flush=True)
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

            # Decay trigger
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

            # Raw exit
            raw_exit_dt, exit_spot, _ = get_raw_exit(sig_dir, conf_dt, raw_sell, raw_buy)

            # Option trade simulation
            sim_k = (str(entry_ts), sig_dir, sell_k, buy_k, exp_str, str(raw_exit_dt))
            if sim_k not in sim_cache:
                sim_cache[sim_k] = simulate_trade(con, entry_ts, entry_price, sig_dir, sell_k, buy_k, exp_str, raw_exit_dt)
            sim_res = sim_cache[sim_k]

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
            else:
                h_score = 0; h_int = 0.0; h_norm = 0.0; brk_out = 0; brk_down = 0; mom_burst = 0; vol_spike = 0

            # 1-Click Gate Flags
            p_ultra = 'PASS' if h_int >= 9.0 else 'FAIL'
            p_high = 'PASS' if (h_int >= 8.5 or h_score >= 4) else 'FAIL'
            p_bal = 'PASS' if (h_score >= 3 or h_norm >= 0.50) else 'FAIL'
            trend_cond = (sig_dir == 'BUY' and brk_out == 1) or (sig_dir == 'SELL' and brk_down == 1)
            p_trend = 'PASS' if trend_cond else 'FAIL'
            p_flow = 'PASS' if h_int >= 7.0 else 'FAIL'

            outcome = 'WIN' if sim_res['OptionPnL'] > 0 else ('LOSS' if sim_res['OptionPnL'] < 0 else 'EVEN')

            trade_rows.append({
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
                'Trade Outcome': outcome,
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
            })
            trade_id += 1

        df_trades = pd.DataFrame(trade_rows)
        base_n = len(df_trades)
        print(f"  Confirmed & executed trades: {base_n:,} in {time.time()-t_start:.1f}s")

        # Evaluate Candidate Rules for Section 1
        results = []
        for r_name, r_fn in CANDIDATE_RULES:
            try:
                sub = r_fn(df_trades)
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
        summary_records.append({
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

        # BUILD OPENPYXL SHEET
        ws = wb.create_sheet(title=s_name[:31])
        ws.views.sheetView[0].showGridLines = True

        # Header Block
        ws['A1'] = f"{s_name} — Hawkes Model Optimization (Option Backtest PnL)"
        ws['A1'].font = font_title
        ws['A2'] = f"Base Trades: {base_n:,} | Ranked by Win Rate % & Option PnL | 100% TradingView Style Candles & Execution"
        ws['A2'].font = font_sub

        sec1_headers = ['Rank', 'Hawkes Filter Rule / Strategy', 'Trades', 'Filtered %', 'Win Rate %', 'Total Option PnL', 'Expectancy (Avg PnL)', 'Profit Factor', 'Avg Return %']
        for c_idx, h_text in enumerate(sec1_headers, 1):
            cell = ws.cell(row=4, column=c_idx, value=h_text)
            cell.font = font_head
            cell.fill = fill_blue_head
            cell.alignment = Alignment(horizontal="center", vertical="center")

        for r_idx, r_dict in enumerate(results_sorted, 1):
            curr_row = 4 + r_idx
            row_vals = [r_idx, r_dict['rule'], r_dict['n'], r_dict['filt_pct'], r_dict['wr_str'], r_dict['tot_pnl_str'], r_dict['avg_pnl_str'], r_dict['pf'], r_dict['avg_ret']]
            for c_idx, val in enumerate(row_vals, 1):
                cell = ws.cell(row=curr_row, column=c_idx, value=val)
                cell.font = font_reg
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center" if c_idx not in [2] else "left", vertical="center")
                if r_idx == 1:
                    cell.fill = fill_gold
                    cell.font = font_bold
                elif r_idx % 2 == 0:
                    cell.fill = fill_zebra

        # Section 2 Bar
        sec2_start = 5 + len(results_sorted) + 2
        ws.cell(row=sec2_start, column=1, value="SECTION 2: COMPLETE EXECUTED OPTION TRADES WITH 1-CLICK HAWKES FILTER GATES").font = font_sec_hdr
        ws.cell(row=sec2_start + 1, column=1, value="Filter on Pass_Ultra_Accuracy == 'PASS' or Pass_High_Accuracy == 'PASS' to isolate high-conviction trades").font = font_sub

        sec2_cols = list(df_trades.columns)
        sec2_head_row = sec2_start + 3

        for c_idx, col_name in enumerate(sec2_cols, 1):
            cell = ws.cell(row=sec2_head_row, column=c_idx, value=col_name)
            cell.font = font_head
            cell.fill = fill_navy
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_i, (_, t_row) in enumerate(df_trades.iterrows(), 1):
            curr_row = sec2_head_row + r_i
            is_even = (r_i % 2 == 0)
            for c_idx, col_name in enumerate(sec2_cols, 1):
                val = t_row[col_name]
                cell = ws.cell(row=curr_row, column=c_idx, value=val)
                cell.font = font_reg
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")

                if is_even:
                    cell.fill = fill_zebra

                if col_name == 'Signal Direction':
                    cell.fill = fill_buy if val == 'BUY' else fill_sell
                    cell.font = font_bold
                elif col_name == 'Trade Outcome':
                    cell.font = font_win if val == 'WIN' else font_loss
                elif col_name in ['Pass_Ultra_Accuracy', 'Pass_High_Accuracy', 'Pass_Balanced', 'Pass_Trend_Aligned', 'Pass_Order_Flow']:
                    cell.fill = fill_pass if val == 'PASS' else fill_fail
                    cell.font = font_bold

        # Auto-adjust column widths
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max(len(str(c.value or '')) for c in col[:sec2_head_row + 15])
            ws.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # BUILD EXECUTIVE DASHBOARD
    print("\nBuilding Executive Dashboard ...")
    ws_dash = wb.create_sheet(title="Executive_Dashboard", index=0)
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
        cell.font = font_head
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, rec in enumerate(summary_records, 1):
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
            if r_idx % 2 == 0:
                cell.fill = fill_zebra

    for col in ws_dash.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(c.value or '')) for c in col)
        ws_dash.column_dimensions[col_letter].width = max(max_len + 3, 12)

    print(f"\nSaving master workbook to {OUT_XLSX} ...")
    wb.save(OUT_XLSX)
    print("SUCCESS: Workbook generated cleanly!")

if __name__ == "__main__":
    main()
