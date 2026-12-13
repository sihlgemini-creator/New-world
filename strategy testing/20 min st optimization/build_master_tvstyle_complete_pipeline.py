#!/usr/bin/env python3
"""
build_master_tvstyle_complete_pipeline.py
=============================================================================
Rebuilds the entire master workbook:
'fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx'

100% TRADINGVIEW (TV) STYLE ARCHITECTURE:
1. Ground-Truth 20M FVG Signals:
   Driven strictly from '20 min raw signals.xlsx' (TradingView's exported strategy trades).
   No phantom signals across overnight session gaps!
2. TradingView-Style Candle Construction:
   Using build_candles_tv for all Supertrend timeframes (3M to 15M).
   Tail minutes merged into the last full candle (18 candles/day for 20M).
3. Exact Supertrend Confirmation:
   Evaluated at the exact TradingView candle completion time (e.g., 09:55:00)
   with immediate (W=0) or delayed (1..W) confirmation window.
4. Credit Spread Selection & 3-Point Decay Trigger:
   Selection Time = exact confirmation time (properly formatted HH:MM:SS).
   Selects weekly expiry ~0.35 delta sell leg and ~0.15 delta buy leg.
   Monitors spread decay target (S0 - decay) within the configured window.
   Execution at OPEN of immediately following 1-minute candle.
5. True Option PnL & Trade Management:
   SL = 1.25x Entry Price, TP = 0.60x Entry Price.
   Scheduled exit on next raw opposite signal or weekly expiry session close.
6. Hawkes 15M Integration (-1 Candle Rule):
   target_ts = floor_15min(EntryTimestamp) - 15min (clamped to 09:30:00).
   1-Click filter gate columns: Ultra_Accuracy, High_Accuracy, Balanced, etc.
7. Hawkes Parametric Sweeps & Executive Dashboard:
   Evaluates all 17 rules ranked by Win Rate %, Total Option PnL, PF, Expectancy.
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
    ("Ultra Accuracy: Hawkes Int >= 9.0", lambda df: df[df['Hawkes_hawkes_intensity'] >= 9.0]),
    ("High Accuracy: Int >= 8.5 | Score >= 4", lambda df: df[(df['Hawkes_hawkes_intensity'] >= 8.5) | (df['Hawkes_intensity_score'] >= 4)]),
    ("High Accuracy: Hawkes Int >= 8.5", lambda df: df[df['Hawkes_hawkes_intensity'] >= 8.5]),
    ("High Conviction: Intensity Score >= 4", lambda df: df[df['Hawkes_intensity_score'] >= 4]),
    ("Balanced: Int >= 7.0 OR Score >= 3", lambda df: df[(df['Hawkes_hawkes_intensity'] >= 7.0) | (df['Hawkes_intensity_score'] >= 3)]),
    ("Balanced: Score >= 3 OR Norm >= 0.50", lambda df: df[(df['Hawkes_intensity_score'] >= 3) | (df['Hawkes_normalized_intensity'] >= 0.50)]),
    ("Norm Intensity >= 0.50", lambda df: df[df['Hawkes_normalized_intensity'] >= 0.50]),
    ("Norm Intensity >= 0.40", lambda df: df[df['Hawkes_normalized_intensity'] >= 0.40]),
    ("Momentum: Intensity Score >= 3", lambda df: df[df['Hawkes_intensity_score'] >= 3]),
    ("Order Flow: Hawkes Int >= 7.0", lambda df: df[df['Hawkes_hawkes_intensity'] >= 7.0]),
    ("Order Flow: Hawkes Int >= 6.0", lambda df: df[df['Hawkes_hawkes_intensity'] >= 6.0]),
    ("Volatility Surge (Vol Spike == 1)", lambda df: df[df['Hawkes_volatility_spike'] == 1]),
    ("Trend Aligned (Breakout/Down == 1)", lambda df: df[
        ((df['Signal Direction'] == 'BUY') & (df['Breakout'] == 1)) |
        ((df['Signal Direction'] == 'SELL') & (df['Breakdown'] == 1))
    ]),
    ("Noise Exclusion: Norm >= 0.25", lambda df: df[df['Hawkes_normalized_intensity'] >= 0.25]),
    ("Noise Exclusion: Exclude Score 1 & 2", lambda df: df[~df['Hawkes Score'].isin([1, 2])]),
    ("Directional Contra Filtered", lambda df: df[
        ~(((df['Signal Direction'] == 'BUY') & (df['Breakdown'] == 1)) |
          ((df['Signal Direction'] == 'SELL') & (df['Breakout'] == 1)))
    ]),
]

def format_ticker(exp_dt: datetime, strike: int, opt_type: str) -> str:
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

def load_duckdb_connections():
    cons = {}
    for yr in ['2021', '2022', '2023', '2024', '2025', '2026']:
        db_p = DUCKDB_DIR / f"nifty_options_greeks_{yr}.duckdb"
        if db_p.exists():
            cons[yr] = duckdb.connect(str(db_p), read_only=True)
    return cons

def get_leg_series(con, start_dt, end_dt, exp_str, strike, opt_type):
    q = f"""
        SELECT timestamp, open, close
        FROM nifty_options
        WHERE timestamp >= '{start_dt}' AND timestamp <= '{end_dt}'
          AND expiry = '{exp_str}' AND strike = {strike} AND option_type = '{opt_type}'
        ORDER BY timestamp
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df = df.drop_duplicates(subset=['timestamp']).set_index('timestamp')
    return df

def simulate_spread_trade(con, sel_ts, entry_ts, entry_price, sig_dir, sell_strike, buy_strike, exp_str, exp_dt, raw_exit_dt):
    opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
    sell_leg = format_ticker(exp_dt, sell_strike, opt_type)
    buy_leg = format_ticker(exp_dt, buy_strike, opt_type)

    if raw_exit_dt is None or raw_exit_dt <= entry_ts:
        raw_exit_dt = entry_ts + timedelta(days=2)
        raw_exit_dt = raw_exit_dt.replace(hour=15, minute=29, second=0)

    # Expiry close cutoff (15:20 on expiry day)
    exp_close_dt = pd.Timestamp.combine(exp_dt.date() if hasattr(exp_dt, 'date') else exp_dt, dtime(15, 20))
    sim_end_dt = min(raw_exit_dt, exp_close_dt)

    s_df = get_leg_series(con, entry_ts, sim_end_dt, exp_str, sell_strike, opt_type)
    b_df = get_leg_series(con, entry_ts, sim_end_dt, exp_str, buy_strike, opt_type)

    if s_df.empty or b_df.empty:
        # Fallback scheduled exit
        sl = round(entry_price * 1.25, 2)
        tp = round(entry_price * 0.60, 2)
        return {
            'SellLeg': sell_leg, 'BuyLeg': buy_leg, 'EntryPrice': entry_price,
            'SL': sl, 'TP': tp, 'ExitTimestamp': sim_end_dt,
            'ExitTime': sim_end_dt.strftime('%H:%M:%S'), 'ExitDate': sim_end_dt.date(),
            'ExitPrice': entry_price, 'ExitType': 'NO_EXIT_SERIES', 'OptionPnL': 0.0, 'Return_Pct': 0.0
        }

    # Generate continuous trading minutes
    trading_minutes = []
    curr = entry_ts.date()
    while curr <= sim_end_dt.date():
        day_start = pd.Timestamp.combine(curr, dtime(9, 15))
        day_end = pd.Timestamp.combine(curr, dtime(15, 30))
        d_idx = pd.date_range(day_start, day_end, freq='1min')
        trading_minutes.extend(d_idx)
        curr += timedelta(days=1)

    all_idx = pd.DatetimeIndex(trading_minutes)
    all_idx = all_idx[(all_idx >= entry_ts) & (all_idx <= sim_end_dt)]

    s_df = s_df.reindex(all_idx).ffill().bfill()
    b_df = b_df.reindex(all_idx).ffill().bfill()

    spread_close = s_df['close'] - b_df['close']
    spread_open = s_df['open'] - b_df['open']

    sl = round(entry_price * 1.25, 2)
    tp = round(entry_price * 0.60, 2)

    exit_ts = None
    exit_price = None
    exit_type = None

    # Check bar by bar from entry_ts forward
    eval_bars = all_idx[all_idx >= entry_ts]
    for bar_ts in eval_bars:
        s_c = spread_close.loc[bar_ts]
        # Morning session breakout exit check
        if bar_ts.time() <= dtime(9, 25):
            if s_c <= tp:
                exit_ts = bar_ts
                exit_price = round(float(s_c), 2)
                exit_type = 'TP_BREAKOUT_MORNING'
                break
        if s_c >= sl:
            exit_ts = bar_ts
            exit_price = round(float(s_c), 2)
            exit_type = 'SL'
            break
        elif s_c <= tp:
            exit_ts = bar_ts
            exit_price = round(float(s_c), 2)
            exit_type = 'TP'
            break

    if exit_type is None:
        exit_ts = eval_bars[-1]
        exit_price = round(float(spread_close.loc[exit_ts]), 2)
        exit_type = 'SCHEDULED_EXIT'

    pnl = round(entry_price - exit_price, 2)
    ret_pct = round((pnl / entry_price) * 100, 2) if entry_price > 0 else 0.0

    return {
        'SellLeg': sell_leg,
        'BuyLeg': buy_leg,
        'EntryPrice': entry_price,
        'SL': sl,
        'TP': tp,
        'ExitTimestamp': exit_ts,
        'ExitTime': exit_ts.strftime('%H:%M:%S'),
        'ExitDate': exit_ts.date(),
        'ExitPrice': exit_price,
        'ExitType': exit_type,
        'OptionPnL': pnl,
        'Return_Pct': ret_pct
    }

def evaluate_rule(sub_df, total_trades):
    n = len(sub_df)
    filt_pct = round((1.0 - (n / total_trades)) * 100, 1) if total_trades else 0.0
    if n == 0:
        return {'Trades': 0, 'Filtered_Pct': f"{filt_pct}%", 'Win_Rate_Pct': '0.00%', 'Total_PnL': '+0.00', 'Expectancy': '+0.00', 'Profit_Factor': '0.00', 'Avg_Return_Pct': '+0.00%'}
    wins = (sub_df['Option PnL'] > 0).sum()
    wr = round((wins / n) * 100, 2)
    tot_pnl = round(float(sub_df['Option PnL'].sum()), 2)
    exp = round(tot_pnl / n, 2)
    gross_win = float(sub_df[sub_df['Option PnL'] > 0]['Option PnL'].sum())
    gross_loss = abs(float(sub_df[sub_df['Option PnL'] < 0]['Option PnL'].sum()))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    avg_ret = round(float(sub_df['Return %'].mean()), 2)
    sign = '+' if tot_pnl >= 0 else ''
    sign_exp = '+' if exp >= 0 else ''
    sign_ret = '+' if avg_ret >= 0 else ''
    return {
        'Trades': n,
        'Filtered_Pct': f"{filt_pct}%",
        'Win_Rate_Pct': f"{wr:.2f}%",
        'Total_PnL': f"{sign}{tot_pnl:,.2f}",
        'Expectancy': f"{sign_exp}{exp:,.2f}",
        'Profit_Factor': f"{pf:.2f}",
        'Avg_Return_Pct': f"{sign_ret}{avg_ret:.2f}%"
    }

print("Script template ready.")
