"""
backtest_engine_ref.py
──────────────────────
Production-grade parallel backtesting engine for NIFTY Credit Spreads (2021 - 2026)
incorporating reference code architecture with ultra-fast line filtering and zero memory footprint.
"""

import os
import re
import io
import math
import time
import datetime
from datetime import timedelta
import logging
from pathlib import Path
import warnings
import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple, Any
from multiprocessing import Pool, cpu_count

import config

warnings.filterwarnings("ignore")
logger = logging.getLogger("backtest_engine_ref")


# ── Reference Expiry Calculation Logic ─────────────────────────────────────────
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

    # 1. Transition Override (Aug 26 - Aug 30, 2025)
    if datetime.date(2025, 8, 26) <= entry_date_only <= datetime.date(2025, 8, 30):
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


# ── Dynamic Exchange Lot Size ──────────────────────────────────────────────────
def get_nifty_lot_size(trade_date: datetime.date) -> int:
    if trade_date < datetime.date(2021, 7, 1):
        return 75
    elif trade_date < datetime.date(2024, 4, 26):
        return 50
    elif trade_date < datetime.date(2024, 11, 20):
        return 25
    else:
        return 75


# ── Options CSV Path Pre-Indexing ─────────────────────────────────────────────
def build_options_path_cache(options_data_root):
    print("Pre-indexing options data directory...", flush=True)
    t0 = time.time()
    cache = {}
    for root, _, files in os.walk(options_data_root):
        for f in files:
            if f.lower().endswith('.csv'):
                m = re.search(r'(\d{8})\.csv$', f, re.IGNORECASE)
                if m:
                    cache[m.group(1)] = os.path.join(root, f)
    print(f"Pre-indexed {len(cache)} options CSV files in {time.time() - t0:.2f}s.", flush=True)
    return cache


# ── Ultra-Fast Line Filtered Option Data Extraction ───────────────────────────
def extract_target_tickers_from_csv(csv_path: str, tickers_set: set) -> Optional[pd.DataFrame]:
    if not os.path.exists(csv_path):
        return None

    byte_tickers = [t.encode('utf-8') for t in tickers_set]
    matched_lines = []
    try:
        with open(csv_path, 'rb') as f:
            raw_bytes = f.read()

        for line in raw_bytes.splitlines():
            for b_t in byte_tickers:
                if b_t in line:
                    matched_lines.append(line)
                    break

        if not matched_lines:
            return None

        header = b"Ticker,Date,Time,Open,High,Low,Close,Volume,OpenInterest\n"
        df = pd.read_csv(io.BytesIO(header + b'\n'.join(matched_lines)), header=0, on_bad_lines='skip', engine='c')
        df.columns = [str(c).strip() for c in df.columns]

        if 'Ticker' in df.columns:
            df['Ticker'] = df['Ticker'].astype(str).str.strip()

        if 'Close' in df.columns:
            df['Close'] = pd.to_numeric(df['Close'], errors='coerce')

        if 'Date' in df.columns and 'Time' in df.columns:
            date_str = df['Date'].astype(str).str.strip()
            time_str = df['Time'].astype(str).str.strip()
            df['timestamp'] = pd.to_datetime(date_str + ' ' + time_str, dayfirst=True, errors='coerce')

        return df.dropna(subset=['timestamp', 'Ticker', 'Close'])
    except Exception as exc:
        return None


# ── Single Trade Simulation Worker ─────────────────────────────────────────────
def process_single_trade(args):
    trade_info, options_cache = args

    entry_ts = pd.to_datetime(trade_info['confirmation_time'])
    direction = str(trade_info['signal_direction']).strip().upper()
    opt_type = str(trade_info['option_type']).strip().upper()
    status = str(trade_info['status']).strip().upper()

    strike_070 = float(trade_info['strike_070']) if pd.notna(trade_info['strike_070']) else 0.0
    strike_030 = float(trade_info['strike_030']) if pd.notna(trade_info['strike_030']) else 0.0
    premium_070_entry = float(trade_info['premium_070']) if pd.notna(trade_info['premium_070']) else 0.0
    premium_030_entry = float(trade_info['premium_030']) if pd.notna(trade_info['premium_030']) else 0.0
    next_entry_ts = pd.to_datetime(trade_info['next_entry_ts']) if trade_info.get('next_entry_ts') else None

    exp_dt = get_expiry_date(entry_ts)
    exp_dt = pd.to_datetime(exp_dt)

    lot_size = get_nifty_lot_size(entry_ts.date())
    lots = config.LOTS_PER_TRADE
    total_qty = lot_size * lots
    tx_cost = config.TRANSACTION_COST_PER_SPREAD

    entry_spread_credit = premium_070_entry - premium_030_entry
    initial_net_credit_rs = entry_spread_credit * total_qty

    base_result = {
        'Trade_ID': entry_ts.strftime('%Y%m%d_%H%M%S'),
        'Signal_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
        'Direction': direction,
        'Option_Type': opt_type,
        'Expiry_Date': exp_dt.strftime('%d%b%y').upper() if exp_dt else "",
        'Strike_070_Sell': strike_070,
        'Premium_070_Entry': premium_070_entry,
        'Strike_030_Buy': strike_030,
        'Premium_030_Entry': premium_030_entry,
        'Entry_Spread_Credit': round(entry_spread_credit, 2),
        'Initial_Credit_Rupees': round(initial_net_credit_rs, 2),
        'Lot_Size': lot_size,
        'Status': status,
    }

    if status != 'OK' or strike_070 <= 0 or strike_030 <= 0 or exp_dt is None:
        base_result.update({
            'Entry_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'Exit_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'Exit_Type': f"SKIPPED ({status})" if status != 'OK' else "INVALID_STRIKE",
            'Highest_Profit_Reached': 0.0,
            'TSL_Activated': False,
            'Active_Locked_Profit': 0.0,
            'Leg_070_Exit_Price': premium_070_entry,
            'Leg_030_Exit_Price': premium_030_entry,
            'Exit_Spread_Price': round(entry_spread_credit, 2),
            'Gross_PnL_Rupees': 0.0,
            'Transaction_Costs': 0.0,
            'Trade_PnL_Rupees': 0.0,
            'Trade_Duration_Minutes': 0,
        })
        return base_result

    exp_str = exp_dt.strftime('%d%b%y').upper()
    leg_sell_ticker = f"NIFTY{exp_str}{int(strike_070)}{opt_type}.NFO" # Sell Leg 0.70
    leg_buy_ticker  = f"NIFTY{exp_str}{int(strike_030)}{opt_type}.NFO" # Buy Leg 0.30

    base_result['Leg_070_Sell_Ticker'] = leg_sell_ticker
    base_result['Leg_030_Buy_Ticker']  = leg_buy_ticker

    current_d = entry_ts.date()
    calculated_exp = exp_dt.date()
    leg_sell_candles = []
    leg_buy_candles  = []
    target_tickers = {leg_sell_ticker, leg_buy_ticker}

    while current_d <= calculated_exp:
        d_str = current_d.strftime('%d%m%Y')
        csv_p = options_cache.get(d_str, None)
        if csv_p:
            day_df = extract_target_tickers_from_csv(csv_p, target_tickers)
            if day_df is not None and not day_df.empty:
                l_sell = day_df[day_df['Ticker'] == leg_sell_ticker]
                l_buy  = day_df[day_df['Ticker'] == leg_buy_ticker]
                if not l_sell.empty and not l_buy.empty:
                    l_sell = l_sell.drop_duplicates('timestamp', keep='first')
                    l_buy  = l_buy.drop_duplicates('timestamp', keep='first')
                    leg_sell_candles.append(l_sell[['timestamp', 'Close']])
                    leg_buy_candles.append(l_buy[['timestamp', 'Close']])
        current_d += timedelta(days=1)

    if not leg_sell_candles or not leg_buy_candles:
        base_result.update({
            'Entry_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'Exit_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'Exit_Type': "DATA_NOT_FOUND",
            'Highest_Profit_Reached': 0.0,
            'TSL_Activated': False,
            'Active_Locked_Profit': 0.0,
            'Leg_070_Exit_Price': premium_070_entry,
            'Leg_030_Exit_Price': premium_030_entry,
            'Exit_Spread_Price': round(entry_spread_credit, 2),
            'Gross_PnL_Rupees': 0.0,
            'Transaction_Costs': 0.0,
            'Trade_PnL_Rupees': 0.0,
            'Trade_Duration_Minutes': 0,
        })
        return base_result

    sell_df = pd.concat(leg_sell_candles).sort_values('timestamp')
    buy_df  = pd.concat(leg_buy_candles).sort_values('timestamp')

    merged = pd.merge(sell_df, buy_df, on='timestamp', suffixes=('_sell', '_buy')).sort_values('timestamp')
    merged = merged[merged['timestamp'] >= entry_ts]

    if next_entry_ts:
        merged_window = merged[merged['timestamp'] <= next_entry_ts]
    else:
        merged_window = merged

    if merged_window.empty:
        merged_window = merged

    if merged_window.empty:
        base_result.update({
            'Entry_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'Exit_Time': entry_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'Exit_Type': "EMPTY_WINDOW",
            'Highest_Profit_Reached': 0.0,
            'TSL_Activated': False,
            'Active_Locked_Profit': 0.0,
            'Leg_070_Exit_Price': premium_070_entry,
            'Leg_030_Exit_Price': premium_030_entry,
            'Exit_Spread_Price': round(entry_spread_credit, 2),
            'Gross_PnL_Rupees': 0.0,
            'Transaction_Costs': 0.0,
            'Trade_PnL_Rupees': 0.0,
            'Trade_Duration_Minutes': 0,
        })
        return base_result

    actual_entry_time = merged_window.iloc[0]['timestamp']

    # ── Vectorized State Machine Evaluation ───────────────────────────────────
    max_plan_profit = config.MAX_PLAN_PROFIT          # ₹3,000 TP target
    tsl_activation   = config.TSL_ACTIVATION_PROFIT    # ₹2,000 activation
    tsl_step         = config.TSL_STEP                 # ₹100 step
    tsl_offset       = config.TSL_OFFSET               # ₹1,900 formula offset

    merged_window = merged_window.copy()
    merged_window['net_spread'] = merged_window['Close_sell'] - merged_window['Close_buy']
    merged_window['gross_pnl'] = (entry_spread_credit - merged_window['net_spread']) * total_qty
    merged_window['net_pnl'] = merged_window['gross_pnl'] - tx_cost

    merged_window['highest_pnl'] = merged_window['net_pnl'].cummax()
    merged_window['tsl_active'] = merged_window['highest_pnl'] >= tsl_activation
    merged_window['level_lock'] = np.where(
        merged_window['tsl_active'],
        np.floor(merged_window['highest_pnl'] / tsl_step) * tsl_step - tsl_offset,
        0.0
    )
    merged_window['locked_profit'] = pd.Series(merged_window['level_lock'], index=merged_window.index).cummax()

    merged_window['tp_hit'] = (merged_window['net_pnl'] >= max_plan_profit) | (merged_window['highest_pnl'] >= max_plan_profit)
    merged_window['tsl_hit'] = merged_window['tsl_active'] & (merged_window['net_pnl'] <= merged_window['locked_profit'])
    
    if next_entry_ts:
        merged_window['signal_exit'] = merged_window['timestamp'] >= next_entry_ts
    else:
        merged_window['signal_exit'] = False

    merged_window['exit_trig'] = merged_window['tp_hit'] | merged_window['tsl_hit'] | merged_window['signal_exit']

    exit_bars = merged_window[merged_window['exit_trig']]

    if not exit_bars.empty:
        first_exit = exit_bars.iloc[0]
        exit_time = first_exit['timestamp']
        exit_p_sell = float(first_exit['Close_sell'])
        exit_p_buy  = float(first_exit['Close_buy'])
        highest_profit_reached = float(first_exit['highest_pnl'])
        tsl_active = bool(first_exit['tsl_active'])
        active_locked_profit = float(first_exit['locked_profit'])

        if bool(first_exit['signal_exit']):
            exit_type = "SIGNAL_CHANGE_EXIT"
        elif bool(first_exit['tp_hit']):
            exit_type = "MAX_PROFIT_TP"
        else:
            exit_type = f"TSL_HIT (Locked Rs {active_locked_profit:,.0f})"
    else:
        last_bar = merged_window.iloc[-1]
        exit_time = last_bar['timestamp']
        exit_p_sell = float(last_bar['Close_sell'])
        exit_p_buy  = float(last_bar['Close_buy'])
        highest_profit_reached = float(last_bar['highest_pnl'])
        tsl_active = bool(last_bar['tsl_active'])
        active_locked_profit = float(last_bar['locked_profit'])
        if exit_time.date() >= calculated_exp:
            exit_type = "EXPIRY_EXIT"
        else:
            exit_type = "END_OF_DATA_EXIT"

    exit_spread_price = exit_p_sell - exit_p_buy
    gross_pnl = (entry_spread_credit - exit_spread_price) * total_qty
    net_pnl = gross_pnl - tx_cost

    base_result.update({
        'Entry_Time': actual_entry_time.strftime('%Y-%m-%d %H:%M:%S'),
        'Exit_Time': exit_time.strftime('%Y-%m-%d %H:%M:%S'),
        'Exit_Type': exit_type,
        'Highest_Profit_Reached': round(highest_profit_reached, 2),
        'TSL_Activated': tsl_active,
        'Active_Locked_Profit': round(active_locked_profit, 2),
        'Leg_070_Exit_Price': round(exit_p_sell, 2),
        'Leg_030_Exit_Price': round(exit_p_buy, 2),
        'Exit_Spread_Price': round(exit_spread_price, 2),
        'Gross_PnL_Rupees': round(gross_pnl, 2),
        'Transaction_Costs': round(tx_cost, 2),
        'Trade_PnL_Rupees': round(net_pnl, 2),
        'Trade_Duration_Minutes': int((exit_time - actual_entry_time).total_seconds() / 60.0),
    })

    return base_result
