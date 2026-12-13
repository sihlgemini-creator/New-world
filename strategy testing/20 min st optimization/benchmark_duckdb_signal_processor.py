import duckdb
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from algotest_delta_selector.expiry_utils import get_expiry_date

DUCKDB_DIR = Path("duckdb_greeks")
RAW_SIGNALS_FILE = Path("20 min raw signals.xlsx")

# Load raw signals
raw_df = pd.read_excel(RAW_SIGNALS_FILE)
raw_df['raw_dt'] = pd.to_datetime(raw_df['Date and time'])
raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
raw_df = raw_df.sort_values('raw_dt').reset_index(drop=True)
raw_sell = raw_df[raw_df['dir'] == 'SELL'][['raw_dt', 'dir', 'Signal', 'Price']].reset_index(drop=True)
raw_buy = raw_df[raw_df['dir'] == 'BUY'][['raw_dt', 'dir', 'Signal', 'Price']].reset_index(drop=True)

def find_raw_exit_dt(sig_dir: str, ref_time):
    dt = pd.to_datetime(ref_time)
    src = raw_sell if sig_dir == 'BUY' else raw_buy
    future = src[src['raw_dt'] > dt]
    if not future.empty:
        return future.iloc[0]['raw_dt']
    return None

con = duckdb.connect(str(DUCKDB_DIR / "nifty_options_greeks_2021.duckdb"), read_only=True)

# Test 20 signals
test_signals = [
    ("2021-01-01 12:15:00", "SELL"),
    ("2021-01-01 12:55:00", "BUY"),
    ("2021-01-01 15:35:00", "SELL"),
    ("2021-01-04 09:55:00", "BUY"),
    ("2021-01-04 11:35:00", "SELL"),
    ("2021-01-05 10:15:00", "BUY"),
    ("2021-01-05 14:15:00", "BUY"),
    ("2021-01-06 09:55:00", "SELL"),
    ("2021-01-06 13:15:00", "BUY"),
    ("2021-01-07 10:35:00", "SELL"),
]

t0 = time.time()
for c_time_str, sig_dir in test_signals:
    dt = pd.to_datetime(c_time_str)
    opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
    exp_date, _ = get_expiry_date(dt.date())
    exp_str = str(exp_date)

    # 1. strike selection
    end_min = dt + timedelta(seconds=59)
    q_s = f"""
        SELECT strike, delta, open, close
        FROM nifty_options
        WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
          AND expiry = '{exp_str}' AND option_type = '{opt_type}'
    """
    df_s = con.execute(q_s).df()
    if df_s.empty:
        continue
    df_s['d35'] = (df_s['delta'].abs() - 0.35).abs()
    df_s['d15'] = (df_s['delta'].abs() - 0.15).abs()
    s_row = df_s.sort_values('d35').iloc[0]
    b_row = df_s.sort_values('d15').iloc[0]
    s_k, b_k = int(s_row['strike']), int(b_row['strike'])
    s0 = round(float(s_row['open']) - float(b_row['open']), 2)

    # 2. 75-min window
    end_75 = min(dt + timedelta(minutes=75), dt.replace(hour=15, minute=30, second=0))
    q_w = f"""
        SELECT timestamp, strike, open, close
        FROM nifty_options
        WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_75}'
          AND expiry = '{exp_str}' AND strike IN ({s_k}, {b_k}) AND option_type = '{opt_type}'
        ORDER BY timestamp, strike
    """
    df_w = con.execute(q_w).df()
    if df_w.empty:
        continue
    piv = df_w.pivot_table(index='timestamp', columns='strike', values=['open', 'close'])
    piv.columns = [f'{col[0]}_{int(col[1])}' for col in piv.columns]
    if f'close_{s_k}' not in piv.columns or f'close_{b_k}' not in piv.columns:
        continue
    piv = piv.ffill()
    sp_close = piv[f'close_{s_k}'] - piv[f'close_{b_k}']
    sp_open = piv[f'open_{s_k}'] - piv[f'open_{b_k}']

    # test triggers for [1, 2, 3, 5, 7, 10]
    cand_slice = sp_close.iloc[1:]
    for d in [1, 2, 3, 5, 7, 10]:
        trig_target = s0 - d
        trigs = cand_slice[cand_slice <= trig_target]
        trig_min = (trigs.index[0] - dt).total_seconds() / 60.0 if not trigs.empty else None

el = time.time() - t0
print(f"Processed 10 signals in {el:.2f}s ({el/10*1000:.1f} ms per signal)")
