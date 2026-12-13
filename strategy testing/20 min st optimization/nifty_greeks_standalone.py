#!/usr/bin/env python3
"""
========================================================================================
NIFTY Options Greeks & Database Generator (Standalone Production Tool)
========================================================================================
Author: Quant Engine Pipeline
Usage:
    python nifty_greeks_standalone.py

What it does:
    1. Reads daily raw NIFTY option CSV files for chosen years (e.g. 2021 to 2026).
    2. Calculates Synthetic Futures Spot (Put-Call Parity: S = K + CE - PE) at nearest expiry.
    3. Solves Implied Volatility (IV) via vectorized Newton-Raphson.
    4. Calculates exact Black-Scholes Greeks (Delta & Gamma) for ALL expiries & minutes.
    5. Saves one clean, indexed DuckDB file PER YEAR (e.g., nifty_options_greeks_2021.duckdb).
    6. Supports automatic RESUME if stopped mid-way.
========================================================================================
"""

import os
import glob
import re
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
from scipy.special import ndtr
from scipy.stats import norm

# ======================================================================================
# CONFIGURATION - PATHS
# ======================================================================================

# Source folder with yearly raw option CSV folders (2021, 2022, 2023, 2024, 2025, 2026)
# Defaulted to E:\option data as verified on this system
BASE_INPUT_DIR = os.environ.get("GREEKS_INPUT_DIR", r"E:\option data")

# Destination folder where the yearly DuckDB files will be saved
# Supports both D:\Replay bar\backend-option-simulator\data and E:\option data\nifty_options_greeks_db
PRIMARY_OUTPUT_DIR = r"D:\Replay bar\backend-option-simulator\data"
FALLBACK_OUTPUT_DIR = r"E:\option data\nifty_options_greeks_db"

OUTPUT_DIR = os.environ.get("GREEKS_OUTPUT_DIR", PRIMARY_OUTPUT_DIR)

# Years to process
YEARS_TO_PROCESS = ['2021', '2022', '2023', '2024', '2025', '2026']

# Quant Constants (NSE NIFTY Standard)
RISK_FREE_RATE = 0.065          # 6.5% RBI Repo Rate
DIVIDEND_YIELD = 0.013          # 1.3% NIFTY Dividend Yield
CALENDAR_DAYS_YEAR = 365.0
IV_INITIAL_GUESS = 0.25

# ======================================================================================
# TICKER PARSER
# ======================================================================================
MONTHS_MAP = {
    'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6,
    'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
}

# Matches NIFTY options both with and without .NFO suffix
NIFTY_PATTERN = re.compile(r'^(NIFTY)(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)(?:\.NFO)?$', re.IGNORECASE)

def parse_ticker(ticker_str: str):
    m = NIFTY_PATTERN.match(str(ticker_str).strip())
    if not m:
        return None, None, None, None
    _, day, mon, yr, strike, opt_type = m.groups()
    mon_num = MONTHS_MAP.get(mon.upper(), 1)
    exp_str = f"20{yr}-{mon_num:02d}-{int(day):02d}"
    return exp_str, int(strike), opt_type.upper(), str(ticker_str).strip()


# ======================================================================================
# VECTORIZED BSM IV & GREEKS SOLVER
# ======================================================================================
def solve_iv_vectorized(prices, S, K, T, r, q, is_call):
    """Vectorized Newton-Raphson IV solver with high convergence speed."""
    T_safe = np.maximum(T, 1e-8)
    sqrt_T = np.sqrt(T_safe)
    n = len(K)
    iv = np.full(n, IV_INITIAL_GUESS, dtype=np.float32)

    invalid = (prices <= 0.0) | np.isnan(prices)
    iv[invalid] = np.nan

    disc = np.exp(-r * T_safe)
    disc_q = np.exp(-q * T_safe)

    for _ in range(6):
        d1 = (np.log(S / K) + (r - q + 0.5 * iv ** 2) * T_safe) / (iv * sqrt_T)
        d2 = d1 - iv * sqrt_T

        Nd1 = ndtr(d1)
        Nd2 = ndtr(d2)
        nd1 = norm.pdf(d1)

        model_price = np.where(
            is_call,
            S * disc_q * Nd1 - K * disc * Nd2,
            K * disc * ndtr(-d2) - S * disc_q * ndtr(-d1)
        )

        diff = model_price - prices
        vega = S * disc_q * nd1 * sqrt_T
        vega_safe = np.where(vega < 1e-4, 1e-4, vega)
        step = np.clip(diff / vega_safe, -0.3, 0.3)

        iv = np.clip(iv - step, 0.01, 3.0)

    iv[invalid] = np.nan
    return iv


def compute_greeks_vectorized(S, K, T, r, q, sigma, is_call):
    """Computes exact Delta and Gamma."""
    T_safe = np.maximum(T, 1e-8)
    sqrt_T = np.sqrt(T_safe)
    sigma_safe = np.clip(np.where(np.isnan(sigma), 0.15, sigma), 0.01, 3.0)

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma_safe ** 2) * T_safe) / (sigma_safe * sqrt_T)
    Nd1 = ndtr(d1)
    nd1 = norm.pdf(d1)

    disc_q = np.exp(-q * T_safe)

    delta = np.where(is_call, disc_q * Nd1, disc_q * (Nd1 - 1.0))
    gamma = (disc_q * nd1) / (S * sigma_safe * sqrt_T)

    return delta, gamma


# ======================================================================================
# CORE YEAR PROCESSOR
# ======================================================================================
def process_year(year: str, base_src: str, base_dst: str):
    src_dir = os.path.join(base_src, year)
    if not os.path.exists(src_dir):
        print(f"[SKIP] Source folder not found for year {year}: {src_dir}")
        return

    try:
        os.makedirs(base_dst, exist_ok=True)
    except Exception as e:
        print(f"Warning: Cannot create {base_dst} ({e}), switching to fallback: {FALLBACK_OUTPUT_DIR}")
        base_dst = FALLBACK_OUTPUT_DIR
        os.makedirs(base_dst, exist_ok=True)

    dst_db_path = os.path.join(base_dst, f"nifty_options_greeks_{year}.duckdb")

    print("\n" + "=" * 75)
    print(f"PROCESSING YEAR: {year}")
    print(f"Source Folder  : {src_dir}")
    print(f"Destination DB : {dst_db_path}")
    print("=" * 75)

    dst_conn = duckdb.connect(dst_db_path, read_only=False)

    dst_conn.execute("""
        CREATE TABLE IF NOT EXISTS nifty_options (
            underlying VARCHAR,
            expiry DATE,
            strike INTEGER,
            option_type VARCHAR,
            Ticker VARCHAR,
            timestamp TIMESTAMP,
            open FLOAT,
            high FLOAT,
            low FLOAT,
            close FLOAT,
            volume BIGINT,
            open_interest BIGINT,
            spot FLOAT,
            iv FLOAT,
            delta FLOAT,
            gamma FLOAT
        )
    """)

    # Check already processed dates in destination for auto-resume
    processed_dates = set([
        str(r[0]) for r in dst_conn.execute("SELECT DISTINCT CAST(timestamp AS DATE) FROM nifty_options").fetchall()
    ])
    if processed_dates:
        print(f"Found {len(processed_dates)} already processed dates in DB (auto-resuming)")

    # Collect CSV files
    csv_files = sorted(glob.glob(os.path.join(src_dir, "**", "*.csv"), recursive=True))
    unique_files = {}
    date_file_regex = re.compile(r"(\d{2})(\d{2})(\d{4})\.csv$", re.IGNORECASE)

    for f in csv_files:
        fname = os.path.basename(f)
        m = date_file_regex.search(fname)
        key = f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else fname
        if "BACKADJUSTED" in f:
            unique_files[key] = f
        elif key not in unique_files:
            unique_files[key] = f

    file_list = sorted(list(unique_files.values()))
    print(f"Total CSV trading days found: {len(file_list)}")

    start_time = time.time()
    total_rows_inserted = 0

    for idx, fpath in enumerate(file_list, 1):
        t0 = time.time()
        fname = os.path.basename(fpath)

        # Fast skip if date already in DB
        m = date_file_regex.search(fname)
        if m:
            d_str = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
            if d_str in processed_dates:
                continue

        try:
            raw_df = pd.read_csv(fpath)
        except Exception as e:
            print(f"Error reading {fpath}: {e}")
            continue

        if raw_df.empty or 'Ticker' not in raw_df.columns:
            continue

        # Filter only NIFTY (exclude BANKNIFTY, FINNIFTY, NIFTYIT, NIFTYNXT)
        raw_df = raw_df[raw_df['Ticker'].astype(str).str.startswith('NIFTY')].copy()
        raw_df = raw_df[~raw_df['Ticker'].astype(str).str.startswith(('NIFTYIT', 'NIFTYNXT'))].copy()
        if raw_df.empty:
            continue

        # Parse Tickers
        parsed = [parse_ticker(t) for t in raw_df['Ticker']]
        valid_mask = [p[0] is not None for p in parsed]
        if not any(valid_mask):
            continue

        raw_df = raw_df[valid_mask].copy()
        parsed_valid = [p for p in parsed if p[0] is not None]

        raw_df['expiry'] = [p[0] for p in parsed_valid]
        raw_df['strike'] = [p[1] for p in parsed_valid]
        raw_df['option_type'] = [p[2] for p in parsed_valid]
        raw_df['underlying'] = 'NIFTY'

        # Parse Timestamp with dayfirst=True
        try:
            raw_df['timestamp'] = pd.to_datetime(raw_df['Date'].astype(str) + ' ' + raw_df['Time'].astype(str), format='mixed', dayfirst=True)
        except Exception:
            raw_df['timestamp'] = pd.to_datetime(raw_df['Date'].astype(str) + ' ' + raw_df['Time'].astype(str), dayfirst=True)

        trade_date_str = str(raw_df['timestamp'].dt.date.iloc[0])
        if trade_date_str in processed_dates:
            continue

        # Rename standard columns
        rename_map = {
            'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close',
            'Volume': 'volume', 'Open Interest': 'open_interest', 'OpenInterest': 'open_interest'
        }
        for k, v in rename_map.items():
            if k in raw_df.columns:
                raw_df.rename(columns={k: v}, inplace=True)

        if 'open_interest' not in raw_df.columns:
            raw_df['open_interest'] = 0

        # Fill NAs and ensure proper types
        raw_df['open'] = pd.to_numeric(raw_df['open'], errors='coerce').fillna(0.0).astype(np.float32)
        raw_df['high'] = pd.to_numeric(raw_df['high'], errors='coerce').fillna(0.0).astype(np.float32)
        raw_df['low'] = pd.to_numeric(raw_df['low'], errors='coerce').fillna(0.0).astype(np.float32)
        raw_df['close'] = pd.to_numeric(raw_df['close'], errors='coerce').fillna(0.0).astype(np.float32)
        raw_df['volume'] = pd.to_numeric(raw_df['volume'], errors='coerce').fillna(0).astype(np.int64)
        raw_df['open_interest'] = pd.to_numeric(raw_df['open_interest'], errors='coerce').fillna(0).astype(np.int64)

        # Calculate Synthetic Spot via Put-Call Parity at nearest expiry
        nearest_exp = raw_df['expiry'].min()
        nearest_slice = raw_df[raw_df['expiry'] == nearest_exp]

        pivoted = nearest_slice.pivot_table(
            index=['timestamp', 'strike'],
            columns='option_type',
            values='close',
            aggfunc='last'
        ).reset_index()

        if 'CE' in pivoted.columns and 'PE' in pivoted.columns:
            pivoted.dropna(subset=['CE', 'PE'], inplace=True)
            pivoted['diff'] = (pivoted['CE'] - pivoted['PE']).abs()
            best_strikes = pivoted.sort_values('diff').groupby('timestamp').first().reset_index()
            best_strikes['spot'] = best_strikes['strike'] + best_strikes['CE'] - best_strikes['PE']
            spot_map = dict(zip(best_strikes['timestamp'], best_strikes['spot']))
        else:
            spot_map = {}

        # Default fallback spot level per year if missing
        default_spot = 15000.0 if year == '2021' else (17500.0 if year in ['2022', '2023'] else 22000.0)
        raw_df['spot'] = raw_df['timestamp'].map(spot_map).ffill().bfill().fillna(default_spot).astype(np.float32)

        # Time-to-Expiry in fractional years (expiry at 15:30:00)
        exp_datetimes = pd.to_datetime(raw_df['expiry'].astype(str) + ' 15:30:00')
        delta_secs = (exp_datetimes - raw_df['timestamp']).dt.total_seconds().clip(lower=1.0)
        T_arr = (delta_secs / (CALENDAR_DAYS_YEAR * 86400.0)).values.astype(np.float32)

        S_arr = raw_df['spot'].values
        K_arr = raw_df['strike'].values.astype(np.float32)
        P_arr = raw_df['close'].values.astype(np.float32)
        is_call_arr = (raw_df['option_type'] == 'CE').values

        # Greeks Vectorization
        ivs = solve_iv_vectorized(P_arr, S_arr, K_arr, T_arr, RISK_FREE_RATE, DIVIDEND_YIELD, is_call_arr)
        deltas, gammas = compute_greeks_vectorized(S_arr, K_arr, T_arr, RISK_FREE_RATE, DIVIDEND_YIELD, ivs, is_call_arr)

        raw_df['iv'] = np.round(ivs * 100, 2)
        raw_df['delta'] = np.round(deltas, 2)
        raw_df['gamma'] = np.round(gammas, 6)

        # Insert batch into DuckDB
        dst_conn.register('df_view', raw_df)
        dst_conn.execute("""
            INSERT INTO nifty_options 
            SELECT underlying, CAST(expiry AS DATE), strike, option_type, Ticker, timestamp, open, high, low, close, volume, open_interest, spot, iv, delta, gamma
            FROM df_view
        """)
        dst_conn.unregister('df_view')

        rows_cnt = len(raw_df)
        total_rows_inserted += rows_cnt
        processed_dates.add(trade_date_str)
        elapsed = time.time() - t0
        total_elapsed = time.time() - start_time
        avg_rate = total_rows_inserted / total_elapsed if total_elapsed > 0 else 0
        rem_files = len(file_list) - idx
        eta_mins = (rem_files * (total_elapsed / idx)) / 60.0

        num_expiries = raw_df['expiry'].nunique()
        print(f"[{year} {idx}/{len(file_list)}] {trade_date_str} | {rows_cnt:,} rows ({num_expiries} expiries) in {elapsed:.1f}s | Speed: {avg_rate:,.0f} r/s | ETA: {eta_mins:.1f}m")

    # Create Indexes for fast querying
    print(f"\nCreating search indexes for {year}...")
    dst_conn.execute(f"CREATE INDEX IF NOT EXISTS idx_nifty_{year}_ts_exp ON nifty_options (timestamp, expiry)")
    dst_conn.execute(f"CREATE INDEX IF NOT EXISTS idx_nifty_{year}_strike ON nifty_options (strike)")
    dst_conn.close()

    print("=" * 75)
    print(f"SUCCESS: Year {year} complete! Total Rows: {total_rows_inserted:,} in {(time.time() - start_time)/60:.1f} mins")
    print(f"Database File: {dst_db_path}")
    print("=" * 75)


def main():
    print("*" * 75)
    print("NIFTY GREEKS MULTI-YEAR BATCH PIPELINE")
    print("*" * 75)
    print(f"Source Directory : {BASE_INPUT_DIR}")
    print(f"Output Directory : {OUTPUT_DIR}")
    print(f"Target Years     : {YEARS_TO_PROCESS}")
    print("*" * 75)

    for yr in YEARS_TO_PROCESS:
        process_year(str(yr), BASE_INPUT_DIR, OUTPUT_DIR)

    print("\nALL SELECTED YEARS PROCESSED SUCCESSFULLY!")

if __name__ == '__main__':
    main()
