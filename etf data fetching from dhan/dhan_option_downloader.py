#!/usr/bin/env python3
"""
Dhan Expired Nifty Options Downloader (Consolidated GFDL Version)
-----------------------------------------------------------------
Objective:
Download 1-minute historical data for expired options contracts using the 
Dhan Rolling Option API (POST /v2/charts/rollingoption) and save it in 
consolidated day-wise GFDL formatted CSV files.

Fixes applied:
1. Rolling Option API Constraint: Dhan /charts/rollingoption endpoint strictly
   requires 1-day windows (multi-day requests return HTTP 400 DH-905). We query
   trading day by trading day.
2. Crash Resilience: Each trading day is consolidated, validated, and saved
   immediately to disk (D:\\exit time option\\option data\\new folder) so no progress
   is ever lost.
3. Resume Support: Existing daily GFDL files are detected and automatically skipped.
4. Rate Limiting: Tuned thread pool with exponential backoff for Dhan API stability.
"""

import os
import sys
import time
import logging
import datetime
import glob
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ==============================================================================
# Dhan API Credentials & Date Ranges
# ==============================================================================
CLIENT_ID = "1105863843"
ACCESS_TOKEN = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzUxMiJ9.eyJ1c2VyUmVnaW9uIjoiUjEiLCJpc3MiOiJkaGFuIiwicGFydG5lcklkIjoiIiwiZXhwIjoxNzk0ODg2NjM5LCJpYXQiOjE3OTQ4MDAyMzksInRva2VuQ29uc3VtZXJUeXBlIjoiU0VMRiIsIndlYmhvb2tVcmwiOiIiLCJkaGFuQ2xpZW50SWQiOiIxMTA1ODYzODQzIn0.u2-9EEKE4Xri_VPkJ35U0ys27rCfkrUDbPUQzKF2ccrvklG4uXqDbszCNlTflQSgBn-821SFaWhRnlnMaDLazg"

FROM_DATE = "2026-07-10"
TO_DATE = "2026-11-16"

BASE_URL = "https://api.dhan.co/v2"
OUTPUT_BASE_DIR = r"D:\exit time option\option data\new folder"
CACHE_DIR = os.path.join("Output", ".cache_rolling")

# Set up logging to console and file
LOG_DIR = os.path.join(OUTPUT_BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "option_downloader.log")

logger = logging.getLogger("dhan_option_downloader")
logger.setLevel(logging.INFO)
logger.handlers.clear()

log_fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

ch = logging.StreamHandler(sys.stdout)
ch.setFormatter(log_fmt)
logger.addHandler(ch)

fh = logging.FileHandler(LOG_FILE, mode='a', encoding='utf-8')
fh.setFormatter(log_fmt)
logger.addHandler(fh)

class InvalidTokenError(Exception):
    pass

class DhanAPIError(Exception):
    pass

# ==============================================================================
# Helper Calendar & Symbol Resolution Functions
# ==============================================================================

def get_weekly_expiry(trade_date, expiry_code):
    """
    Calculates the weekly contract expiry date (Tuesday) dynamically
    based on the trading date and expiry code.
    """
    days_ahead = 1 - trade_date.weekday()
    if days_ahead < 0:
        days_ahead += 7
        
    first_tuesday = trade_date + datetime.timedelta(days=days_ahead)
    target_expiry = first_tuesday + datetime.timedelta(weeks=(expiry_code - 1))
    return target_expiry

def get_last_tuesday(year, month):
    if month == 12:
        next_month_start = datetime.date(year + 1, 1, 1)
    else:
        next_month_start = datetime.date(year, month + 1, 1)
    last_day = next_month_start - datetime.timedelta(days=1)
    
    days_to_subtract = last_day.weekday() - 1
    if days_to_subtract < 0:
        days_to_subtract += 7
    return last_day - datetime.timedelta(days=days_to_subtract)

def get_monthly_expiry(trade_date, expiry_code):
    current_month_last_tuesday = get_last_tuesday(trade_date.year, trade_date.month)
    
    if trade_date <= current_month_last_tuesday:
        offset = expiry_code - 1
    else:
        offset = expiry_code
        
    target_month = trade_date.month + offset
    target_year = trade_date.year
    while target_month > 12:
        target_month -= 12
        target_year += 1
        
    return get_last_tuesday(target_year, target_month)

def construct_gfdl_ticker(symbol, expiry_date, strike, option_type_short):
    day_str = expiry_date.strftime("%d")
    month_str = expiry_date.strftime("%b").upper()
    year_str = expiry_date.strftime("%y")
    
    strike_val = int(float(strike)) if float(strike).is_integer() else float(strike)
    return f"{symbol}{day_str}{month_str}{year_str}{strike_val}{option_type_short}.NFO"

def scan_completed_dates():
    completed_dates = set()
    pattern = os.path.join(OUTPUT_BASE_DIR, "*", "*", "GFDLNFO_OPTIONS_*.csv")
    files = glob.glob(pattern)
    
    for f in files:
        basename = os.path.basename(f)
        match = re.search(r"GFDLNFO_OPTIONS_(\d{2})(\d{2})(\d{4})\.csv", basename)
        if match:
            day, month, year = match.groups()
            try:
                date_obj = datetime.date(int(year), int(month), int(day))
                completed_dates.add(date_obj)
            except ValueError:
                pass
    return completed_dates

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((requests.exceptions.RequestException, DhanAPIError)),
    reraise=True
)
def fetch_rolling_option_data_with_retry(session, url, headers, payload):
    res = session.post(url, headers=headers, json=payload, timeout=25)
    
    if res.status_code == 429:
        time.sleep(1.5)
        raise requests.exceptions.RequestException("Rate limit 429 hit")
        
    if res.status_code in (401, 403):
        raise InvalidTokenError("Unauthorized access. Token invalid or expired.")
        
    if res.status_code != 200:
        raise DhanAPIError(f"HTTP error {res.status_code}: {res.text[:200]}")
        
    res_json = res.json()
    status = str(res_json.get("status", "")).upper()
    
    if status == "FAILURE":
        remarks = res_json.get("remarks", {})
        error_msg = remarks.get("error_message", "Unknown API error")
        raise DhanAPIError(f"Dhan API returned FAILURE: {error_msg}")
        
    return res_json

def validate_daily_dataframe(df, date_str, filename):
    if df.empty:
        logger.error(f"Validation FAILED: DataFrame is empty for date {date_str}.")
        return False
        
    errors = []
    
    if not re.match(r"^GFDLNFO_OPTIONS_\d{8}\.csv$", filename):
        errors.append(f"Filename '{filename}' does not match expected pattern GFDLNFO_OPTIONS_DDMMYYYY.csv.")
        
    expected_cols = ["Ticker", "Date", "Time", "Open", "High", "Low", "Close", "Volume", "Open Interest"]
    if list(df.columns) != expected_cols:
        errors.append(f"Columns mismatch: expected {expected_cols}, got {list(df.columns)}")
        
    tickers = df['Ticker'].astype(str)
    has_ce = tickers.str.contains(r"CE\.NFO$").any()
    has_pe = tickers.str.contains(r"PE\.NFO$").any()
    if not has_ce:
        errors.append("No CE option contracts found.")
    if not has_pe:
        errors.append("No PE option contracts found.")
        
    dup_cols = ["Ticker", "Date", "Time"]
    dups = df.duplicated(subset=dup_cols).sum()
    if dups > 0:
        errors.append(f"Found {dups} duplicate rows based on Ticker+Date+Time.")
        
    if errors:
        logger.warning(f"Validation note for {filename}: {'; '.join(errors)}")
        return False
        
    logger.info(f"Validation PASSED for {filename}.")
    return True

def df_combo_to_gfdl(df_raw, expiry_flag, expiry_code, option_type):
    if df_raw.empty:
        return pd.DataFrame(columns=["Ticker", "Date", "Time", "Open", "High", "Low", "Close", "Volume", "Open Interest"])
        
    option_type_short = "CE" if option_type == "CALL" else "PE"
    
    ts_series = pd.to_datetime(df_raw['timestamp'], unit='s', utc=True).dt.tz_convert('Asia/Kolkata')
    trade_dates = ts_series.dt.date
    
    unique_dates = trade_dates.unique()
    expiry_map = {}
    for td in unique_dates:
        if expiry_flag == "WEEK":
            expiry_map[td] = get_weekly_expiry(td, expiry_code)
        else:
            expiry_map[td] = get_monthly_expiry(td, expiry_code)
            
    tickers = [
        construct_gfdl_ticker("NIFTY", expiry_map[td], strike, option_type_short)
        for td, strike in zip(trade_dates, df_raw['strike'])
    ]
    
    df_gfdl = pd.DataFrame({
        "Ticker": tickers,
        "Date": ts_series.dt.strftime("%d/%m/%Y"),
        "Time": ts_series.dt.strftime("%H:%M:00"),
        "Open": df_raw['open'].astype(float),
        "High": df_raw['high'].astype(float),
        "Low": df_raw['low'].astype(float),
        "Close": df_raw['close'].astype(float),
        "Volume": df_raw['volume'].astype(int),
        "Open Interest": df_raw['oi'].astype(int)
    })
    return df_gfdl

class DhanConsolidatedDailyDownloader:
    def __init__(self, client_id, access_token):
        self.client_id = client_id
        self.access_token = access_token
        self.base_url = BASE_URL
        
        self.headers = {
            "client-id": self.client_id,
            "access-token": self.access_token,
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.stats = {"total_days": 0, "completed_days": 0, "processed_combos": 0, "saved_files": 0, "failed_combos": 0}

    def fetch_single_combo(self, trade_date_str, next_date_str, expiry_flag, expiry_code, option_type, strike):
        url = f"{self.base_url}/charts/rollingoption"
        payload = {
            "exchangeSegment": "NSE_FNO",
            "interval": 1,
            "securityId": "13",
            "instrument": "OPTIDX",
            "expiryFlag": expiry_flag,
            "expiryCode": int(expiry_code),
            "strike": strike,
            "drvOptionType": option_type,
            "requiredData": ["open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot"],
            "fromDate": trade_date_str,
            "toDate": next_date_str
        }
        
        try:
            res_json = fetch_rolling_option_data_with_retry(self.session, url, self.headers, payload)
            data = res_json.get("data") or {}
            sub_key = "ce" if option_type == "CALL" else "pe"
            option_data = data.get(sub_key)
            
            if not option_data or not option_data.get("timestamp"):
                return None
                
            timestamps = option_data["timestamp"]
            df_block = pd.DataFrame({
                "timestamp": timestamps,
                "open": option_data.get("open", [0.0] * len(timestamps)),
                "high": option_data.get("high", [0.0] * len(timestamps)),
                "low": option_data.get("low", [0.0] * len(timestamps)),
                "close": option_data.get("close", [0.0] * len(timestamps)),
                "volume": option_data.get("volume", [0] * len(timestamps)),
                "oi": option_data.get("oi", [0] * len(timestamps)),
                "strike": option_data.get("strike", [0.0] * len(timestamps))
            })
            return df_combo_to_gfdl(df_block, expiry_flag, expiry_code, option_type)
            
        except InvalidTokenError as e:
            raise e
        except Exception as e:
            self.stats["failed_combos"] += 1
            return None

    def download_day(self, trade_date):
        trade_date_str = trade_date.strftime("%Y-%m-%d")
        next_date_str = (trade_date + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        
        strikes = ["ATM"]
        for i in range(1, 11):
            strikes.append(f"ATM+{i}")
            strikes.append(f"ATM-{i}")
            
        combos = []
        for expiry_code in [1, 2, 3]:
            for option_type in ["CALL", "PUT"]:
                for strike in strikes:
                    for expiry_flag in ["MONTH", "WEEK"]:
                        combos.append((expiry_flag, expiry_code, option_type, strike))
                        
        day_dfs = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_c = {
                executor.submit(self.fetch_single_combo, trade_date_str, next_date_str, flag, code, otype, strike): (flag, code, otype, strike)
                for flag, code, otype, strike in combos
            }
            
            for future in as_completed(future_to_c):
                try:
                    df = future.result()
                    if df is not None and not df.empty:
                        day_dfs.append(df)
                    self.stats["processed_combos"] += 1
                except InvalidTokenError:
                    raise
                except Exception:
                    pass

        if not day_dfs:
            return None

        # Consolidate day data
        df_day = pd.concat(day_dfs, ignore_index=True)
        # Drop duplicates on Ticker + Date + Time
        df_day = df_day.drop_duplicates(subset=["Ticker", "Date", "Time"], keep="first")
        
        # Sort chronologically by Ticker -> Time
        df_day = df_day.sort_values(by=['Ticker', 'Time']).reset_index(drop=True)
        return df_day

    def run(self):
        start_time = time.time()
        completed_dates = scan_completed_dates()
        logger.info(f"Detected {len(completed_dates)} existing completed trading days in: {OUTPUT_BASE_DIR}")
        
        from_dt = datetime.datetime.strptime(FROM_DATE, "%Y-%m-%d").date()
        to_dt = datetime.datetime.strptime(TO_DATE, "%Y-%m-%d").date()
        
        # Generate list of weekdays in range
        target_dates = []
        curr = from_dt
        while curr <= to_dt:
            if curr.weekday() < 5:  # Monday to Friday
                target_dates.append(curr)
            curr += datetime.timedelta(days=1)
            
        self.stats["total_days"] = len(target_dates)
        logger.info(f"Targeting {len(target_dates)} weekdays from {FROM_DATE} to {TO_DATE}")

        # Day-by-day processing loop
        for d_idx, trade_date in enumerate(target_dates, 1):
            if trade_date in completed_dates:
                logger.info(f"[{d_idx}/{len(target_dates)}] Skipping already completed date: {trade_date}")
                self.stats["completed_days"] += 1
                continue
                
            trade_date_str = trade_date.strftime("%Y-%m-%d")
            logger.info("-" * 65)
            logger.info(f"[{d_idx}/{len(target_dates)}] DOWNLOADING DATE: {trade_date_str} (252 combinations)")
            t_day_start = time.time()
            
            try:
                df_day = self.download_day(trade_date)
            except InvalidTokenError:
                logger.error("FATAL: Invalid Token. Aborting downloader.")
                self.print_summary(start_time)
                return
                
            elapsed_day = time.time() - t_day_start
            
            if df_day is None or df_day.empty:
                logger.info(f"No trading data returned for {trade_date_str} (possible NSE holiday).")
                continue
                
            # Target output path
            day_str = trade_date.strftime("%d")
            month_str = trade_date.strftime("%m")
            year_str = trade_date.strftime("%Y")
            full_month_name = trade_date.strftime("%B").lower()
            
            target_dir = os.path.join(OUTPUT_BASE_DIR, year_str, f"{full_month_name} {year_str} proper")
            os.makedirs(target_dir, exist_ok=True)
            
            filename = f"GFDLNFO_OPTIONS_{day_str}{month_str}{year_str}.csv"
            filepath = os.path.join(target_dir, filename)
            
            # Validate
            validate_daily_dataframe(df_day, trade_date.strftime("%d/%m/%Y"), filename)
            
            # Save file
            df_day.to_csv(filepath, index=False)
            logger.info(f"SUCCESS: Saved {filepath} | {len(df_day):,} rows in {elapsed_day:.1f}s")
            self.stats["saved_files"] += 1
            self.stats["completed_days"] += 1
            completed_dates.add(trade_date)
            
            # Polite pause between trading days
            time.sleep(1.0)

        self.print_summary(start_time)

    def print_summary(self, start_time):
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 55)
        print("DHAN CONSOLIDATED DAILY DOWNLOADER RUN SUMMARY")
        print("=" * 55)
        print(f"Target Weekdays    : {self.stats['total_days']}")
        print(f"Completed Days     : {self.stats['completed_days']}")
        print(f"Saved Daily Files  : {self.stats['saved_files']}")
        print(f"Processed Combos   : {self.stats['processed_combos']}")
        print(f"Failed Queries     : {self.stats['failed_combos']}")
        print(f"Elapsed Time       : {elapsed_time:.1f}s ({elapsed_time/60:.1f} mins)")
        print(f"Output Directory   : {OUTPUT_BASE_DIR}")
        print("=" * 55)

if __name__ == "__main__":
    downloader = DhanConsolidatedDailyDownloader(CLIENT_ID, ACCESS_TOKEN)
    downloader.run()
