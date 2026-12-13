"""
Update ETF Daily & 5-Min Data from Dhan API and Run Weekly SMA30 Backtests.
Symbols:
  Index Basket   : NIFTYBEES, MID150BEES, JUNIORBEES, GOLDBEES, SILVERBEES
  Sectoral Basket: AUTOBEES, PHARMABEES, INFRABEES, PSUBNKBEES, MODEFENCE, GROWWMETAL
"""

import os
import sys
import time
import json
import logging
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("etf_updater")

CLIENT_ID = "1105863843"
ACCESS_TOKEN = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzUxMiJ9.eyJ1c2VyUmVnaW9uIjoiUjEiLCJpc3MiOiJkaGFuIiwicGFydG5lcklkIjoiIiwiZXhwIjoxNzk0OTcyNDAyLCJpYXQiOjE3OTQ4ODYwMDIsInRva2VuQ29uc3VtZXJUeXBlIjoiU0VMRiIsIndlYmhvb2tVcmwiOiIiLCJkaGFuQ2xpZW50SWQiOiIxMTA1ODYzODQzIn0.nOWt10QzUqNqZM7F9TfugsOOeoC60ztTbtr87ppGdbAFExoiVFIBnpj7PRvi3ODXWP5kiH4H4GF12P0SRC_QHw"

HEADERS = {
    "client-id": CLIENT_ID,
    "access-token": ACCESS_TOKEN,
    "Content-Type": "application/json",
    "Accept": "application/json"
}

DAILY_DATA_DIR = Path("dhan_etf_daily_data")
ETF_5M_DIR = Path("ETF_5M_EXCEL")
DAILY_DATA_DIR.mkdir(parents=True, exist_ok=True)
ETF_5M_DIR.mkdir(parents=True, exist_ok=True)

SECURITY_MAP_FILE = DAILY_DATA_DIR / "dhan_etf_security_map.json"
with open(SECURITY_MAP_FILE, "r") as f:
    SECURITY_MAP = json.load(f)

ETF_SYMBOLS = [
    # Index Basket
    "NIFTYBEES", "MID150BEES", "JUNIORBEES", "GOLDBEES", "SILVERBEES",
    # Sectoral Basket
    "AUTOBEES", "PHARMABEES", "INFRABEES", "PSUBNKBEES", "MODEFENCE", "GROWWMETAL"
]

TODAY_STR = date.today().strftime("%Y-%m-%d")

def fetch_daily_from_dhan(sym, sec_id, from_date="2026-08-01", to_date=TODAY_STR):
    url = "https://api.dhan.co/v2/charts/historical"
    payload = {
        "securityId": str(sec_id),
        "exchangeSegment": "NSE_EQ",
        "instrument": "EQUITY",
        "expiryCode": 0,
        "fromDate": from_date,
        "toDate": to_date
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=HEADERS, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "open" in data and len(data["open"]) > 0:
                    raw_ts = data["timestamp"]
                    unit = "ms" if max(raw_ts) > 1e12 else "s"
                    dates = pd.to_datetime(raw_ts, unit=unit, utc=True).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
                    df = pd.DataFrame({
                        "date": dates,
                        "open": pd.Series(data["open"], dtype="float64"),
                        "high": pd.Series(data["high"], dtype="float64"),
                        "low": pd.Series(data["low"], dtype="float64"),
                        "close": pd.Series(data["close"], dtype="float64"),
                        "volume": pd.Series(data.get("volume", [0]*len(dates)), dtype="float64").fillna(0)
                    })
                    return df
            time.sleep(1 + attempt)
        except Exception as e:
            log.warning(f"Error fetching daily {sym}: {e}")
            time.sleep(1 + attempt)
    return pd.DataFrame()

def fetch_5m_from_dhan(sym, sec_id, from_date="2026-08-25", to_date=TODAY_STR):
    url = "https://api.dhan.co/v2/charts/intraday"
    payload = {
        "securityId": str(sec_id),
        "exchangeSegment": "NSE_EQ",
        "instrument": "EQUITY",
        "interval": "5",
        "oi": False,
        "fromDate": from_date,
        "toDate": to_date
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=HEADERS, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "open" in data and len(data["open"]) > 0:
                    raw_ts = data["timestamp"]
                    unit = "ms" if max(raw_ts) > 1e12 else "s"
                    ts = pd.to_datetime(raw_ts, unit=unit, utc=True).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")
                    df = pd.DataFrame({
                        "timestamp": ts,
                        "open": pd.Series(data["open"], dtype="float64"),
                        "high": pd.Series(data["high"], dtype="float64"),
                        "low": pd.Series(data["low"], dtype="float64"),
                        "close": pd.Series(data["close"], dtype="float64"),
                        "volume": pd.Series(data.get("volume", [0]*len(ts)), dtype="float64").fillna(0)
                    })
                    return df
            time.sleep(1 + attempt)
        except Exception as e:
            log.warning(f"Error fetching 5m {sym}: {e}")
            time.sleep(1 + attempt)
    return pd.DataFrame()

def update_all_etfs():
    log.info("=" * 70)
    log.info("STEP 1: FETCHING & UPDATING ETF DATA FROM DHAN API")
    log.info("=" * 70)

    for sym in ETF_SYMBOLS:
        sec_info = SECURITY_MAP.get(sym)
        if not sec_info:
            log.error(f"Security info not found for {sym}")
            continue
        sec_id = sec_info["id"]

        # 1. Update Daily Data
        daily_pq = DAILY_DATA_DIR / f"{sym}_daily.parquet"
        daily_csv = DAILY_DATA_DIR / f"{sym}_daily.csv"
        existing_daily = pd.DataFrame()
        if daily_pq.exists():
            existing_daily = pd.read_parquet(daily_pq)
        elif daily_csv.exists():
            existing_daily = pd.read_csv(daily_csv)

        new_daily = fetch_daily_from_dhan(sym, sec_id, from_date="2026-08-01", to_date=TODAY_STR)
        if not new_daily.empty:
            if not existing_daily.empty:
                merged_daily = pd.concat([existing_daily, new_daily], ignore_index=True)
                merged_daily["date"] = pd.to_datetime(merged_daily["date"]).dt.strftime("%Y-%m-%d")
                merged_daily = merged_daily.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            else:
                merged_daily = new_daily
            
            merged_daily.to_parquet(daily_pq, index=False)
            merged_daily.to_csv(daily_csv, index=False)
            log.info(f"[DAILY] {sym:<12} updated -> total {len(merged_daily)} rows (latest: {merged_daily['date'].iloc[-1]})")
        else:
            log.warning(f"[DAILY] {sym:<12} no new rows returned")

        time.sleep(0.4)

        # 2. Update 5M Data
        csv_5m = ETF_5M_DIR / f"{sym}.csv"
        existing_5m = pd.DataFrame()
        if csv_5m.exists():
            existing_5m = pd.read_csv(csv_5m)

        new_5m = fetch_5m_from_dhan(sym, sec_id, from_date="2026-08-25", to_date=TODAY_STR)
        if not new_5m.empty:
            if not existing_5m.empty:
                merged_5m = pd.concat([existing_5m, new_5m], ignore_index=True)
                merged_5m = merged_5m.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            else:
                merged_5m = new_5m
            
            merged_5m.to_csv(csv_5m, index=False)
            log.info(f"[ 5-MIN] {sym:<12} updated -> total {len(merged_5m)} rows (latest: {merged_5m['timestamp'].iloc[-1]})")
        else:
            log.warning(f"[ 5-MIN] {sym:<12} no new 5m rows returned")

        time.sleep(0.4)

    log.info("Data update completed for all 11 ETFs.")

def run_backtests():
    log.info("\n" + "=" * 70)
    log.info("STEP 2: RUNNING BACKTEST ENGINES FOR REMAINING MONTHS")
    log.info("=" * 70)

    python_exe = sys.executable

    # 1. Run Index 50pct Engine
    log.info("--> Running: sma etf index 50pct engine.py")
    subprocess.run([python_exe, "sma etf index 50pct engine.py"], check=True)

    # 2. Run Sectoral Engine
    log.info("--> Running: sma etf sectoral engine.py")
    subprocess.run([python_exe, "sma etf sectoral engine.py"], check=True)

    # 3. Run Split Baskets 2x Volume Surge
    log.info("--> Running: generate_split_baskets_2x_volume_surge.py")
    subprocess.run([python_exe, "generate_split_baskets_2x_volume_surge.py"], check=True)

    # 4. Run Lossguard Engine
    log.info("--> Running: sma etf index 50pct lossguard engine.py")
    subprocess.run([python_exe, "sma etf index 50pct lossguard engine.py"], check=True)

    # 5. Sync output files to "weekly sma 30 testing" & "weekly_sma_30_testing"
    dir_with_space = Path("weekly sma 30 testing")
    dir_with_underscore = Path("weekly_sma_30_testing")
    dir_with_space.mkdir(parents=True, exist_ok=True)
    dir_with_underscore.mkdir(parents=True, exist_ok=True)

    src_results = Path("sma_etf_scan_results")
    if src_results.exists():
        for f in src_results.glob("*.*"):
            dest1 = dir_with_space / f.name
            dest2 = dir_with_underscore / f.name
            dest1.write_bytes(f.read_bytes())
            dest2.write_bytes(f.read_bytes())
        log.info(f"Mirrored results to both '{dir_with_space}' and '{dir_with_underscore}'")

    log.info("=" * 70)
    log.info("ALL BACKTESTS COMPLETED SUCCESSFULLY.")
    log.info("=" * 70)

if __name__ == "__main__":
    update_all_etfs()
    run_backtests()
