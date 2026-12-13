"""
Download historical NIFTY 50 5-minute OHLCV data from Dhan API.
Range: 2025-10-01 till date.
Logs are streamed to terminal and saved to file.
"""

import os
import sys
import time
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd
import requests

OUTPUT_DIR = Path("nifty_5min_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_FILE = OUTPUT_DIR / "nifty_5min_ohlc_2025_till_date.csv"
PARQUET_FILE = OUTPUT_DIR / "nifty_5min_ohlc_2025_till_date.parquet"
LOG_FILE = OUTPUT_DIR / "execution.log"

# Set up logging to both console and file
logger = logging.getLogger("dhan_5min")
logger.setLevel(logging.INFO)
logger.handlers.clear()

fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

c_handler = logging.StreamHandler(sys.stdout)
c_handler.setFormatter(fmt)
logger.addHandler(c_handler)

f_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
f_handler.setFormatter(fmt)
logger.addHandler(f_handler)

def load_dotenv():
    for env_path in [Path(".env"), Path("dhan_15min_downloader/.env")]:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip().lstrip("\ufeff"), v.strip().strip('"').strip("'"))

load_dotenv()

DHAN_CLIENT_ID = os.environ.get("DHAN_CLIENT_ID", "")
DHAN_ACCESS_TOKEN = os.environ.get("DHAN_ACCESS_TOKEN", "")

BASE_URL = "https://api.dhan.co/v2"
SECURITY_ID = "13"           # NIFTY 50
EXCHANGE_SEGMENT = "IDX_I"   # Index segment
INSTRUMENT = "INDEX"
INTERVAL = "5"               # 5-minute
START_DATE = date(2025, 10, 1)
END_DATE = date.today()
CHUNK_DAYS = 85
REQUEST_DELAY = 1.0

def get_session():
    if not DHAN_CLIENT_ID or not DHAN_ACCESS_TOKEN:
        raise ValueError("DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN must be set in .env")
    session = requests.Session()
    session.headers.update({
        "Content-Type": "application/json",
        "Accept": "application/json",
        "client-id": DHAN_CLIENT_ID,
        "access-token": DHAN_ACCESS_TOKEN,
    })
    return session

def generate_chunks(start: date, end: date, chunk_days: int = CHUNK_DAYS):
    chunks = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks

def fetch_chunk(session, chunk_start: date, chunk_end: date, max_retries: int = 5):
    url = f"{BASE_URL}/charts/intraday"
    payload = {
        "securityId": SECURITY_ID,
        "exchangeSegment": EXCHANGE_SEGMENT,
        "instrument": INSTRUMENT,
        "interval": INTERVAL,
        "oi": False,
        "fromDate": chunk_start.strftime("%Y-%m-%d"),
        "toDate": (chunk_end + timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("  >> POST %s | fromDate=%s toDate=%s (Attempt %d/%d)",
                        url, payload["fromDate"], payload["toDate"], attempt, max_retries)
            resp = session.post(url, json=payload, timeout=90)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "open" in data:
                    return data
                raise ValueError(f"Invalid response format: {str(data)[:200]}")
            elif resp.status_code == 429 or resp.status_code >= 500:
                wait_sec = 2 ** attempt
                logger.warning("  Rate-limited / Server status %s: Retrying in %ds...", resp.status_code, wait_sec)
                time.sleep(wait_sec)
            else:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except Exception as e:
            if attempt == max_retries:
                raise e
            wait_sec = 2 ** attempt
            logger.warning("  Network error '%s': Retrying in %ds...", e, wait_sec)
            time.sleep(wait_sec)
    raise RuntimeError("Max retries exceeded")

def decode_chunk(data: dict) -> pd.DataFrame:
    n = len(data.get("timestamp", []))
    if n == 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    
    raw = pd.Series(data["timestamp"], dtype="int64")
    unit = "ms" if raw.abs().max() > 10**12 else "s"
    
    as_ist = pd.to_datetime(raw, unit=unit, utc=True).dt.tz_convert("Asia/Kolkata")
    as_naive = pd.to_datetime(raw, unit=unit)
    
    def open_score(ts):
        per_day_first = ts.groupby(ts.dt.date).min()
        return (per_day_first.dt.strftime("%H:%M") == "09:15").mean()
    
    if open_score(as_naive) > open_score(as_ist):
        ts_clean = as_naive
    else:
        ts_clean = as_ist.dt.tz_localize(None)

    df = pd.DataFrame({
        "timestamp": ts_clean,
        "open": pd.to_numeric(pd.Series(data["open"]), errors="coerce"),
        "high": pd.to_numeric(pd.Series(data["high"]), errors="coerce"),
        "low": pd.to_numeric(pd.Series(data["low"]), errors="coerce"),
        "close": pd.to_numeric(pd.Series(data["close"]), errors="coerce"),
        "volume": pd.to_numeric(pd.Series(data.get("volume", [0] * n)), errors="coerce").fillna(0).astype("int64"),
    })
    return df

def run_download():
    logger.info("=" * 70)
    logger.info("DHAN HISTORICAL 5-MIN DATA FETCHER")
    logger.info("=" * 70)
    logger.info("Instrument        : NIFTY 50 (ID: %s, %s, %s)", SECURITY_ID, EXCHANGE_SEGMENT, INSTRUMENT)
    logger.info("Interval          : %s-minute", INTERVAL)
    logger.info("Date Range        : %s to %s", START_DATE, END_DATE)
    logger.info("Output CSV        : %s", CSV_FILE.resolve())
    logger.info("Output Log        : %s", LOG_FILE.resolve())
    logger.info("-" * 70)

    session = get_session()
    chunks = generate_chunks(START_DATE, END_DATE, CHUNK_DAYS)
    logger.info("Total Chunks Planned: %d", len(chunks))

    frames = []
    for idx, (c_start, c_end) in enumerate(chunks, 1):
        logger.info("[Chunk %d/%d] Fetching date range: %s -> %s", idx, len(chunks), c_start, c_end)
        t_start = time.time()
        data = fetch_chunk(session, c_start, c_end)
        df_chunk = decode_chunk(data)
        elapsed = time.time() - t_start
        logger.info("[Chunk %d/%d] Received %d candles in %.2fs", idx, len(chunks), len(df_chunk), elapsed)
        if not df_chunk.empty:
            frames.append(df_chunk)
        if idx < len(chunks):
            time.sleep(REQUEST_DELAY)

    if not frames:
        logger.error("No data fetched from API.")
        return None

    logger.info("-" * 70)
    logger.info("Processing, validating and filtering dataset...")
    merged = pd.concat(frames, ignore_index=True)
    initial_count = len(merged)
    merged = merged.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    dedup_count = len(merged)
    logger.info("Deduplication: %d raw -> %d unique candles (%d duplicates dropped)",
                initial_count, dedup_count, initial_count - dedup_count)

    # Filter normal NSE market hours (09:15 - 15:25)
    merged["time_str"] = merged["timestamp"].dt.strftime("%H:%M")
    merged = merged[(merged["time_str"] >= "09:15") & (merged["time_str"] <= "15:25")].copy()
    merged.drop(columns=["time_str"], inplace=True)
    merged.reset_index(drop=True, inplace=True)
    logger.info("Market session filter (09:15-15:25 IST): %d candles retained", len(merged))

    # Format timestamp
    merged["timestamp"] = merged["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Save CSV and Parquet
    merged.to_csv(CSV_FILE, index=False)
    merged.to_parquet(PARQUET_FILE, index=False)
    logger.info("Saved CSV dataset to: %s", CSV_FILE.resolve())
    logger.info("Saved Parquet dataset to: %s", PARQUET_FILE.resolve())

    # Summary
    logger.info("=" * 70)
    logger.info("EXECUTION SUMMARY")
    logger.info("=" * 70)
    logger.info("Total 5-min Candles : %s", f"{len(merged):,}")
    logger.info("First Candle Time   : %s", merged['timestamp'].min())
    logger.info("Last Candle Time    : %s", merged['timestamp'].max())
    logger.info("Trading Days        : %d days", merged['timestamp'].str.slice(0, 10).nunique())
    logger.info("Non-Zero Volume     : %s candles", f"{(merged['volume'] > 0).sum():,}")
    logger.info("=" * 70)
    logger.info("PROCESS COMPLETED SUCCESSFULLY.")
    return merged

if __name__ == "__main__":
    df = run_download()
