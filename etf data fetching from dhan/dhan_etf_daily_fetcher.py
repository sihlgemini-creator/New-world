#!/usr/bin/env python3
"""
Fetch daily OHLCV data for Indian ETFs from the Dhan API.

Workflow:
    1. Reads target symbols from etf_symbols.txt (one per line).
    2. Loads the security-id map produced by build_security_map.py.
    3. Fetches daily candles for each mapped symbol via Dhan's
       POST /v2/charts/historical endpoint.
    4. Saves one CSV and one parquet file per symbol.
    5. Builds a combined panel of Close prices.
    6. Tracks progress in dhan_daily_progress.json.

Credentials:
    Set environment variables before running:
        export DHAN_CLIENT_ID="your_client_id"
        export DHAN_ACCESS_TOKEN="your_access_token"
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

API_URL = "https://api.dhan.co/v2/charts/historical"
DEFAULT_FROM_DATE = "2021-01-01"
DEFAULT_TO_DATE = "2026-08-13"

OUTPUT_DIR = Path("./dhan_etf_daily_data")
PROGRESS_FILE = OUTPUT_DIR / "dhan_daily_progress.json"
LOG_FILE = OUTPUT_DIR / "dhan_daily_fetch.log"
SECURITY_MAP_FILE = OUTPUT_DIR / "dhan_etf_security_map.json"
SYMBOLS_FILE = Path("etf_symbols.txt")

MIN_DELAY = 0.4
MAX_DELAY = 0.5
MAX_RETRIES = 3


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_symbols(path: Path) -> list[str]:
    if not path.exists():
        logging.error("Symbols file not found: %s", path.resolve())
        sys.exit(1)
    lines = path.read_text(encoding="utf-8").splitlines()
    symbols = [line.strip() for line in lines if line.strip()]
    return list(dict.fromkeys(symbols))  # preserve order, drop duplicates


def load_security_map(path: Path) -> dict[str, dict]:
    if not path.exists():
        logging.error(
            "Security map not found: %s. Run build_security_map.py first.", path.resolve()
        )
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Security map JSON must be an object")
    return data


def load_progress(path: Path) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("done", [])
                data.setdefault("failed", [])
                data.setdefault("skipped", [])
                return data
        except json.JSONDecodeError:
            logging.warning("Progress file corrupt; starting fresh")
    return {"done": [], "failed": [], "skipped": []}


def save_progress(path: Path, progress: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def seed_progress_from_files(progress: dict, security_map: dict, out_dir: Path) -> dict:
    """Mark symbols as done if their parquet file already exists."""
    for symbol in security_map:
        parquet = out_dir / f"{symbol}_daily.parquet"
        if parquet.exists() and symbol not in progress["done"]:
            progress["done"].append(symbol)
    progress["done"] = list(dict.fromkeys(progress["done"]))
    return progress


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def sleep_between_calls() -> None:
    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))


def fetch_historical_data(
    session: requests.Session,
    client_id: str,
    access_token: str,
    security_id: str,
    symbol: str,
    from_date: date,
    to_date: date,
) -> Optional[pd.DataFrame]:
    """
    Fetch daily historical data for a single security.
    Dhan's toDate is non-inclusive, so request one extra day.
    """
    api_to_date = to_date + timedelta(days=1)
    payload = {
        "securityId": security_id,
        "exchangeSegment": "NSE_EQ",
        "instrument": "EQUITY",
        "expiryCode": 0,
        "oi": False,
        "fromDate": from_date.strftime("%Y-%m-%d"),
        "toDate": api_to_date.strftime("%Y-%m-%d"),
    }

    headers = {
        "Content-Type": "application/json",
        "client-id": client_id,
        "access-token": access_token,
    }

    last_exception: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.post(
                API_URL, headers=headers, json=payload, timeout=60
            )
            if response.status_code == 200:
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError(f"Unexpected response type: {type(data)}")
                if "open" not in data:
                    # Sometimes Dhan returns an error object with a message key.
                    msg = data.get("message", data)
                    raise ValueError(f"API response missing OHLC data: {msg}")
                return response_to_dataframe(data, from_date, to_date)
            elif response.status_code == 429:
                logging.warning(
                    "Rate limited for %s (attempt %d/%d)", symbol, attempt, MAX_RETRIES
                )
                time.sleep(2 ** attempt)
            else:
                raise ValueError(
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )
        except Exception as exc:
            last_exception = exc
            logging.warning(
                "Attempt %d/%d failed for %s: %s",
                attempt,
                MAX_RETRIES,
                symbol,
                exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

    logging.error(
        "Failed to fetch data for %s after %d attempts: %s",
        symbol,
        MAX_RETRIES,
        last_exception,
    )
    return None


def response_to_dataframe(
    data: dict, from_date: date, to_date: date
) -> pd.DataFrame:
    """Convert Dhan's parallel-array response into a tidy DataFrame."""
    df = pd.DataFrame(
        {
            "open": data.get("open", []),
            "high": data.get("high", []),
            "low": data.get("low", []),
            "close": data.get("close", []),
            "volume": data.get("volume", []),
            "timestamp": data.get("timestamp", []),
        }
    )

    if df.empty:
        return df

    # Convert epoch seconds to date in Asia/Kolkata, then drop to a plain date.
    df["date"] = (
        pd.to_datetime(df["timestamp"], unit="s", utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.floor("D")
        .dt.date
    )

    # Dhan's toDate is exclusive, but clamp to the requested range just in case.
    df = df[(df["date"] >= from_date) & (df["date"] <= to_date)].copy()
    df = df.drop_duplicates(subset=["date"], keep="first")
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "open", "high", "low", "close", "volume", "timestamp"]]


def save_symbol_data(df: pd.DataFrame, symbol: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{symbol}_daily.csv"
    parquet_path = out_dir / f"{symbol}_daily.parquet"

    df_out = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df_out.to_csv(csv_path, index=False)
    df_out.to_parquet(parquet_path, index=False, engine="pyarrow")


def validate_symbol_data(
    df: pd.DataFrame, symbol: str, from_date: date, to_date: date
) -> dict:
    """Return a validation summary for one symbol."""
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    # Business-day coverage check (holidays are expected to be missing).
    expected = pd.bdate_range(start=from_date, end=to_date)
    actual = pd.DatetimeIndex(df["date"]).normalize().unique()
    missing = expected.difference(actual)

    result = {
        "symbol": symbol,
        "rows": len(df),
        "min_date": min_date.isoformat(),
        "max_date": max_date.isoformat(),
        "missing_business_days": len(missing),
        "missing_dates_sample": [d.strftime("%Y-%m-%d") for d in missing[:10]],
    }

    if min_date > from_date:
        logging.warning("%s: data starts after requested range (%s)", symbol, min_date)
    if max_date < to_date:
        logging.warning("%s: data ends before requested range (%s)", symbol, max_date)
    if len(missing) > 0:
        logging.info(
            "%s: %d missing business days in requested range",
            symbol,
            len(missing),
        )

    return result


def build_panel(done_symbols: list[str], out_dir: Path) -> pd.DataFrame:
    """Merge Close prices from all successfully fetched symbols."""
    logging.info("Building combined panel from %d symbols", len(done_symbols))
    panel: Optional[pd.DataFrame] = None

    for symbol in done_symbols:
        parquet_path = out_dir / f"{symbol}_daily.parquet"
        if not parquet_path.exists():
            continue
        try:
            df = pd.read_parquet(parquet_path)
            df = df[["date", "close"]].copy()
            df = df.rename(columns={"close": symbol})
            if panel is None:
                panel = df
            else:
                panel = panel.merge(df, on="date", how="outer")
        except Exception as exc:
            logging.error("Could not read %s for panel: %s", symbol, exc)

    if panel is None or panel.empty:
        logging.warning("No data available for combined panel")
        return pd.DataFrame(columns=["date"])

    panel = panel.sort_values("date").reset_index(drop=True)
    panel_path = out_dir / "etf_daily_panel.parquet"
    panel.to_parquet(panel_path, index=False, engine="pyarrow")
    logging.info("Saved combined panel: %s", panel_path)
    return panel


def main():
    parser = argparse.ArgumentParser(
        description="Fetch daily ETF OHLCV data from Dhan API."
    )
    parser.add_argument(
        "--symbols-file",
        default=str(SYMBOLS_FILE),
        help="Path to file with one symbol per line",
    )
    parser.add_argument(
        "--from-date",
        default=DEFAULT_FROM_DATE,
        help="Start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to-date",
        default=DEFAULT_TO_DATE,
        help="End date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for output files",
    )
    parser.add_argument(
        "--progress-file",
        default=str(PROGRESS_FILE),
        help="Progress tracking JSON file",
    )
    parser.add_argument(
        "--log-file",
        default=str(LOG_FILE),
        help="Log file path",
    )
    parser.add_argument(
        "--no-panel",
        action="store_true",
        help="Skip building the combined panel at the end",
    )
    args = parser.parse_args()

    # Allow credentials in a .env file (KEY=VALUE pairs) for convenience.
    load_dotenv(Path(".env"))

    output_dir = Path(args.output_dir)
    progress_file = Path(args.progress_file)
    setup_logging(Path(args.log_file))

    client_id = os.environ.get("DHAN_CLIENT_ID")
    access_token = os.environ.get("DHAN_ACCESS_TOKEN")
    if not client_id or not access_token:
        logging.error(
            "DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN environment variables are required."
        )
        sys.exit(1)

    from_date = parse_date(args.from_date)
    to_date = parse_date(args.to_date)
    if from_date > to_date:
        logging.error("from_date must be <= to_date")
        sys.exit(1)

    symbols = load_symbols(Path(args.symbols_file))
    security_map_file = output_dir / "dhan_etf_security_map.json"
    security_map = load_security_map(security_map_file)
    progress = load_progress(progress_file)
    progress = seed_progress_from_files(progress, security_map, output_dir)
    save_progress(progress_file, progress)

    logging.info("=" * 60)
    logging.info("Dhan ETF daily fetcher starting")
    logging.info("Symbols requested: %d | Mapped: %d", len(symbols), len(security_map))
    logging.info("Date range: %s to %s", from_date, to_date)
    logging.info("Output directory: %s", output_dir.resolve())
    logging.info("Already done: %d", len(progress["done"]))
    logging.info("=" * 60)

    session = requests.Session()
    validation_reports: list[dict] = []

    for idx, symbol in enumerate(symbols, start=1):
        if symbol in progress["done"]:
            logging.info("[%d/%d] %s already fetched; skipping", idx, len(symbols), symbol)
            continue

        if symbol not in security_map:
            logging.warning(
                "[%d/%d] %s not in security map; skipping", idx, len(symbols), symbol
            )
            if symbol not in progress["skipped"]:
                progress["skipped"].append(symbol)
            continue

        logging.info("[%d/%d] Fetching %s", idx, len(symbols), symbol)
        security_id = security_map[symbol]["id"]
        df = fetch_historical_data(
            session, client_id, access_token, security_id, symbol, from_date, to_date
        )

        if df is None or df.empty:
            logging.error("[%d/%d] %s returned empty data", idx, len(symbols), symbol)
            if symbol not in progress["failed"]:
                progress["failed"].append(symbol)
            save_progress(progress_file, progress)
            sleep_between_calls()
            continue

        save_symbol_data(df, symbol, output_dir)
        report = validate_symbol_data(df, symbol, from_date, to_date)
        validation_reports.append(report)

        if symbol not in progress["done"]:
            progress["done"].append(symbol)
        if symbol in progress["failed"]:
            progress["failed"].remove(symbol)
        save_progress(progress_file, progress)

        sleep_between_calls()

    # Save validation summary
    summary_path = output_dir / "validation_summary.json"
    summary_path.write_text(
        json.dumps(validation_reports, indent=2, default=str), encoding="utf-8"
    )
    logging.info("Saved validation summary to %s", summary_path)

    # Build combined panel
    if not args.no_panel:
        panel = build_panel(progress["done"], output_dir)
        logging.info("Combined panel shape: %s", panel.shape)

    # Final summary
    logging.info("=" * 60)
    logging.info("Fetch run complete")
    logging.info("Done: %d | Failed: %d | Skipped: %d", len(progress["done"]), len(progress["failed"]), len(progress["skipped"]))
    logging.info("=" * 60)

    print(f"\nDone: {len(progress['done'])} symbols")
    print(f"Failed: {len(progress['failed'])} symbols")
    print(f"Skipped (not mapped): {len(progress['skipped'])} symbols")
    if progress["failed"]:
        print("Failed symbols:", ", ".join(progress["failed"]))


if __name__ == "__main__":
    main()
