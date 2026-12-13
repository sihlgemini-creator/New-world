"""Main entry point: full download or incremental update of NIFTY 15-min data."""

import logging
import sys
from datetime import date, timedelta

import pandas as pd

import config
import data_storage
import data_validator
import historical_downloader as hd
from dhan_client import DhanClient


def setup_logging() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def main() -> int:
    setup_logging()
    log = logging.getLogger("main")

    today = date.today()
    log.info("=" * 66)
    log.info("Dhan %s %s-min downloader | %s | %s -> %s",
             config.INSTRUMENT["name"], config.INTERVAL,
             config.INSTRUMENT["exchange_segment"], config.START_DATE, today)
    log.info("=" * 66)

    client = DhanClient(
        client_id=config.DHAN_CLIENT_ID,
        access_token=config.DHAN_ACCESS_TOKEN,
        max_retries=config.MAX_RETRIES,
        timeout=config.REQUEST_TIMEOUT,
        request_delay=config.REQUEST_DELAY_SECONDS,
    )

    existing = data_storage.load_existing(config.CSV_PATH, config.PARQUET_PATH)

    # Incremental: refetch a small overlap to pick up revised candles.
    incremental = not existing.empty
    if incremental:
        last_ts = existing["timestamp"].max()
        start = max((last_ts - timedelta(
            days=config.OVERLAP_TRADING_DAYS * 2 + 2)).date(), config.START_DATE)
        log.info("Existing data up to %s — incremental fetch from %s "
                 "(overlap: last %d trading days)",
                 last_ts, start, config.OVERLAP_TRADING_DAYS)
    else:
        start = config.START_DATE

    result = hd.fetch_range(client, start, today)
    fresh = hd.drop_future_candles(result.frame)

    merged = hd.merge_frames(existing, fresh)
    data_storage.save(merged, config.CSV_PATH, config.PARQUET_PATH)

    # Validation on the final stored dataset
    report = data_validator.validate(merged)
    succeeded = [f"{c.from_date} -> {c.to_date} ({c.candles} candles)"
                 for c in result.succeeded]
    failed = [f"{c.from_date} -> {c.to_date}: {c.error}" for c in result.failed]
    data_validator.write_report(
        report, config.REPORT_PATH, succeeded, failed,
        failed_api_requests=client.stats["failed_requests"],
        incremental=incremental)

    # Console summary
    print("\n" + "=" * 66)
    print(f"TOTAL CANDLES: {len(merged)}")
    print(f"RANGE: {report.get('first_candle')}  ->  {report.get('last_candle')}")
    print(f"TRADING DAYS: {report.get('trading_days')}")
    print(f"FAILED DATE RANGES: {len(failed)}")
    print(f"API STATS: {client.stats}")
    print("\nFIRST 10 RECORDS")
    print(merged.head(10).to_string(index=False))
    print("\nLAST 10 RECORDS")
    print(merged.tail(10).to_string(index=False))
    print("=" * 66)

    if failed:
        print("\nWARNING: some date ranges could not be downloaded — see report.")
        return 2
    print(f"\nValidation report: {config.REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
