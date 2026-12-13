# Dhan NIFTY 15-Minute OHLC Downloader

Downloads historical 15-minute OHLCV candles for NIFTY 50 (IDX_I segment)
from the official Dhan API (`POST /v2/charts/intraday`), starting
2026-01-01 up to the latest available trading date, with incremental
updates and full data validation.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in this directory:

```
DHAN_CLIENT_ID=your_client_id
DHAN_ACCESS_TOKEN=your_access_token
```

## Run

```bash
python main.py
```

- First run downloads the full range (2026-01-01 → today) in chunks of at
  most 89 days (the API limit is 90 days per request), at ~1 request/second.
- Later runs are incremental: the script reads the stored file, refetches
  only the last ~2 trading days (to absorb revised candles) plus new data,
  merges and deduplicates.

## Output

- `data/dhan_nifty_15min_ohlc_2026.csv`
- `data/dhan_nifty_15min_ohlc_2026.parquet`
- `reports/data_validation_report.txt` — candle counts, date ranges,
  duplicates, OHLC integrity, missing candles during NSE market hours
  (09:15–15:30 IST), holiday analysis, failed requests.
- `reports/downloader.log` — progress, retries, errors.

## Configuration

All settings live in `config.py`: instrument (securityId 13, IDX_I, INDEX),
interval, start date, chunk size, overlap, market hours, and the NSE 2026
holiday list. To download a different instrument, change the `INSTRUMENT`
dict using the security ID from the Dhan security master.

## Notes

- Timestamps are stored as naive Asia/Kolkata wall-clock datetimes.
- The API returns no candles for weekends/holidays; nothing is fabricated
  or interpolated — gaps are reported, never filled.
- Failed date ranges are retried with exponential backoff and are never
  silently skipped: they are listed in the validation report and the script
  exits with code 2.
