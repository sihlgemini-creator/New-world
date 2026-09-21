# Nifty 500 Data Engine: Decoupled Fetcher & Converter

This is a production-quality, high-performance decoupled data engine designed to fetch 5-minute stock data from Yahoo Finance via `yfinance`, maintain it as a single source of truth (Master Data), and resample it to stock-specific designated timeframes.

The architecture is split into two independent scripts:
1.  **Fetcher (`fetcher.py`)**: Fetches 5-minute data from Yahoo Finance and updates the `market_data/master_5m/` parquet files.
2.  **Converter (`converter.py`)**: Reads the master parquet files and resamples them strictly according to their designated timeframe loaded from `designated tf stocks.xlsx`.

---

## 1. Timeframe Designation Mapping (`designated tf stocks.xlsx`)

The converter reads `designated tf stocks.xlsx` from the root workspace directory at startup. 
*   It looks up the mapped `Timeframe` for each stock (e.g. `360ONE` $\rightarrow$ `3h`, `AARTIIND` $\rightarrow$ `3h`, `ABB` $\rightarrow$ `2h`).
*   Each stock is **only** converted to its designated timeframe folder.
*   Stocks that do not have a timeframe mapped in the Excel file are skipped entirely by the converter.

---

## 2. Folder Structure

The engine automatically constructs and manages the following folders inside the `market_data/` directory:

```text
market_data/
│
├── master_5m/            # 5-minute Master Data (Single Source of Truth)
│   ├── RELIANCE.parquet
│   └── ... other stocks
│
├── 30m/ | 40m/ | 45m/ | 1h/ | 75m/ | 90m/ | 105m/ | 150m/ | 2h/ | 3h/ | 4h/
│   ├── RELIANCE.parquet  # Exists strictly in the stock's designated timeframe folder
│   └── ... other stocks
│
├── reports/
│   ├── freshness_report.csv  # Sizes and latest timestamps of master files
│   ├── failed_symbols.csv     # Fetching and conversion failure log
│   └── conversion_report.csv  # Timeframe row counts per symbol
│
├── logs/                 # Engine logs
│
└── state/
    └── engine_state.json # Execution state (e.g. backfill completion)
```

---

## 3. Running the Fetcher (`fetcher.py`)

The fetcher downloads raw 5-minute data using highly optimized parallel multi-ticker batching.

### A. Initial Backfill (Run First)
Downloads up to 60 days of historical 5-minute data to bootstrap the database:
```bash
python fetcher.py --mode backfill
```

### B. Continuous Live Mode
Runs a continuous loop targeting scheduled 5-minute candle closes (`09:20:02`, `09:25:02`, ...):
```bash
python fetcher.py --mode live
```

### C. Specific Stocks Only
Append the `--symbols` flag to restrict downloading to specific symbols:
```bash
python fetcher.py --mode live --symbols RELIANCE,TCS,INFY
```

---

## 4. Running the Converter (`converter.py`)

The converter resamples the master 5m data into stock-specific designated timeframes.

### A. Run-Once Mode (On-demand)
Resamples the entire database once. Perfect after finishing an initial backfill:
```bash
python converter.py
```

### B. Continuous Live Mode
Monitors the `market_data/master_5m/` directory. Whenever a master file is updated by the fetcher, the converter instantly detects it and converts that stock to its designated timeframe in under a second:
```bash
python converter.py --live
```

### C. Specific Stocks Only
Restrict conversions to specific symbols:
```bash
python converter.py --symbols RELIANCE,TCS,INFY
```

---

## 5. How to Run Both Continuously in Live Markets

To collect data and convert it live at the same time:
1.  **Terminal 1**: Start the fetcher daemon to collect 5-minute candles:
    ```bash
    python fetcher.py --mode live
    ```
2.  **Terminal 2**: Start the converter daemon to convert timeframes automatically:
    ```bash
    python converter.py --live
    ```

---

## 6. Key Settings in `codes/config.py`

*   `CANDLE_CLOSE_DELAY_SECONDS`: Delay (in seconds) after candle close before starting Attempt 1. Default: `2`.
*   `LIVE_FETCH_ATTEMPTS`: yfinance download attempts per cycle. Default: `3`.
*   `LIVE_FETCH_INTERVAL_SECONDS`: Pause between attempts. Default: `2`.
*   `LIVE_BATCH_SIZE`: Number of stocks grouped in each yfinance HTTP request. Default: `50`.
*   `END_OF_DAY_PARTIAL_BAR_MODE`: `"KEEP"` (default) or `"DROP"`.
*   `MAX_CONVERSION_WORKERS`: Default: `8`. Thread pool worker count.
