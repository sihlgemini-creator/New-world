"""Preprocess raw GFDL daily option CSVs into compact per-year parquet caches.

Memory-frugal: each daily file is filtered and written as an individual parquet
part, then parts are combined per year with pyarrow. Run one year per process:
    python preprocess.py 2022
"""
import gc
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

RAW_ROOT = Path("E:/option data")
CACHE = Path("data_cache")
TICKER_RE = re.compile(r"^NIFTY(\d{2}[A-Z]{3}\d{2})(\d+(?:\.\d+)?)(CE|PE)\.NFO$")
GRID_MINUTES = {"15", "20", "45"}   # legacy sparse grid (original cache)
PATTERNS = ("GFDLNFO_OPTIONS_*.csv", "GFDLNFO_BACKADJUSTED_*.csv")


def parse_file(path: Path, grid: str = "sparse") -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["Ticker", "Date", "Time", "Open", "High", "Low", "Close", "Volume", "Open Interest"])
    m = df.Ticker.astype(str).str.extract(TICKER_RE)
    ok = m[0].notna()
    df = df[ok].copy()
    if not len(df):
        return df.iloc[0:0]
    df["expiry"] = pd.to_datetime(m[0][ok], format="%d%b%y")
    df["strike"] = m[1][ok].astype(float)
    df["opt_type"] = m[2][ok]
    df["minute"] = df.Time.astype(str).str.slice(3, 5)
    if grid == "sparse":
        df = df[df.minute.isin(GRID_MINUTES)]
        if not len(df):
            return df.iloc[0:0]
    df["trade_date"] = pd.to_datetime(df.Date.astype(str), dayfirst=True, errors="coerce")
    bad = df.trade_date.isna()
    if bad.any():  # fallback: month-first
        df.loc[bad, "trade_date"] = pd.to_datetime(df.Date.astype(str), errors="coerce")
    df["dt"] = (df.trade_date + pd.to_timedelta(df.Time.astype(str))).dt.floor("min")
    out = df[["dt", "trade_date", "minute", "expiry", "strike", "opt_type",
              "Open", "High", "Low", "Close", "Volume", "Open Interest"]]
    out.columns = ["dt", "trade_date", "minute", "expiry", "strike", "opt_type",
                   "open", "high", "low", "close", "volume", "oi"]
    if grid == "all":
        # aggregate tick snapshots into true 1-minute OHLC bars per contract
        agg = {"trade_date": "first", "minute": "first",
               "open": "first", "high": "max", "low": "min", "close": "last",
               "volume": "sum", "oi": "last"}
        out = out.groupby(["dt", "expiry", "strike", "opt_type"], as_index=False).agg(agg)
    return out


import concurrent.futures


def _process_one_file(f, parts_dir, grid):
    part = parts_dir / (f.stem + ".parquet")
    if part.exists():
        return True
    try:
        df = parse_file(f, grid)
        if len(df):
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), part)
        return True
    except Exception as e:
        print(f"ERROR {f}: {e}", flush=True)
        return False


def main(year: int, grid: str = "sparse"):
    cache = CACHE if grid == "sparse" else CACHE.with_name(CACHE.name + "_1min")
    year_dir = RAW_ROOT / str(year)
    parts_dir = cache / "parts" / str(year)
    parts_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for pat in PATTERNS:
        for f in sorted(year_dir.rglob(pat)):
            if "Nifty_Greeks_Calculated" not in f.parts:
                files.append(f)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_process_one_file, f, parts_dir, grid) for f in files]
        done_count = 0
        for fut in concurrent.futures.as_completed(futures):
            fut.result()
            done_count += 1
            if done_count % 50 == 0 or done_count == len(files):
                print(f"  {year}: {done_count}/{len(files)} ({time.time()-t0:.1f}s)", flush=True)
    # combine parts
    out_file = cache / f"nifty_options_{year}.parquet"
    parts = sorted(parts_dir.glob("*.parquet"))
    tables = [pq.read_table(p) for p in parts]
    schema = tables[0].schema
    tables = [t.cast(schema) if not t.schema.equals(schema) else t for t in tables]
    combined = pa.concat_tables(tables)
    pq.write_table(combined, out_file)
    print(f"done {year}: {len(parts)} parts, {combined.num_rows} rows -> {out_file} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "sparse")

