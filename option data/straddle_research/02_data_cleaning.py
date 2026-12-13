"""02 - Data cleaning + conversion to per-day Parquet cache (resumable).

Output per trading day: cache/day_YYYY-MM-DD.parquet
Columns: time, expiry, strike, otype, open, high, low, close, volume, oi
Also writes data_quality_report.csv (one row per day).
"""
import logging
import numpy as np
import pandas as pd

from config import CACHE_DIR, OUTPUT_DIR, LOG_DIR, YEARS, SPOT_YEARS, SESSION_OPEN, SESSION_CLOSE
from importlib import import_module

disc = import_module("01_data_discovery")

log = logging.getLogger("cleaning")

EXPECTED_MINUTES = 376  # 09:15..15:30 inclusive at 1m


def clean_one_file(date, path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().lower().replace(" ", "").replace("\r", "")
                  for c in df.columns]
    df.rename(columns={"openinterest": "oi"}, inplace=True)
    raw_rows = len(df)
    parsed, unmatched = disc.parse_tickers(df)
    df = pd.concat([df[["time", "open", "high", "low", "close", "volume", "oi"]],
                    parsed], axis=1)
    df = df[df["expiry"].notna()]
    df["time"] = df["time"].astype(str).str.slice(0, 5)
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype(np.int64)
    df["oi"] = pd.to_numeric(df["oi"], errors="coerce").fillna(0).astype(np.int64)
    df["strike"] = df["strike"].astype(np.int64)

    # data quality flags
    dup = int(df.duplicated(subset=["time", "expiry", "strike", "otype"]).sum())
    df = df.drop_duplicates(subset=["time", "expiry", "strike", "otype"])
    bad_ohlc = int((~(df[["open", "high", "low", "close"]] > 0).all(axis=1)).sum())
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    hl_bad = int((df["high"] < df["low"]).sum())
    df = df[df["high"] >= df["low"]]

    n_contracts = df.groupby(["expiry", "strike", "otype"]).ngroups
    ts = df["time"].sort_values().unique()
    minutes = len(ts)

    dq = {
        "date": date, "raw_rows": raw_rows, "nifty_rows": len(df),
        "unmatched_tickers": unmatched, "duplicates_removed": dup,
        "nonpositive_ohlc_removed": bad_ohlc, "high_lt_low_removed": hl_bad,
        "distinct_times": minutes, "expected_times": EXPECTED_MINUTES,
        "n_expiries": df["expiry"].nunique(),
        "n_strikes": df["strike"].nunique(),
        "n_contracts": n_contracts,
        "first_time": ts[0] if minutes else None,
        "last_time": ts[-1] if minutes else None,
        "spot_source": "nse_spot_csv" if date.year in SPOT_YEARS else "synthetic_parity",
    }
    return df, dq


def run_conversion(force=False):
    files = disc.find_daily_files()
    dq_rows, done = [], 0
    for date, path in files:
        out = CACHE_DIR / f"day_{date.date()}.parquet"
        if out.exists() and not force:
            done += 1
            continue
        try:
            df, dq = clean_one_file(date, path)
            df.to_parquet(out, index=False)
            dq_rows.append(dq)
        except Exception as e:
            log.exception("failed %s: %s", path, e)
            dq_rows.append({"date": date, "error": str(e)})
        done += 1
        if done % 25 == 0:
            log.info("converted %d/%d", done, len(files))
            _flush_dq(dq_rows)
    _flush_dq(dq_rows, final=True)


_dq_cache = []


def _flush_dq(rows, final=False):
    global _dq_cache
    _dq_cache.extend(rows)
    rows.clear()
    if _dq_cache and (len(_dq_cache) >= 100 or final):
        rep = pd.DataFrame(_dq_cache)
        out = OUTPUT_DIR / "data_quality_report.csv"
        if out.exists():
            old = pd.read_csv(out, parse_dates=["date"])
            rep = pd.concat([old, rep]).drop_duplicates("date", keep="last")
        rep.sort_values("date").to_csv(out, index=False)
        _dq_cache = []


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        filename=LOG_DIR / "02_cleaning.log", filemode="w")
    run_conversion()
