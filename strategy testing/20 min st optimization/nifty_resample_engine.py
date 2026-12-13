#!/usr/bin/env python3
"""
nifty_resample_engine.py

Session-aligned candle construction for NSE (session 09:15-15:30 Asia/Kolkata)
from 1-minute data.

TIMESTAMP CONTRACT
- Input 1-minute timestamps are BAR-START times (09:15 bar covers 09:15:00-09:15:59).
- All timestamps are timezone-naive Asia/Kolkata. Timezone-aware input is
  converted to Asia/Kolkata and made naive on load. Aware/naive mixing is never
  compared.

CANDLE RULES
- Buckets are anchored at the session open 09:15 (NOT midnight), so 45M candles
  are 09:15, 10:00, 10:45, ... and never cross session boundaries.
- Weekends/holidays produce no candles (no 1-min rows -> no bucket).
- A bucket is COMPLETE only if it contains every expected 1-minute bar. The
  expected count is min(tf_min, minutes from bucket start to the 15:30 session
  close) - so the final bucket of the day (e.g. 15:15 for 30M) legitimately
  expects 15 bars, but a mid-session bucket missing any minute bar is rejected.
- With require_complete=True (default) incomplete buckets are EXCLUDED from the
  output - never silently emitted, never filled with fabricated OHLC values.
- bucket_end is always bucket_start + timeframe for a deterministic downstream
  duration contract, including for the session-close-truncated final bucket.
"""

from __future__ import annotations

import datetime as dt
import logging
from datetime import datetime, timedelta, time as dt_time

import numpy as np
import pandas as pd

logger = logging.getLogger("ResampleEngine")

SESSION_OPEN = dt_time(9, 15)
SESSION_CLOSE = dt_time(15, 30)
IST = "Asia/Kolkata"
OHLC = ["open", "high", "low", "close"]


def align_session_bucket(ts: datetime, tf_min: int) -> datetime:
    """
    Returns the session-anchored bucket start for a timestamp.

    Anchored at 09:15 each trading day. Timestamps after 15:30 belong to the
    final (session-truncated) bucket.
    """
    anchor = ts.replace(hour=9, minute=15, second=0, microsecond=0)
    if ts < anchor:
        anchor -= timedelta(days=1)
    mins = int((ts - anchor).total_seconds() // 60)
    return anchor + timedelta(minutes=(mins // tf_min) * tf_min)


def build_candles(df_1m: pd.DataFrame, tf_min: int,
                  require_complete: bool = True) -> pd.DataFrame:
    """
    Builds session-aligned candles from 1-minute data.

    Parameters
    ----------
    df_1m : DataFrame indexed by naive IST BAR-START timestamps with at least
            open/high/low/close columns. Duplicate timestamps are dropped
            (first occurrence kept) before aggregation - never double-counted.
    tf_min : candle timeframe in minutes (10/20/30/45/60 ...).
    require_complete : when True (default) buckets missing one or more expected
            1-minute bars are excluded entirely. When False, partial buckets are
            emitted with is_full=False so callers can decide explicitly.

    Returns
    -------
    DataFrame indexed by bucket_start with columns:
    open, high, low, close, volume, bucket_end, n_minutes, is_full.
    """
    cols = ["open", "high", "low", "close", "volume", "bucket_end", "n_minutes", "is_full"]
    if df_1m.empty:
        return pd.DataFrame(columns=cols)

    df = df_1m
    if df.index.has_duplicates:
        n_dup = int(df.index.duplicated(keep="first").sum())
        logger.warning("[CANDLES] dropping %d duplicate 1-min timestamps (keep=first)", n_dup)
        df = df[~df.index.duplicated(keep="first")]
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    keys = [align_session_bucket(t.to_pydatetime(), tf_min) for t in df.index]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    g = df.groupby(keys)
    grouped = g.agg(agg)
    grouped["n_minutes"] = g.size()
    grouped.index = pd.DatetimeIndex(grouped.index)
    grouped.index.name = "bucket_start"
    grouped["bucket_end"] = grouped.index + pd.Timedelta(minutes=tf_min)

    # expected number of 1-minute bars given the 15:30 session close
    session_close = grouped.index.normalize() + pd.Timedelta(hours=15, minutes=30)
    expected = np.minimum(tf_min, (session_close - grouped.index).total_seconds() / 60.0)
    grouped["is_full"] = grouped["n_minutes"] >= expected
    grouped = grouped.sort_index()

    if require_complete:
        n_drop = int((~grouped["is_full"]).sum())
        if n_drop:
            logger.info("[CANDLES %dM] excluded %d incomplete candles (missing 1-min bars)",
                        tf_min, n_drop)
        grouped = grouped[grouped["is_full"]]
    return grouped


def load_stitched_1m(path) -> pd.DataFrame:
    """
    Loads the canonical stitched 1-minute dataset produced by prepare_data.py.
    Enforces: tz-naive Asia/Kolkata index, sorted, no duplicate timestamps.
    """
    df = pd.read_parquet(path)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert(IST).tz_localize(None)
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="first")]
    return df.sort_index()


def day_gap_report(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Per-trading-day 1-minute row counts; flags thin days (<300 minutes)."""
    per_day = df_1m.groupby(df_1m.index.date).size().rename("n_minutes")
    out = per_day.to_frame()
    out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    out["weekday"] = out.index.day_name()
    out["is_thin"] = out["n_minutes"] < 300
    return out
