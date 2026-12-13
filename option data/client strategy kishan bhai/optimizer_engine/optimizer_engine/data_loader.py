"""Data loading for spot OHLCV CSVs.

Timestamp convention (see signal_generator.py docstring, VERIFIED):
  candle labels are OPEN times; a candle labeled T covers [T, T+tf) and its
  close is T+tf. Only completed candles may be used downstream.
  All timestamps in the CSVs are naive IST; we keep them naive IST throughout
  the engine (no tz conversion) — comparisons are internal only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SESSION_END = pd.Timedelta(hours=15, minutes=30)


class DataQualityError(RuntimeError):
    """Fatal, fail-closed data problem."""


def load_spot(tf_minutes, data_cfg, cache_dir=None):
    """Load one timeframe's spot CSV -> DataFrame sorted by label with columns
    Datetime, Open, High, Low, Close, Volume, candle_close_ts (label+tf, with
    the 15:15 final-candle exception handled by the caller only for HTF
    alignment where it matters; for tf<=60 label+tf is exact)."""
    spot_dir = Path(data_cfg["spot_dir"])
    tpl = data_cfg["file_template"]
    path = spot_dir / tpl.format(tf=tf_minutes)
    if not path.exists():
        raise DataQualityError(f"input not found: {path}")
    df = pd.read_csv(path)
    need = ["Datetime", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise DataQualityError(f"{path.name}: missing columns {missing}")
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="raise")
    if df["Datetime"].duplicated().any():
        dup = df[df["Datetime"].duplicated(keep=False)]
        cols = ["Open", "High", "Low", "Close", "Volume"]
        for _, grp in dup.groupby("Datetime"):
            if grp[cols].round(12).drop_duplicates().shape[0] != 1:
                raise DataQualityError(
                    f"{path.name}: conflicting duplicate rows at {grp['Datetime'].iloc[0]}")
        df = df.drop_duplicates(subset="Datetime", keep="first")
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    df = df.sort_values("Datetime").reset_index(drop=True)
    df["tf_minutes"] = tf_minutes
    df["candle_close_ts"] = df["Datetime"] + pd.Timedelta(minutes=tf_minutes)
    df["ohlc_valid"] = _validate_ohlc(df)
    return df


def _validate_ohlc(df):
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    bad = (~np.isfinite(o) | ~np.isfinite(h) | ~np.isfinite(l) | ~np.isfinite(c)
           | (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
           | (h < o) | (h < c) | (h < l) | (l > o) | (l > c))
    return ~bad


def load_all(data_cfg, tfs, cache_dir=None, log=print):
    """Load all requested timeframes; resample missing ones from
    `resample_from`. Returns {tf: DataFrame}."""
    from .timeframe_resampler import resample_ohlcv
    out = {}
    avail = set(data_cfg["timeframes_available"])
    base_tf = data_cfg["resample_from"]
    base = None
    for tf in tfs:
        if tf in avail:
            df = load_spot(tf, data_cfg)
        else:
            if base is None:
                base = load_spot(base_tf, data_cfg)
            log(f"resampling {base_tf}M -> {tf}M")
            df = resample_ohlcv(base, tf)
        out[tf] = df
    return out
