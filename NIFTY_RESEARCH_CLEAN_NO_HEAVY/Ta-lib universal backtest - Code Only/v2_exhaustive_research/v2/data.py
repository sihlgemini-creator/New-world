"""V2 data access — reads only v2_exhaustive_research/data copies."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def load_1m():
    df = pd.read_parquet(config.DATA / "nifty_1m.parquet")
    start_date = getattr(config, "START_DATE", None)
    if start_date:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df[df["datetime"] >= pd.to_datetime(start_date)]
    df = df.sort_values("datetime").reset_index(drop=True)
    dt = pd.to_datetime(df["datetime"])
    minute = (dt.dt.hour * 60 + dt.dt.minute).to_numpy(np.int32)
    days = dt.dt.date.to_numpy()
    day_id = pd.factorize(days)[0].astype(np.int32)
    # chronological 60/20/20 split by day
    n_days = int(day_id.max() + 1) if len(days) > 0 else 0
    bounds = [0, int(n_days * 0.6), int(n_days * 0.8), n_days]
    split_day = np.zeros(n_days, np.int8)
    split_day[bounds[1]:bounds[2]] = 1
    split_day[bounds[2]:] = 2
    split_bar = split_day[day_id] if n_days > 0 else np.zeros(len(df), np.int8)

    vol = df["volume"].to_numpy(np.float64) if "volume" in df.columns else np.zeros(len(df), np.float64)

    res = {
        "n": len(df),
        "o": df["open"].to_numpy(np.float64),
        "h": df["high"].to_numpy(np.float64),
        "l": df["low"].to_numpy(np.float64),
        "c": df["close"].to_numpy(np.float64),
        "v": vol,
        "minute": minute,
        "day_id": day_id,
        "split_of_bar": split_bar,
        "split_of_day": split_day,
        "n_days": n_days
    }
    del df, dt, days
    import gc
    gc.collect()
    return res


@lru_cache(maxsize=24)
def load_tf(tf):
    df = pd.read_parquet(config.DATA / f"nifty_{tf}m.parquet")
    start_date = getattr(config, "START_DATE", None)
    if start_date:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df[df["datetime"] >= pd.to_datetime(start_date)].reset_index(drop=True)
    return df


from numba import njit


@njit(cache=True)
def _build_entry_map(day, close_min, day_id, minute, n):
    m = len(day)
    out = np.full(m, -1, np.int64)
    j = 0
    for i in range(m):
        target_day = day[i]
        target_min = close_min[i]
        while j < n - 1 and (day_id[j] < target_day or (day_id[j] == target_day and minute[j] < target_min)):
            j += 1
        k = j
        while k < n and day_id[k] == target_day and minute[k] < target_min:
            k += 1
        if k < n and day_id[k] == target_day and minute[k] - target_min <= 30:
            out[i] = k
    return out


@lru_cache(maxsize=24)
def tf_entry_map(tf):
    """For each TF candle close -> 1m bar index of the next bar whose OPEN is
    the executable entry price (causal rule: TF candle starts at start_min, closes at
    start_min + tf -> entry fills at the 1m bar starting at start_min + tf)."""
    d = load_1m()
    tdf = load_tf(tf)
    close_min = (tdf["datetime"].dt.hour * 60
                 + tdf["datetime"].dt.minute + tf).to_numpy(np.int64)
    day = pd.factorize(tdf["datetime"].dt.date)[0].astype(np.int64)
    minute = d["minute"].astype(np.int64)
    day_id = d["day_id"].astype(np.int64)
    return _build_entry_map(day, close_min, day_id, minute, d["n"])


@lru_cache(maxsize=24)
def tf_atr14(tf):
    """Wilder ATR(14) on TF candles (points) — per-signal SL distance basis."""
    import talib
    tdf = load_tf(tf)
    return talib.ATR(tdf["high"].to_numpy(np.float64),
                     tdf["low"].to_numpy(np.float64),
                     tdf["close"].to_numpy(np.float64), timeperiod=14)
