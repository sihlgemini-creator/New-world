"""V2 data access — reads only v2_exhaustive_research/data copies."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def _get_raw_1m_df():
    pfile = config.DATA / "nifty_1m.parquet"
    if pfile.exists():
        df = pd.read_parquet(pfile)
    else:
        cfile = config.ROOT.parent / "NIFTY_1_TO_20M" / "NIFTY_SPOT_1M_2021_LATEST.csv"
        if not cfile.exists():
            cfile = config.ROOT.parent / "cleaned_data" / "nifty_1m.parquet"
        df = pd.read_csv(cfile) if str(cfile).endswith(".csv") else pd.read_parquet(cfile)
        df.columns = [c.lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"])
    start_date = getattr(config, "START_DATE", None)
    if start_date:
        df = df[df["datetime"] >= pd.to_datetime(start_date)]
    return df.sort_values("datetime").reset_index(drop=True)


@lru_cache(maxsize=1)
def get_vol_start_date():
    df = _get_raw_1m_df()
    vol = df["volume"].to_numpy(np.float64) if "volume" in df.columns else np.zeros(len(df))
    idx = np.where(vol > 0)[0]
    if len(idx) > 0:
        return df["datetime"].iloc[idx[0]]
    return None


@lru_cache(maxsize=2)
def load_1m(needs_volume=False):
    df = _get_raw_1m_df()
    if needs_volume:
        vol_start = get_vol_start_date()
        if vol_start is not None:
            df = df[df["datetime"] >= vol_start].reset_index(drop=True)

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


@lru_cache(maxsize=48)
def load_tf(tf, needs_volume=False):
    pfile = config.DATA / f"nifty_{tf}m.parquet"
    if pfile.exists():
        df = pd.read_parquet(pfile)
    else:
        cfile = config.ROOT.parent / "NIFTY_1_TO_20M" / f"NIFTY_SPOT_{tf}M_2021_LATEST.csv"
        if not cfile.exists():
            cfile = config.ROOT.parent / "cleaned_data" / f"nifty_{tf}m.parquet"
        df = pd.read_csv(cfile) if str(cfile).endswith(".csv") else pd.read_parquet(cfile)
        df.columns = [c.lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"])
    start_date = getattr(config, "START_DATE", None)
    if start_date:
        df = df[df["datetime"] >= pd.to_datetime(start_date)].reset_index(drop=True)
    if needs_volume:
        vol_start = get_vol_start_date()
        if vol_start is not None:
            df = df[df["datetime"] >= vol_start].reset_index(drop=True)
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


@lru_cache(maxsize=48)
def tf_entry_map(tf, needs_volume=False):
    """For each TF candle close -> 1m bar index of the next bar whose OPEN is
    the executable entry price (causal rule: TF candle starts at start_min, closes at
    start_min + tf -> entry fills at the 1m bar starting at start_min + tf)."""
    d = load_1m(needs_volume=needs_volume)
    tdf = load_tf(tf, needs_volume=needs_volume)
    close_min = (tdf["datetime"].dt.hour * 60
                 + tdf["datetime"].dt.minute + tf).to_numpy(np.int64)
    day = pd.factorize(tdf["datetime"].dt.date)[0].astype(np.int64)
    minute = d["minute"].astype(np.int64)
    day_id = d["day_id"].astype(np.int64)
    return _build_entry_map(day, close_min, day_id, minute, d["n"])


@lru_cache(maxsize=48)
def tf_atr14(tf, needs_volume=False):
    """Wilder ATR(14) on TF candles (points) — per-signal SL distance basis."""
    import talib
    tdf = load_tf(tf, needs_volume=needs_volume)
    return talib.ATR(tdf["high"].to_numpy(np.float64),
                     tdf["low"].to_numpy(np.float64),
                     tdf["close"].to_numpy(np.float64), timeperiod=14)

