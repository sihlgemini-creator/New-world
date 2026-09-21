"""Shared data access: canonical 1m arrays, TF candles, signal->1m mapping."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "cleaned_data"

SESSION_START_MIN = 9 * 60 + 15      # 09:15
ENTRY_ALLOWED_AFTER = 9 * 60 + 19    # entries only after 09:19
ENTRY_CUTOFF = 15 * 60 + 0           # no new entries after 15:00 (screening default)
SQUAREOFF_MIN = 15 * 60 + 19         # exit at open of 15:19 bar => flat before 15:20

# chronological 60/20/20 split by trading day (computed once from data)
_SPLIT_CACHE = None


@lru_cache(maxsize=1)
def load_1m():
    df = pd.read_parquet(CLEAN / "nifty_1m.parquet")
    dt = df["datetime"]
    out = {
        "dt": dt,
        "o": df["open"].to_numpy(float),
        "h": df["high"].to_numpy(float),
        "l": df["low"].to_numpy(float),
        "c": df["close"].to_numpy(float),
        "v": df["volume"].to_numpy(float),
        "minute": (dt.dt.hour * 60 + dt.dt.minute).to_numpy(np.int32),
        "day": dt.dt.date.to_numpy(),
        "n": len(df),
        "dt_index": {t: i for i, t in enumerate(dt)},
    }
    # day id int + split assignment
    days = pd.unique(out["day"])
    day_id = {d: i for i, d in enumerate(days)}
    out["day_id"] = np.array([day_id[d] for d in out["day"]], dtype=np.int32)
    n_days = len(days)
    n_tr = int(n_days * 0.6)
    n_va = int(n_days * 0.8)
    split = np.zeros(len(days), dtype=np.int8)
    split[n_tr:n_va] = 1
    split[n_va:] = 2
    out["split_of_day"] = split                    # 0=train 1=val 2=test
    out["split_of_bar"] = split[out["day_id"]]     # per-bar
    out["days"] = days
    out["n_days"] = n_days
    return out


@lru_cache(maxsize=32)
def load_tf(tf: int):
    if tf == 1:
        df = pd.read_parquet(CLEAN / "nifty_1m.parquet")
    else:
        df = pd.read_parquet(CLEAN / f"nifty_{tf}m.parquet")
    return df.reset_index(drop=True)


@lru_cache(maxsize=32)
def tf_entry_map(tf: int) -> np.ndarray:
    """Cached candle-close -> 1m entry-bar index map per timeframe."""
    d1m = load_1m()
    return tf_close_to_1m_index(load_tf(tf), tf, d1m)


def tf_close_to_1m_index(tf_df: pd.DataFrame, tf: int, d1m: dict) -> np.ndarray:
    """For each TF candle, the 1m bar index whose OPEN is the execution point
    (= candle close boundary). If that exact minute is missing, use the next
    available 1m bar within the same day (gap handling). -1 if none."""
    dti = d1m["dt_index"]
    day_id = d1m["day_id"]
    n = d1m["n"]
    idx = np.full(len(tf_df), -1, dtype=np.int64)
    closes = tf_df["datetime"] + pd.Timedelta(minutes=tf)
    for i, t in enumerate(closes):
        j = dti.get(t)
        if j is None:
            # scan forward up to 30 min within same day
            for k in range(1, 31):
                j = dti.get(t + pd.Timedelta(minutes=k))
                if j is not None:
                    break
            if j is None:
                continue
        idx[i] = j
    return idx
