"""V2 stream construction: TF-candle signals -> 1m executable entry events.

Causal rule (docs/11 §8): signal known at TF candle CLOSE -> entry at the
mapped 1m bar OPEN (tf_entry_map; gap -> next bar within 30 min, else dropped
and counted). SL distance = ATR(14) of the SIGNAL timeframe at signal close.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from .data import load_tf, tf_atr14, tf_entry_map


def stream_id(name, params, tf, arch):
    s = json.dumps({"n": name, "p": params, "tf": tf, "a": arch},
                   sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def make_stream(tf, long_sig, short_sig, needs_volume=False):
    """Return (idx, dir, sl, n_dropped_gap). Signals -> 1m entry events."""
    emap = tf_entry_map(tf, needs_volume=needs_volume)
    atr = tf_atr14(tf, needs_volume=needs_volume)
    sig_dir = np.zeros(len(long_sig), np.int8)
    sig_dir[long_sig] = 1
    sig_dir[short_sig] = -1
    sel = sig_dir != 0
    candles = np.where(sel)[0]
    bars = emap[candles]
    ok = bars >= 0
    dropped = int((~ok).sum())
    candles, bars = candles[ok], bars[ok]
    sl = atr[candles]
    valid = ~np.isnan(sl) & (sl > 0)
    return (bars[valid].astype(np.int64), sig_dir[candles][valid].astype(np.int8),
            sl[valid].astype(np.float64), dropped)


def tf_train_mask(tf, n_days, split_of_day, needs_volume=False):
    tdf = load_tf(tf, needs_volume=needs_volume)
    day = pd.factorize(tdf["datetime"].dt.date)[0]
    day = np.clip(day, 0, n_days - 1)
    return split_of_day[day] == 0

