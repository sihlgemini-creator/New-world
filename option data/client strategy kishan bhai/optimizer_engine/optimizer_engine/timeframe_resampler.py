"""Resample OHLCV to a coarser timeframe anchored at the 09:15 session open.

Labels are candle OPEN times on the target grid (09:15 origin). The final
partial candle of the day (e.g. a 90M grid's last bin covering 15:15-15:30)
keeps its open-time label; its close = label + bin minutes EXCEPT the regular
session final candle labeled 15:15, which closes at 15:30 (verified against
the 5m file in signal_generator.py). Callers that need exact HTF close times
should use htf_close_times().
"""
import numpy as np
import pandas as pd

from .data_loader import SESSION_END

SESSION_OPEN_MIN = 9 * 60 + 15


def grid_bin(labels, tf_minutes):
    """Integer grid bin per label: (minutes_since_midnight - 555) // tf,
    combined with the date. Labels not on the grid floor to their bin."""
    mins = labels.dt.hour * 60 + labels.dt.minute
    adj = mins - SESSION_OPEN_MIN
    return labels.dt.date.astype(str), (adj // tf_minutes).astype(np.int64)


def resample_ohlcv(df, tf_minutes):
    """Aggregate a finer-timeframe DataFrame (columns Datetime/Open/High/Low/
    Close/Volume) up to tf_minutes. Only same-day aggregation."""
    g = df.groupby(list(grid_bin(df["Datetime"], tf_minutes)), sort=True)
    out = pd.DataFrame({
        "Datetime": g["Datetime"].min(),
        "Open": g["Open"].first(),
        "High": g["High"].max(),
        "Low": g["Low"].min(),
        "Close": g["Close"].last(),
        "Volume": g["Volume"].sum(),
    }).reset_index(drop=True)
    out["tf_minutes"] = tf_minutes
    out["candle_close_ts"] = htf_close_times(out["Datetime"], tf_minutes)
    o, h, l, c = out["Open"], out["High"], out["Low"], out["Close"]
    out["ohlc_valid"] = ~(~np.isfinite(o) | ~np.isfinite(h) | ~np.isfinite(l)
                          | ~np.isfinite(c) | (o <= 0) | (h <= 0) | (l <= 0)
                          | (c <= 0) | (h < o) | (h < c) | (h < l) | (l > o) | (l > c))
    return out


def htf_close_times(labels, tf_minutes):
    """Close time for each candle label. For tf >= 60 the regular-session
    FINAL candle labeled 15:15 closes at 15:30 (verified exception, see
    signal_generator.py). All other candles: label + tf."""
    close = labels + pd.Timedelta(minutes=tf_minutes)
    if tf_minutes >= 60:
        nxt = labels.shift(-1)
        is_last_of_day = ~((nxt.dt.date == labels.dt.date) & nxt.notna())
        final_1515 = is_last_of_day & (labels.dt.strftime("%H:%M") == "15:15")
        close = close.where(~final_1515,
                            labels + (SESSION_END - pd.Timedelta(hours=15, minutes=15)))
    return close


def prev_continuous_flag(labels, tf_minutes):
    """True where the previous same-day candle is exactly one tf earlier
    (no unexplained in-day gap before this candle)."""
    prev = labels.shift(1)
    same_day = prev.notna() & (prev.dt.date == labels.dt.date)
    return (same_day & ((labels - prev) == pd.Timedelta(minutes=tf_minutes))).fillna(False)
