"""SuperTrend data loading, validation, merging and signal generation."""
import pandas as pd
import numpy as np


def parse_time_series(series):
    parsed = pd.to_datetime(series)
    if parsed.dt.tz is not None:
        return parsed.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return parsed


def load_st_file(path, audit=None):
    df = pd.read_csv(path, engine="python")
    # Naive timestamps represent Indian Standard Time; preserve without UTC conversion
    df["time"] = parse_time_series(df.time)
    df = df.sort_values("time")
    dups = df.duplicated("time", keep=False)
    if audit is not None and dups.any():
        for _, r in df[dups].iterrows():
            audit["duplicate_st_timestamps"].append({"file": path, "time": str(r.time)})
        df = df.drop_duplicates("time", keep="last")
    df = df.reset_index(drop=True)
    # direction from Up/Down Trend columns
    up = df["Up Trend"].notna()
    dn = df["Down Trend"].notna()
    valid = up ^ dn
    direction = np.where(up & valid, 1, np.where(dn & valid, -1, 0))
    df["direction"] = direction
    df["st_valid"] = valid
    return df[["time", "open", "high", "low", "close", "direction", "st_valid"]]


def merge_st(a, b, audit):
    m = pd.merge(a, b, on="time", how="outer", suffixes=("_a", "_b"), indicator=True)
    # OHLC agreement check on common rows
    both = m[m._merge == "both"]
    for col in ("open", "high", "low", "close"):
        diff = (both[f"{col}_a"] - both[f"{col}_b"]).abs()
        n_bad = int((diff > 0.05).sum())
        if n_bad:
            audit["ohlc_mismatch"][col] = n_bad
    only_a = m[m._merge == "left_only"]
    only_b = m[m._merge == "right_only"]
    for _, r in only_a.iterrows():
        audit["missing_timestamps"].append({"time": str(r.time), "missing_in": "B"})
    for _, r in only_b.iterrows():
        audit["missing_timestamps"].append({"time": str(r.time), "missing_in": "A"})
    m["open"] = m["open_a"].fillna(m["open_b"])
    m["high"] = m["high_a"].fillna(m["high_b"]) if "high_a" in m.columns else m["open"]
    m["low"] = m["low_a"].fillna(m["low_b"]) if "low_a" in m.columns else m["open"]
    m["close"] = m["close_a"].fillna(m["close_b"])
    m["direction_a"] = m["direction_a"].fillna(0).astype(int)
    m["direction_b"] = m["direction_b"].fillna(0).astype(int)
    m["st_valid"] = m["st_valid_a"].fillna(False) & m["st_valid_b"].fillna(False)
    m = m.sort_values("time").reset_index(drop=True)
    m["both_green"] = (m.direction_a == 1) & (m.direction_b == 1)
    m["both_red"] = (m.direction_a == -1) & (m.direction_b == -1)
    return m[["time", "open", "high", "low", "close", "direction_a", "direction_b", "st_valid", "both_green", "both_red"]]


def joint_state(row):
    if row.direction_a == 1 and row.direction_b == 1:
        return "green"
    if row.direction_a == -1 and row.direction_b == -1:
        return "red"
    return "mixed"


def generate_signals(merged, audit, candle_minutes=30):
    """Sequential-confirmation joint signals.

    A joint GREEN confirmation is the candle on which both indicators are GREEN,
    with the previous candle's joint state not GREEN (regardless of which
    indicator turned first or whether a mixed state intervened). Symmetric for
    RED. The very first candle of the dataset is ignored for entries
    (initialization policy: no trade merely because the data starts in a state).

    Signal on candle i is known when candle i completes (time_i + candle_minutes);
    execution occurs at the open of the next candle in the frame.

    Returns events CONFIRM_GREEN / CONFIRM_RED. An open opposite structure is
    exited and the new structure entered at the same execution time.
    """
    events = []
    prev_joint = None
    n = len(merged)
    for i in range(n):
        row = merged.iloc[i]
        if not row.st_valid:
            audit["invalid_trend_rows"] += 1
            continue  # hold previous state (documented policy)
        j = joint_state(row)
        if prev_joint is None:
            prev_joint = j
            continue
        if j == prev_joint:
            continue
        # genuine joint-state transition
        if j == "green":
            kind = "CONFIRM_GREEN"
        elif j == "red":
            kind = "CONFIRM_RED"
        else:
            prev_joint = j
            continue  # transition into mixed: no event
        raw_exec_time = merged.time.iloc[i + 1] if i + 1 < n else pd.NaT
        if pd.notna(raw_exec_time) and hasattr(raw_exec_time, "strftime") and raw_exec_time.strftime("%H:%M") == "09:15":
            exec_time = raw_exec_time.replace(hour=9, minute=20)
        else:
            exec_time = raw_exec_time
        events.append({"signal_time": row.time,
                       "signal_known_time": row.time + pd.Timedelta(minutes=candle_minutes),
                       "signal_candle_open": float(row.open),
                       "signal_candle_high": float(row.high) if "high" in row else float(row.open),
                       "signal_candle_low": float(row.low) if "low" in row else float(row.open),
                       "signal_candle_close": float(row.close) if "close" in row else float(row.open),
                       "exec_time": exec_time, "kind": kind,
                       "dir_a": int(row.direction_a), "dir_b": int(row.direction_b),
                       "prev_dir_a": int(merged.direction_a.iloc[i - 1]),
                       "prev_dir_b": int(merged.direction_b.iloc[i - 1]),
                       "exec_candle_open": float(merged.open.iloc[i + 1]) if i + 1 < n else np.nan,
                       "exec_candle_high": float(merged.high.iloc[i + 1]) if (i + 1 < n and "high" in merged.columns) else np.nan,
                       "exec_candle_low": float(merged.low.iloc[i + 1]) if (i + 1 < n and "low" in merged.columns) else np.nan,
                       "exec_candle_close": float(merged.close.iloc[i + 1]) if (i + 1 < n and "close" in merged.columns) else np.nan})
        prev_joint = j
    return pd.DataFrame(events)
