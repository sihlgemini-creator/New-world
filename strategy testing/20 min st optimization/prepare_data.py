#!/usr/bin/env python3
"""
prepare_data.py

Stitches the two available NIFTY 1-minute sources into one continuous
2021-01-01 -> 2026-10-21 dataset, validates the overlap region, resamples to
30M/45M/60M and cross-checks those against the reference CSVs in this folder.

Outputs:
    NIFTY_1M_STITCHED_2021_2026.parquet   (canonical 1-min dataset)
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SRC_A = Path(r"E:\Sensex testing\nifty spot\NIFTY_50_1m.csv")              # 2015 -> 2026-05-29
SRC_B = Path(r"E:\option data\NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M\NIFTY_SPOT_1M_2024_2026.csv")  # 2024 -> 2026-10-21
OUT = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"

OHLC = ["open", "high", "low", "close"]


def load_a(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), format="%Y-%m-%d %H:%M:%S")
    out = df.assign(timestamp=ts).set_index("timestamp")[["Open", "High", "Low", "Close", "Volume"]]
    out.columns = OHLC + ["volume"]
    return out.astype(float).sort_index()


def load_b(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["Datetime"], format="%Y-%m-%d %H:%M:%S")
    out = df.assign(timestamp=ts).set_index("timestamp")[["Open", "High", "Low", "Close", "Volume"]]
    out.columns = OHLC + ["volume"]
    return out.astype(float).sort_index()


def align_session_bucket(ts: pd.Timestamp, tf_min: int) -> pd.Timestamp:
    """Session-anchored bucket start (NSE session opens 09:15)."""
    anchor = ts.normalize() + pd.Timedelta(hours=9, minutes=15)
    mins = int((ts - anchor).total_seconds() // 60)
    return anchor + pd.Timedelta(minutes=(mins // tf_min) * tf_min)


def resample(df1m: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    b = df1m.groupby(df1m.index.map(lambda t: align_session_bucket(t, tf_min)))
    out = b.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    out.index.name = "Datetime"
    return out


def compare(ref_csv: Path, mine: pd.DataFrame, name: str) -> None:
    ref = pd.read_csv(ref_csv, parse_dates=["Datetime"]).set_index("Datetime")
    ref.columns = [c.lower() for c in ref.columns]
    common = ref.index.intersection(mine.index)
    missing = ref.index.difference(mine.index)
    extra = mine.index.difference(ref.index)
    if len(common) == 0:
        print(f"[{name}] NO COMMON TIMESTAMPS!")
        return
    diff = (ref.loc[common, OHLC] - mine.loc[common, OHLC]).abs()
    maxdiff = diff.max().max()
    n_bad = int((diff.max(axis=1) > 0.011).sum())
    print(f"[{name}] ref={len(ref)} mine={len(mine)} common={len(common)} "
          f"missing_in_mine={len(missing)} extra_in_mine={len(extra)} "
          f"max_ohlc_diff={maxdiff:.4f} rows_diff>0.011={n_bad}")
    if len(missing):
        print(f"   first missing: {list(missing[:3])}")
    if n_bad:
        bad = diff[diff.max(axis=1) > 0.011].head(3)
        print(f"   worst rows:\n{bad}")


def main() -> None:
    print("Loading source A (2015-2026-05) ...")
    a = load_a(SRC_A)
    print(f"  A: {a.index[0]} -> {a.index[-1]}  rows={len(a)}")
    print("Loading source B (2024-2026-10) ...")
    b = load_b(SRC_B)
    print(f"  B: {b.index[0]} -> {b.index[-1]}  rows={len(b)}")

    # --- overlap consistency check ---
    ov_a = a.loc["2024-01-01":"2026-05-29", OHLC]
    ov_b = b.loc[ov_a.index[0]:, OHLC]
    common = ov_a.index.intersection(ov_b.index)
    d = (ov_a.loc[common] - ov_b.loc[common]).abs().max().max()
    print(f"Overlap rows={len(common)}  max OHLC diff A vs B = {d:.4f}")

    # --- stitch: B (exact-match vendor) wherever available; A only for pre-2024 ---
    stitched = pd.concat([a[a.index < b.index[0]], b])
    stitched = stitched[~stitched.index.duplicated(keep="first")].sort_index()
    stitched = stitched.loc["2021-01-01":]
    print(f"Stitched: {stitched.index[0]} -> {stitched.index[-1]}  rows={len(stitched)}")
    print(f"  (A used for {len(a[a.index < b.index[0]])} pre-2024 rows; B for {len(b)} rows 2024+)")

    # --- session sanity: all timestamps within 09:15-15:30, weekdays only ---
    t = stitched.index.time
    import datetime as _dt
    in_session = (t >= _dt.time(9, 15)) & (t <= _dt.time(15, 30))
    print(f"Rows outside 09:15-15:30: {int((~in_session).sum())}  weekend rows: {int((stitched.index.dayofweek >= 5).sum())}")

    stitched.to_parquet(OUT)
    print(f"Saved {OUT}")

    # --- validate resample against reference CSVs ---
    for tf, fname in [(30, "NIFTY_SPOT_30M_2021_LATEST.csv"),
                      (45, "NIFTY_SPOT_45M_2021_LATEST.csv"),
                      (60, "NIFTY_SPOT_60M_2021_LATEST.csv")]:
        mine = resample(stitched, tf)
        compare(BASE / fname, mine, f"{tf}M")


if __name__ == "__main__":
    main()
