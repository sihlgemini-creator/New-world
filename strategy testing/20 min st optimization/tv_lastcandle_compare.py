#!/usr/bin/env python3
"""
tv_lastcandle_compare.py

Compares the current candle contract (separate session-truncated tail candle,
e.g. a 15-minute 15:15 20M candle) with TradingView-style candles (tail minutes
merged into the last full candle, so the last 20M candle is 14:55 covering
14:55-15:30, and the last 10M candle is 15:15 covering 15:15-15:30).

Runs the two key configurations on both candle series and prints a comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nifty_resample_engine import load_stitched_1m, build_candles
from supertrend import supertrend_vectorized
from backtester import (build_market_data, run_simulation, SimConfig,
                        R_SAME_SIDE, R_BASELINE_TIMEOUT)

SESSION_MIN = 9 * 60 + 15   # 09:15
DAY_BARS = 375              # 09:15..15:29


def build_candles_tv(df1m: pd.DataFrame, tf: int) -> pd.DataFrame:
    """TradingView-style: session-anchored buckets; the session tail
    (375 % tf minutes) is MERGED into the last full bucket instead of becoming
    its own truncated candle. Incomplete mid-session buckets are dropped."""
    d = df1m[~df1m.index.duplicated(keep="first")].sort_index()
    midnight = d.index.normalize()
    offset = ((d.index - midnight).total_seconds() // 60 - SESSION_MIN).astype(int)
    # only regular-session bars (09:15..15:29); pre-market/evening bars excluded
    in_session = (offset >= 0) & (offset < DAY_BARS)
    d, midnight, offset = d[in_session], midnight[in_session], offset[in_session]
    bidx = (offset // tf).to_numpy()
    if DAY_BARS % tf:
        bidx = np.minimum(bidx, DAY_BARS // tf - 1)   # merge tail into last full bucket
    keys = midnight + pd.to_timedelta(SESSION_MIN + bidx * tf, unit="m")
    g = d.groupby(keys)
    out = g.agg(open=("open", "first"), high=("high", "max"),
                low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum"))
    out["n_minutes"] = g.size()
    out.index = pd.DatetimeIndex(out.index)
    out.index.name = "bucket_start"
    out["bucket_end"] = out.index + pd.Timedelta(minutes=tf)
    # keep full buckets (tf minutes) or the merged tail bucket (tf + 375%tf)
    out = out[(out["n_minutes"] == tf) | (out["n_minutes"] == tf + DAY_BARS % tf)]
    return out.sort_index()


def summarize(res: dict) -> dict:
    expired = res["rejection_reasons"].get(R_BASELINE_TIMEOUT, 0)
    same_side = res["rejection_reasons"].get(R_SAME_SIDE, 0)
    eligible = res["raw_total"] - same_side
    return dict(raw_fvg=res["raw_total"], same_side_rej=same_side, eligible=eligible,
                confirmed=res["confirmed_total"], expired=expired,
                superseded=res["superseded"], pending_end=res["pending_open"],
                conf_pct=round(100.0 * res["confirmed_total"] / eligible, 2) if eligible else np.nan,
                avg_delay_min=round(res["avg_delay_min"], 1),
                wc_hist=dict(sorted(res["confirm_wc_hist"].items())))


CONFIGS = [("ST(12,2.25) w5 [your selected]", 12, 2.25, 5),
           ("ST(10,3.0)  w4 [old original]", 10, 3.0, 4)]

df1m = load_stitched_1m("NIFTY_1M_STITCHED_2021_2026.parquet")
t0 = np.datetime64(df1m.index[0].normalize())
t1 = np.datetime64(df1m.index[-1] + pd.Timedelta(days=1))

candles = {}
for tf in (10, 20):
    candles[("current", tf)] = build_candles(df1m, tf)
    candles[("tv", tf)] = build_candles_tv(df1m, tf)

for style in ("current", "tv"):
    print(f"\n{'=' * 78}\nCANDLE STYLE: {style.upper()}")
    print(f"10M candles: {len(candles[(style, 10)])} | 20M candles: {len(candles[(style, 20)])}")
    md = build_market_data(candles[(style, 10)], candles[(style, 20)], None)
    h = candles[(style, 10)]["high"].to_numpy()
    l = candles[(style, 10)]["low"].to_numpy()
    c = candles[(style, 10)]["close"].to_numpy()
    for name, ln, m, w in CONFIGS:
        _, dirs = supertrend_vectorized(h, l, c, ln, m)
        res = run_simulation(md, SimConfig(dirs, None, confirm_window=w), t0, t1)
        s = summarize(res)
        print(f"  {name}: eligible={s['eligible']} confirmed={s['confirmed']} "
              f"({s['conf_pct']}%) expired={s['expired']} superseded={s['superseded']} "
              f"pending_end={s['pending_end']} avg_delay={s['avg_delay_min']}min "
              f"wc_hist={s['wc_hist']}")

print(f"\n{'=' * 78}\n20M candles on 2026-10-19 (tail handling):")
for style in ("current", "tv"):
    d = candles[(style, 20)].loc["2026-10-19"]
    print(f"  {style}: last two candles {list(d.index.strftime('%H:%M'))[-2:]} "
          f"(n={len(d)} candles that day)")
