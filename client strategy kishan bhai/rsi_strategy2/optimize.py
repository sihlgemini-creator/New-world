"""Grid-search optimizer for RSI Strategy 2.

Searches: HTF timeframe, entry timeframe, HTF RSI length, entry RSI length,
entry thresholds (long >X / short <100-X). Exit is always RSI crossing 50
(symmetrical), trend filter always HTF RSI >/< 50. Direction alternation ON.

Run: python -m rsi_strategy2.optimize
Output: rsi_strategy2/output/optimization_results.csv (sorted by net P&L)
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from .rsi import wilder_rsi
from .backtest import load_ohlc

DATA_DIR = "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M"
OUT = "rsi_strategy2/output/optimization_results.csv"

# Grid definition
HTF_TFS = [5, 10, 15, 20, 30]
ENTRY_TFS = [1, 2, 3, 5]
HTF_RSI_LENS = [7, 9, 14]
ENTRY_RSI_LENS = [7, 14, 21]
ENTRY_BANDS = [(55, 45), (60, 40), (65, 35)]  # (long entry >, short entry <)
EXIT_LEVEL = 50.0
TREND_LEVEL = 50.0
SLIPPAGE = 0.5
BROKERAGE = 40.0


def load_tf(tf: int) -> pd.DataFrame:
    df = load_ohlc(os.path.join(DATA_DIR, f"NIFTY_SPOT_{tf}M_2024_2026.csv"), "Datetime")
    df["close_time"] = df["Datetime"] + pd.Timedelta(minutes=tf)
    return df


def fast_backtest(times3, opens3, rsi3, rsi15_at, long_band, short_band):
    """Pure-python state machine over numpy arrays. Direction alternation ON.
    Returns (trades, net_pnl, wins, longs, shorts)."""
    n = len(times3)
    pos = 0  # 0 flat, 1 long, -1 short
    last_closed = 0  # 0 none, 1 long, -1 short
    entry_price = 0.0
    pending = 0  # +1 enter long, -1 enter short, +2 exit long, -2 exit short
    trades = wins = longs = shorts = 0
    net = 0.0
    cum = peak = max_dd = 0.0
    for i in range(n):
        # fill pending at this open
        if pending:
            o = opens3[i]
            if pending == 1:
                pos = 1; entry_price = o + SLIPPAGE
            elif pending == -1:
                pos = -1; entry_price = o - SLIPPAGE
            else:
                if pos == 1:
                    pnl = (o - SLIPPAGE) - entry_price
                    longs += 1
                else:
                    pnl = entry_price - (o + SLIPPAGE)
                    shorts += 1
                net += pnl - BROKERAGE
                trades += 1
                if pnl - BROKERAGE > 0: wins += 1
                cum += pnl - BROKERAGE
                if cum > peak: peak = cum
                dd = peak - cum
                if dd > max_dd: max_dd = dd
                last_closed = pos
                pos = 0
            pending = 0
        r3 = rsi3[i]
        r15 = rsi15_at[i]
        if np.isnan(r3) or np.isnan(r15):
            continue
        if pos == 1:
            if r3 < EXIT_LEVEL:
                pending = 2
        elif pos == -1:
            if r3 > EXIT_LEVEL:
                pending = -2
        else:
            if r15 > TREND_LEVEL and r3 > long_band and last_closed != 1:
                pending = 1
            elif r15 < TREND_LEVEL and r3 < short_band and last_closed != -1:
                pending = -1
    return trades, net, wins, longs, shorts, max_dd


def main():
    t0 = time.time()
    combos = []
    for htf, etf in itertools.product(HTF_TFS, ENTRY_TFS):
        if htf <= etf:
            continue
        for hl, el, (lb, sb) in itertools.product(HTF_RSI_LENS, ENTRY_RSI_LENS, ENTRY_BANDS):
            combos.append((htf, etf, hl, el, lb, sb))
    print(f"{len(combos)} combinations")

    # Preload + cache RSI per (tf, length)
    tf_data = {}
    for tf in sorted(set(HTF_TFS) | set(ENTRY_TFS)):
        tf_data[tf] = load_tf(tf)
        print(f"loaded {tf}M: {len(tf_data[tf])} candles")
    rsi_cache = {}
    for tf in tf_data:
        for L in sorted(set(HTF_RSI_LENS) | set(ENTRY_RSI_LENS)):
            rsi_cache[(tf, L)] = wilder_rsi(tf_data[tf]["Close"], L).values

    results = []
    done = 0
    for htf, etf, hl, el, lb, sb in combos:
        e = tf_data[etf]; h = tf_data[htf]
        rsi3 = rsi_cache[(etf, el)]
        rsi15 = rsi_cache[(htf, hl)]
        # align: latest htf candle with close_time <= entry close_time
        idx = pd.Series(h["close_time"].values).searchsorted(e["close_time"].values, side="right") - 1
        rsi15_at = np.where(idx >= 0, rsi15[np.clip(idx, 0, None)], np.nan)
        trades, net, wins, longs, shorts, max_dd = fast_backtest(
            e["close_time"].values, e["Open"].values, rsi3, rsi15_at, lb, sb)
        results.append({
            "htf_tf": htf, "entry_tf": etf, "htf_rsi_len": hl, "entry_rsi_len": el,
            "long_entry_above": lb, "short_entry_below": sb,
            "trades": trades, "longs": longs, "shorts": shorts,
            "win_rate_pct": round(100 * wins / trades, 2) if trades else 0,
            "net_pnl": round(net, 2), "max_drawdown": round(max_dd, 2),
            "avg_pnl_per_trade": round(net / trades, 2) if trades else 0,
        })
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(combos)} ({time.time()-t0:.0f}s)")

    res = pd.DataFrame(results).sort_values("net_pnl", ascending=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nTop 15 by net P&L:\n{res.head(15).to_string(index=False)}")
    print(f"\nSaved -> {OUT}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
