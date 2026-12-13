"""Exhaustive optimizer v2 for RSI Strategy 2.

Searches ALL timeframe pairs (entry 1M..60M, HTF up to 240M, HTF >= 3x entry),
HTF RSI length, entry RSI length, entry band (55/45 .. 80/20), and exit level
(long exit <50/45/40, short exit mirrored). Trend filter HTF RSI >/< 50.
Direction alternation ON. Costs: 0.5 slippage per fill + 40 per trade.

Run: python -m rsi_strategy2.optimize2
Output: rsi_strategy2/output/optimization_v2.csv (sorted by net P&L)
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
OUT = "rsi_strategy2/output/optimization_v2.csv"

ENTRY_TFS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 60]
HTF_TFS = [3, 5, 10, 15, 20, 30, 40, 45, 60, 120, 240]
HTF_RSI_LENS = [9, 14, 21]
ENTRY_RSI_LENS = [7, 14, 21]
ENTRY_BANDS = [(55, 45), (60, 40), (65, 35), (70, 30), (75, 25), (80, 20)]
EXIT_LEVELS = [(50, 50), (45, 55), (40, 60)]  # (long exit <, short exit >)
TREND_LEVEL = 50.0
SLIPPAGE = 0.5
BROKERAGE = 40.0
MIN_RATIO = 3  # HTF must be at least 3x entry TF


def load_tf(tf: int) -> pd.DataFrame:
    df = load_ohlc(os.path.join(DATA_DIR, f"NIFTY_SPOT_{tf}M_2024_2026.csv"), "Datetime")
    df["close_time"] = df["Datetime"] + pd.Timedelta(minutes=tf)
    return df


def fast_backtest(opens3, rsi3, rsi15_at, long_band, short_band,
                  long_exit, short_exit):
    pos = 0
    last_closed = 0
    entry_price = 0.0
    pending = 0
    trades = wins = 0
    net = 0.0
    cum = peak = max_dd = 0.0
    for i in range(len(opens3)):
        if pending:
            o = opens3[i]
            if pending == 1:
                pos = 1; entry_price = o + SLIPPAGE
            elif pending == -1:
                pos = -1; entry_price = o - SLIPPAGE
            else:
                pnl = (o - SLIPPAGE) - entry_price if pos == 1 else entry_price - (o + SLIPPAGE)
                pnl -= BROKERAGE
                net += pnl
                trades += 1
                if pnl > 0: wins += 1
                cum += pnl
                if cum > peak: peak = cum
                dd = peak - cum
                if dd > max_dd: max_dd = dd
                last_closed = pos
                pos = 0
            pending = 0
        r3 = rsi3[i]
        if np.isnan(r3):
            continue
        if pos == 1:
            if r3 < long_exit: pending = 2
            continue
        if pos == -1:
            if r3 > short_exit: pending = -2
            continue
        r15 = rsi15_at[i]
        if np.isnan(r15):
            continue
        if r15 > TREND_LEVEL and r3 > long_band and last_closed != 1:
            pending = 1
        elif r15 < TREND_LEVEL and r3 < short_band and last_closed != -1:
            pending = -1
    return trades, net, wins, max_dd


def main():
    t0 = time.time()
    pairs = [(h, e) for h, e in itertools.product(HTF_TFS, ENTRY_TFS)
             if h >= MIN_RATIO * e]
    param_sets = list(itertools.product(HTF_RSI_LENS, ENTRY_RSI_LENS,
                                        ENTRY_BANDS, EXIT_LEVELS))
    print(f"{len(pairs)} TF pairs x {len(param_sets)} param sets "
          f"= {len(pairs)*len(param_sets)} runs")

    tfs = sorted(set(HTF_TFS) | set(ENTRY_TFS))
    tf_data = {}
    for tf in tfs:
        tf_data[tf] = load_tf(tf)
        print(f"loaded {tf}M: {len(tf_data[tf])}")
    rsi_cache = {}
    for tf in tfs:
        for L in sorted(set(HTF_RSI_LENS) | set(ENTRY_RSI_LENS)):
            rsi_cache[(tf, L)] = wilder_rsi(tf_data[tf]["Close"], L).values

    results = []
    done = 0
    total = len(pairs) * len(param_sets)
    for htf, etf in pairs:
        e = tf_data[etf]; h = tf_data[htf]
        idx = pd.Series(h["close_time"].values).searchsorted(
            e["close_time"].values, side="right") - 1
        opens = e["Open"].values
        for hl, el, (lb, sb), (lx, sx) in param_sets:
            rsi3 = rsi_cache[(etf, el)]
            rsi15 = rsi_cache[(htf, hl)]
            rsi15_at = np.where(idx >= 0, rsi15[np.clip(idx, 0, None)], np.nan)
            trades, net, wins, max_dd = fast_backtest(
                opens, rsi3, rsi15_at, lb, sb, lx, sx)
            results.append({
                "htf_tf": htf, "entry_tf": etf,
                "htf_rsi_len": hl, "entry_rsi_len": el,
                "long_entry_above": lb, "short_entry_below": sb,
                "long_exit_below": lx, "short_exit_above": sx,
                "trades": trades,
                "win_rate_pct": round(100 * wins / trades, 2) if trades else 0,
                "net_pnl": round(net, 2), "max_drawdown": round(max_dd, 2),
                "avg_pnl_per_trade": round(net / trades, 2) if trades else 0,
            })
            done += 1
        print(f"pair {htf}/{etf} done — {done}/{total} ({time.time()-t0:.0f}s)")

    res = pd.DataFrame(results).sort_values("net_pnl", ascending=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    print(f"\nTop 20 by net P&L:\n{res.head(20).to_string(index=False)}")
    print(f"\nprofitable combos: {(res.net_pnl > 0).sum()} / {len(res)}")
    print(f"Saved -> {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
