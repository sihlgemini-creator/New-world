"""Stage-2 fine RSI-length scan.

Takes the top N combos from optimization_v2.csv (tf pair + bands + exit),
then scans RSI lengths 5..25 for both HTF and entry RSI on each.

Run: python -m rsi_strategy2.optimize3
Output: rsi_strategy2/output/optimization_v3_fine_rsi.csv
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from .rsi import wilder_rsi
from .backtest import load_ohlc
from .optimize2 import fast_backtest

DATA_DIR = "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M"
IN_V2 = "rsi_strategy2/output/optimization_v2.csv"
OUT = "rsi_strategy2/output/optimization_v3_fine_rsi.csv"

TOP_N = 10
RSI_LENS = list(range(5, 26))  # 5..25 inclusive, e.g. 9, 10, 12, 14, 18, 21, 25


def load_tf(tf: int) -> pd.DataFrame:
    df = load_ohlc(os.path.join(DATA_DIR, f"NIFTY_SPOT_{tf}M_2024_2026.csv"), "Datetime")
    df["close_time"] = df["Datetime"] + pd.Timedelta(minutes=tf)
    return df


def main():
    t0 = time.time()
    top = pd.read_csv(IN_V2).head(TOP_N)
    tf_data, rsi_cache = {}, {}

    def get_rsi(tf, L):
        if tf not in tf_data:
            tf_data[tf] = load_tf(tf)
        if (tf, L) not in rsi_cache:
            rsi_cache[(tf, L)] = wilder_rsi(tf_data[tf]["Close"], L).values
        return rsi_cache[(tf, L)]

    results = []
    for _, c in top.iterrows():
        htf, etf = int(c.htf_tf), int(c.entry_tf)
        lb, sb = c.long_entry_above, c.short_entry_below
        lx, sx = c.long_exit_below, c.short_exit_above
        if etf not in tf_data:
            tf_data[etf] = load_tf(etf)
        if htf not in tf_data:
            tf_data[htf] = load_tf(htf)
        e = tf_data[etf]
        h = tf_data[htf]
        idx = pd.Series(h["close_time"].values).searchsorted(
            e["close_time"].values, side="right") - 1
        opens = e["Open"].values
        for hl, el in itertools.product(RSI_LENS, RSI_LENS):
            rsi3 = get_rsi(etf, el)
            rsi15 = get_rsi(htf, hl)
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
        print(f"combo {htf}/{etf} bands {lb}/{sb} exit {lx}/{sx} scanned "
              f"({time.time()-t0:.0f}s)")

    res = pd.DataFrame(results).sort_values("net_pnl", ascending=False)
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    print(f"\nTop 20 overall:\n{res.head(20).to_string(index=False)}")
    print(f"\nprofitable: {(res.net_pnl > 0).sum()} / {len(res)}")
    print(f"Saved -> {OUT} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
