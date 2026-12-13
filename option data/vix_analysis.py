"""Relate both futures strategies to India VIX.

Trades tagged by the VIX level at 09:15 on the trade's entry date.
Buckets: <12, 12-14, 14-16, 16-20, 20-25, 25+
"""
import pandas as pd
import numpy as np

v = pd.read_csv(r"E:\option data\INDIA VIX_minute.csv", parse_dates=["date"])
v = v.sort_values("date")
v["d"] = v.date.dt.date
open09 = v[v.date.dt.strftime("%H:%M") == "09:15"].set_index("d")["open"]
daily_close = v.groupby("d")["close"].last()
vix = pd.DataFrame({"open": open09, "close": daily_close}).dropna()

BUCKETS = [(0, 12), (12, 14), (14, 16), (16, 20), (20, 25), (25, 100)]

def analyze(trades_csv, name, date_col, pnl_col, net_col=None):
    t = pd.read_csv(trades_csv)
    if "date" in t.columns:
        t["d"] = pd.to_datetime(t["date"].astype(str) + " " + t[date_col].astype(str)).dt.date
    else:
        t["d"] = pd.to_datetime(t[date_col]).dt.date
    t["vix"] = t["d"].map(vix["open"])
    missing = int(t.vix.isna().sum())
    t = t.dropna(subset=["vix"])
    print(f"\n===== {name} =====  ({len(t)} trades, {missing} without VIX)")
    print(f"{'VIX':>10} {'days':>5} {'trades':>7} {'win%':>7} {'net pts':>10} {'avg/tr':>8} {'PF':>6}")
    tot_net = t[pnl_col].sum() if net_col is None else t[net_col].sum()
    for lo, hi in BUCKETS:
        b = t[(t.vix >= lo) & (t.vix < hi)]
        if not len(b):
            continue
        pnl = b[pnl_col]
        w = pnl[pnl > 0].sum()
        l = -pnl[pnl <= 0].sum()
        pf = w / l if l > 0 else np.inf
        print(f"{lo:>4}-{hi if hi<100 else '':<3} {b.d.nunique():>5} {len(b):>7} "
              f"{(pnl>0).mean()*100:>6.1f}% {pnl.sum():>10.1f} {pnl.mean():>8.2f} {pf:>6.2f}")
    print(f"{'ALL':>10} {t.d.nunique():>5} {len(t):>7} {(t[pnl_col]>0).mean()*100:>6.1f}% "
          f"{t[pnl_col].sum():>10.1f} {t[pnl_col].mean():>8.2f}")
    # monthly-style: low vs high vix split
    med = t.vix.median()
    lo = t[t.vix < med]
    hi = t[t.vix >= med]
    for lbl, g in (("low-VIX", lo), ("high-VIX", hi)):
        pnl = g[pnl_col]
        w = pnl[pnl > 0].sum(); l = -pnl[pnl <= 0].sum()
        print(f"  {lbl:<9} (VIX{'<' if lbl=='low-VIX' else '>='}{med:.1f}): "
              f"{len(g):>4} trades, win {(pnl>0).mean()*100:.1f}%, net {pnl.sum():>9.1f}, "
              f"avg {pnl.mean():>7.2f}, PF {w/l if l>0 else np.inf:.2f}")

analyze(r"E:\option data\orb_futures_output_REAL\ORB_futures_REAL_trades_sl1.2_tp0.6.csv",
        "ORB futures (SL 1.2 / TP 0.6)", "entry_time", "pnl_pts")
analyze(r"E:\option data\orb_futures_output_REAL\ORB_240M30M_trades_sl0.8_tp0.6.csv",
        "240M_30M RSI swing (SL 0.8 / TP 0.6)", "entry_time", "pnl_pts")
