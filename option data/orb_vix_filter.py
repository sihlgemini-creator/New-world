"""VIX-filtered ORB futures: naked + hedge-10, SL 1.2 / TP 0.6.

Filter: REMOVE trades entered with VIX in [12,14) or >= 20.
(kept: VIX < 12, VIX 14-20; trades without VIX data are dropped)
"""
import pandas as pd
import numpy as np

D = r"E:\option data\orb_futures_output_REAL"

def add_vix(t):
    v = pd.read_csv(r"E:\option data\INDIA VIX_minute.csv", parse_dates=["date"])
    v["d"] = v.date.dt.date
    vix = v[v.date.dt.strftime("%H:%M") == "09:15"].groupby("d")["open"].first()
    if "vix_open" in t.columns:
        t = t.drop(columns=["vix_open"])
    d = pd.to_datetime(t["date"].astype(str) + " " + t["entry_time"].astype(str)).dt.date
    t.insert(1, "vix_open", d.map(vix))
    return t

def stats(df, pnl_col, charge, lbl):
    pnl = df[pnl_col] - charge
    eq = pnl.cumsum()
    dd = float((eq.cummax() - eq).max())
    w = df.loc[df[pnl_col] > 0, pnl_col]
    l = df.loc[df[pnl_col] <= 0, pnl_col]
    pf = w.sum() / -l.sum() if l.sum() < 0 else np.inf
    rr = w.mean() / -l.mean() if len(l) and l.mean() < 0 else np.inf
    print(f"{lbl:<40} n={len(df):>3} | win {100*(df[pnl_col]>0).mean():5.1f}% | net {pnl.sum():8.1f} "
          f"| avg {pnl.mean():7.2f} | DD {dd:7.1f} | RR {rr:.2f} | PF {pf:.2f}")
    return dd

for name, f, pnl_col, charge in [
    ("NAKED (SL1.2/TP0.6)", f"{D}\\ORB_futures_REAL_trades_sl1.2_tp0.6.csv", "pnl_pts", 80/65),
    ("HEDGE-10 (SL1.2/TP0.6)", f"{D}\\ORB_futures_HEDGED_sl1.2_tp0.6_prem10.csv", "total_pnl", 4*40/65),
]:
    t = add_vix(pd.read_csv(f))
    base = t.dropna(subset=["vix_open"])
    print(f"\n===== {name} =====")
    stats(base, pnl_col, charge, "ALL (VIX-matched)")
    keep = base[(base.vix_open < 12) | ((base.vix_open >= 14) & (base.vix_open < 20))]
    stats(keep, pnl_col, charge, "REMOVED 12-14 and 20+")
    out_csv = f.replace(".csv", "_VIXfiltered.csv")
    keep.to_csv(out_csv, index=False)
    print("saved:", out_csv)
