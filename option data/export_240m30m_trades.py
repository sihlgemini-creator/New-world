"""Detailed trade file for SL 0.8% / TP 0.6% on the 240M_30M RSI swing trades.

Every trade replayed through real futures 1-min data from Entry_Time to the
original signal Exit_Time. No look-ahead: Entry Price is the trade file's
Fut_Entry_Open (signal candle close -> next candle open, recorded upstream).
Levels fixed at entry; each 1-min bar's High/Low monitored; SL/TP fill at the
level, or at bar open if the bar gaps through it. Neither hit -> exit at the
original signal exit price. Charges Rs80 RT per lot (lot 65).
"""
import numpy as np
import pandas as pd

SL, TP = 0.8, 0.6
TRADES = r"E:\option data\futures_trades_config1_240M_30M.csv"
FUT = r"E:\option data\nifty continuos future data (2).csv"
OUT = rf"E:\option data\orb_futures_output_REAL\ORB_240M30M_trades_sl{SL}_tp{TP}.csv"
CHARGE = 80 / 65

trades = pd.read_csv(TRADES)
trades["Entry_Time"] = pd.to_datetime(trades["Entry_Time"])
trades["Exit_Time"] = pd.to_datetime(trades["Exit_Time"])

f = pd.read_csv(FUT, skipinitialspace=True)
f.columns = [c.strip() for c in f.columns]
f["dt"] = pd.to_datetime(f["date"].str.strip() + " " + f["time"].str.strip(),
                         format="%d-%m-%Y %H:%M", errors="coerce")
f = f.dropna(subset=["dt"]).sort_values("dt").set_index("dt")
for c in ("open", "high", "low", "close"):
    f[c] = pd.to_numeric(f[c], errors="coerce")

rows = []
for tid, t in trades.iterrows():
    side = 1 if t["Side"].upper() == "BUY" else -1
    entry = float(t["Fut_Entry_Open"])
    sl_p = entry * (1 - SL / 100.0) if side == 1 else entry * (1 + SL / 100.0)
    tp_p = entry * (1 + TP / 100.0) if side == 1 else entry * (1 - TP / 100.0)
    seg = f.loc[t["Entry_Time"]:t["Exit_Time"]]
    h, l, o = seg["high"].to_numpy(), seg["low"].to_numpy(), seg["open"].to_numpy()
    n = len(seg)
    if side == 1:
        sl_hit, tp_hit = l <= sl_p, h >= tp_p
    else:
        sl_hit, tp_hit = h >= sl_p, l <= tp_p
    i_sl = int(np.argmax(sl_hit)) if sl_hit.any() else n + 1
    i_tp = int(np.argmax(tp_hit)) if tp_hit.any() else n + 1
    i = min(i_sl, i_tp)
    if i > n:
        exit_p, why, exit_ts = float(t["Fut_Exit_Open"]), "SIGNAL_EXIT", t["Exit_Time"]
        bars = n
    elif i == i_sl:
        exit_p = o[i] if (o[i] <= sl_p if side == 1 else o[i] >= sl_p) else sl_p
        why, exit_ts, bars = "SL", seg.index[i], i + 1
    else:
        exit_p = o[i] if (o[i] >= tp_p if side == 1 else o[i] <= tp_p) else tp_p
        why, exit_ts, bars = "TP", seg.index[i], i + 1
    pnl = side * (exit_p - entry)
    mae = float(min((l[:bars] - entry) * side)) if n else 0.0
    mfe = float(max((h[:bars] - entry) * side)) if n else 0.0
    rows.append({"trade_id": tid + 1, "side": "LONG" if side == 1 else "SHORT",
                 "entry_time": t["Entry_Time"], "entry_price": round(entry, 2),
                 "sl_price": round(sl_p, 2), "tp_price": round(tp_p, 2),
                 "exit_time": exit_ts, "exit_price": round(exit_p, 2),
                 "exit_reason": why, "mins_held": bars,
                 "mae_pts": round(mae, 2), "mfe_pts": round(mfe, 2),
                 "pnl_pts": round(pnl, 2), "win": pnl > 0})

led = pd.DataFrame(rows)
led["pnl_pts_net"] = (led.pnl_pts - CHARGE).round(2)
led.to_csv(OUT, index=False)
print("combo SL", SL, "% TP", TP, "% | trades:", len(led),
      "| win:", round(led.win.mean(), 4), "| gross:", round(led.pnl_pts.sum(), 1),
      "| net:", round(led.pnl_pts_net.sum(), 1))
eq = led.pnl_pts_net.cumsum()
print("max DD:", round(float((eq.cummax() - eq).max()), 1))
print("exits:", led.exit_reason.value_counts().to_dict())
print(led.head(6).to_string(index=False))
print("saved:", OUT)
