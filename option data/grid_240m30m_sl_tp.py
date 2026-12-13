"""SL/TP % grid (0.2-3.0, step 0.2, all 225 pairs) on the RSI swing trades
from futures_trades_config1_240M_30M.csv, replayed on real futures 1-min.

Per trade: path = 1-min bars from Entry_Time to original Exit_Time (inclusive).
Long:  SL at entry*(1-sl), TP at entry*(1+tp); Short: mirrored.
Fill convention: if bar opens beyond the level, fill at open (gap-through),
else at the level. If neither level is touched, exit at the trade's original
exit price (signal exit). Charges Rs80 RT per lot (lot 65) = 1.23 pts/trade.
Output: combo stats sorted by net P&L -> orb_futures_output_REAL/ORB_240M30M_SLTPgrid.csv
"""
import numpy as np
import pandas as pd

TRADES = r"E:\option data\futures_trades_config1_240M_30M.csv"
FUT = r"E:\option data\nifty continuos future data (2).csv"
OUT = r"E:\option data\orb_futures_output_REAL\ORB_240M30M_SLTPgrid.csv"
CHARGE = 80 / 65

trades = pd.read_csv(TRADES)
trades["Entry_Time"] = pd.to_datetime(trades["Entry_Time"])
trades["Exit_Time"] = pd.to_datetime(trades["Exit_Time"])

f = pd.read_csv(FUT, skipinitialspace=True)
f.columns = [c.strip() for c in f.columns]
f["dt"] = pd.to_datetime(f["date"].str.strip() + " " + f["time"].str.strip(),
                         format="%d-%m-%Y %H:%M", errors="coerce")
f = f.dropna(subset=["dt"]).sort_values("dt")
for c in ("open", "high", "low"):
    f[c] = pd.to_numeric(f[c], errors="coerce")

# pre-slice per-trade 1-min paths
paths = []
for _, t in trades.iterrows():
    seg = f[(f.dt >= t["Entry_Time"]) & (f.dt <= t["Exit_Time"])]
    paths.append({"side": 1 if t["Side"].upper() == "BUY" else -1,
                  "entry": float(t["Fut_Entry_Open"]),
                  "sig_exit": float(t["Fut_Exit_Open"]),
                  "h": seg["high"].to_numpy(), "l": seg["low"].to_numpy(),
                  "o": seg["open"].to_numpy(), "n": len(seg)})
print(f"trades: {len(paths)}  (empty paths: {sum(1 for p in paths if p['n']==0)})")

vals = [round(x * 0.2, 1) for x in range(1, 16)]
rows = []
for sl in vals:
    for tp in vals:
        pnls = []
        for p in paths:
            if p["n"] == 0:
                pnls.append(p["side"] * (p["sig_exit"] - p["entry"]))
                continue
            e = p["entry"]
            if p["side"] == 1:
                sl_l, tp_l = e * (1 - sl / 100.0), e * (1 + tp / 100.0)
                sl_hit = p["l"] <= sl_l
                tp_hit = p["h"] >= tp_l
            else:
                sl_l, tp_l = e * (1 + sl / 100.0), e * (1 - tp / 100.0)
                sl_hit = p["h"] >= sl_l
                tp_hit = p["l"] <= tp_l
            i_sl = np.argmax(sl_hit) if sl_hit.any() else p["n"] + 1
            i_tp = np.argmax(tp_hit) if tp_hit.any() else p["n"] + 1
            i = min(i_sl, i_tp)
            if i > p["n"]:
                exit_p = p["sig_exit"]
            elif i == i_sl:
                o = p["o"][i]
                exit_p = o if (o <= sl_l if p["side"] == 1 else o >= sl_l) else sl_l
            else:
                o = p["o"][i]
                exit_p = o if (o >= tp_l if p["side"] == 1 else o <= tp_l) else tp_l
            pnls.append(p["side"] * (exit_p - e))
        pnls = np.array(pnls)
        net = pnls - CHARGE
        eq = np.cumsum(net)
        dd = float((np.maximum.accumulate(eq) - eq).max())
        wins = pnls > 0
        w = pnls[wins].sum()
        lo = -pnls[~wins].sum()
        rows.append({"sl_pct": sl, "tp_pct": tp, "trades": len(pnls),
                     "win_rate": round(float(wins.mean()), 4),
                     "gross_pnl_pts": round(float(pnls.sum()), 1),
                     "net_pnl_pts": round(float(net.sum()), 1),
                     "max_dd_pts": round(dd, 1),
                     "profit_factor": round(w / lo, 2) if lo > 0 else np.inf})

res = pd.DataFrame(rows).sort_values("net_pnl_pts", ascending=False)
res.to_csv(OUT, index=False)
print("\n=== TOP 15 ===")
print(res.head(15).to_string(index=False))
print("\nbig-SL/small-TP (sl>tp) top 8:")
print(res[res.sl_pct > res.tp_pct].head(8).to_string(index=False))
print("\nsaved:", OUT)
