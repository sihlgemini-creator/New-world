"""Option hedge (closest premium 15 vs 10) on 240M_30M swing trades, SL 0.8/TP 0.6.

Futures leg identical to ORB_240M30M_trades_sl0.8_tp0.6. Hedge: at entry minute
buy opposite-side option (LONG fut->PE, SHORT fut->CE), strike = closest
premium to TARGET among that day's nearest-expiry chain (offsets -3..6).
Held until futures exit; exit value = same strike's Close at exit minute
(exit day chain). Charges: futures RT + option RT = Rs160/lot (2.46 pts).
"""
import numpy as np
import pandas as pd
import os

SL, TP = 0.8, 0.6
TRADES = r"E:\option data\futures_trades_config1_240M_30M.csv"
FUT = r"E:\option data\nifty continuos future data (2).csv"
STRIKES_DIR = r"E:\option data\opt_cache_strikes"
CHARGE = 4 * 40.0 / 65.0

trades = pd.read_csv(TRADES)
trades["Entry_Time"] = pd.to_datetime(trades["Entry_Time"])
trades["Exit_Time"] = pd.to_datetime(trades["Exit_Time"])

f = pd.read_csv(FUT, skipinitialspace=True)
f.columns = [c.strip() for c in f.columns]
f["dt"] = pd.to_datetime(f["date"].str.strip() + " " + f["time"].str.strip(),
                         format="%d-%m-%Y %H:%M", errors="coerce")
f = f.dropna(subset=["dt"]).sort_values("dt").set_index("dt")
for c in ("open", "high", "low"):
    f[c] = pd.to_numeric(f[c], errors="coerce")

_chain_cache = {}
def chain(date):
    if date not in _chain_cache:
        fp = os.path.join(STRIKES_DIR, f"strikes_1m_{date.strftime('%Y%m%d')}.parquet")
        if not os.path.exists(fp):
            _chain_cache[date] = None
        else:
            df = pd.read_parquet(fp)
            exp = df.Expiry.min()
            df = df[df.Expiry == exp]
            _chain_cache[date] = (df, exp)
    return _chain_cache[date]

def hedge_leg(side, ts, target):
    """pick strike at entry; return (strike, entry_prem) or None."""
    cd = chain(ts.date())
    if cd is None:
        return None
    d, exp = cd
    sub = d[d.Option_Type == side]
    if sub.empty:
        return None
    row = sub[(sub.min_dt == ts)]
    if row.empty:
        row = sub[sub.min_dt <= ts].groupby(["Strike"]).tail(1)
    best, best_prem = None, None
    for strike, g in sub.groupby("Strike"):
        g2 = g[g.min_dt <= ts]
        if g2.empty:
            continue
        prem = float(g2.iloc[-1]["Open"])
        if best is None or abs(prem - target) < abs(best_prem - target):
            best, best_prem = strike, prem
    return (best, best_prem, exp) if best is not None else None

def hedge_exit(side, strike, ts, fallback, exp):
    exp_dt = pd.to_datetime(exp, format="%d%b%y").date()
    if ts.date() > exp_dt:
        eod = f[f.index.date == exp_dt]
        if eod.empty:
            return fallback
        fut_close = float(eod.iloc[-1]["close"])
        if side == "PE":
            return max(float(strike) - fut_close, 0.0)
        return max(fut_close - float(strike), 0.0)
    cd = chain(ts.date())
    if cd is None:
        return fallback
    d, _ = cd
    sub = d[(d.Option_Type == side) & (d.Strike == strike)]
    if sub.empty:
        return fallback
    sub = sub[sub.min_dt <= ts]
    if sub.empty:
        return fallback
    return float(sub.iloc[-1]["Close"])

def fut_exit(side, entry, sl_p, tp_p, t):
    seg = f.loc[:t["Exit_Time"]]
    seg = seg[seg.index >= t["Entry_Time"]]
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
        return float(t["Fut_Exit_Open"]), t["Exit_Time"], "SIGNAL_EXIT"
    if i == i_sl:
        p = o[i] if (o[i] <= sl_p if side == 1 else o[i] >= sl_p) else sl_p
        return p, seg.index[i], "SL"
    p = o[i] if (o[i] >= tp_p if side == 1 else o[i] <= tp_p) else tp_p
    return p, seg.index[i], "TP"

def run(target):
    rows = []
    for _, t in trades.iterrows():
        side = 1 if t["Side"].upper() == "BUY" else -1
        entry = float(t["Fut_Entry_Open"])
        sl_p = entry * (1 - SL / 100.0) if side == 1 else entry * (1 + SL / 100.0)
        tp_p = entry * (1 + TP / 100.0) if side == 1 else entry * (1 - TP / 100.0)
        fx, fxt, why = fut_exit(side, entry, sl_p, tp_p, t)
        fut_pnl = side * (fx - entry)
        hside = "PE" if side == 1 else "CE"
        leg = hedge_leg(hside, t["Entry_Time"], target)
        if leg:
            strike, h_entry, exp = leg
            h_exit = hedge_exit(hside, strike, fxt, h_entry, exp)
            hedge_pnl = h_exit - h_entry
        else:
            strike, h_entry, h_exit, hedge_pnl = None, np.nan, np.nan, 0.0
        total = fut_pnl + hedge_pnl
        rows.append({"trade_id": len(rows) + 1,
                     "side": "LONG" if side == 1 else "SHORT",
                     "entry_time": t["Entry_Time"], "entry_price": entry,
                     "sl_price": round(sl_p, 2), "tp_price": round(tp_p, 2),
                     "fut_exit_time": fxt, "fut_exit_price": round(fx, 2),
                     "exit_reason": why,
                     "hedge_type": hside if leg else None,
                     "hedge_strike": strike,
                     "hedge_prem_in": round(h_entry, 2) if leg else np.nan,
                     "hedge_prem_out": round(h_exit, 2) if leg else np.nan,
                     "fut_pnl": round(fut_pnl, 2), "hedge_pnl": round(hedge_pnl, 2),
                     "total_pnl": round(total, 2), "win": total > 0})
    df = pd.DataFrame(rows)
    net = df.total_pnl - CHARGE
    eq = net.cumsum()
    dd = float((eq.cummax() - eq).max())
    w = df.loc[df.total_pnl > 0, "total_pnl"].sum()
    lo = -df.loc[df.total_pnl <= 0, "total_pnl"].sum()
    print(f"--- hedge target Rs{target} ---")
    print("trades:", len(df), "| win:", round(float((df.total_pnl > 0).mean()), 4),
          "| fut:", round(df.fut_pnl.sum(), 1), "| hedge:", round(df.hedge_pnl.sum(), 1),
          "| net:", round(float(net.sum()), 1), "| DD:", round(dd, 1),
          "| PF:", round(w / lo, 2) if lo > 0 else None)
    print("avg prem paid:", round(float(df.hedge_prem_in.mean()), 1),
          "| exits:", df.exit_reason.value_counts().to_dict(),
          "| missing hedge:", int(df.hedge_strike.isna().sum()))
    if target == 15.0:
        out = r"E:\option data\orb_futures_output_REAL\ORB_240M30M_HEDGE15_trades.csv"
        df["pnl_net"] = (df.total_pnl - CHARGE).round(2)
        df.to_csv(out, index=False)
        print("saved:", out)
    return df

print("baseline naked SL0.8/TP0.6: net +4965.9, DD 1774.5, PF 1.35")
run(15.0)
run(10.0)
