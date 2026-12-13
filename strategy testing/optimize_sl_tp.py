"""Grid optimization of SL/TP for VI+Supertrend signals, 15m 2025-2026.

For each confirmed signal we precompute the running favorable/adverse
excursion arrays, then evaluate every (SL, TP) combo with searchsorted.
Cost assumed $0.40/trade. Same-bar SL+TP touch counts as SL (conservative)."""

import numpy as np
import pandas as pd
from analyze_tf_comparison import load_1m, resample, supertrend

MAX_BARS = 96  # 24h
COST = 0.40

df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

trades = []  # (dir, fav_run, adv_run, time_pnl)

for i in range(1, n):
    co, cc = c[i-1], c[i]; oo, oc = o[i-1], o[i]
    ph, pl = h[i-1], l[i-1]; ch_, cl = h[i], l[i]
    dirs = []
    if oc > co and cl <= ph and cc > oc and co > oo:
        dirs.append(("bull", float(oc), float(co)))
    if oc < co and ch_ >= pl and cc < oc and co < oo:
        dirs.append(("bear", float(co), float(oc)))
    for d, top, bot in dirs:
        s = i + 1
        if s >= n: continue
        hh, ll, cc_ = h[s:], l[s:], c[s:]
        if d == "bull":
            mit = np.where(ll <= bot)[0]; tap = np.where((ll <= top) & (cc_ >= bot))[0]
        else:
            mit = np.where(hh >= top)[0]; tap = np.where((hh >= bot) & (cc_ <= top))[0]
        if len(tap) == 0: continue
        tr = tap[0]
        if len(mit) and mit[0] < tr: continue
        tb = s + tr
        std = st[tb]
        if (d == "bull" and std != 1) or (d == "bear" and std != -1): continue
        e_idx = tb + 1
        if e_idx >= n: continue
        e = float(o[e_idx])
        end = min(e_idx + MAX_BARS, n)
        if d == "bull":
            fav = np.maximum.accumulate(h[e_idx:end] - e)
            adv = np.maximum.accumulate(e - l[e_idx:end])
            time_pnl = float(c[end - 1]) - e
        else:
            fav = np.maximum.accumulate(e - l[e_idx:end])
            adv = np.maximum.accumulate(h[e_idx:end] - e)
            time_pnl = e - float(c[end - 1])
        trades.append((d, fav, adv, time_pnl))

print(f"Signals: {len(trades)}")

SL_grid = [5, 7.5, 10, 12.5, 15, 17.5, 20, 25]
TP_grid = [5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30]

rows = []
for sl in SL_grid:
    for tp in TP_grid:
        pnls = []
        for d, fav, adv, tp_time in trades:
            tpi = np.searchsorted(fav, tp)
            sli = np.searchsorted(adv, sl)
            L = len(fav)
            if tpi >= L and sli >= L:
                pnl = tp_time
            elif sli <= tpi:  # includes same-bar -> conservative SL
                pnl = -sl
            else:
                pnl = tp
            pnls.append(pnl)
        pnls = np.array(pnls)
        net = pnls - COST
        wins = pnls > 0
        gross_w = pnls[pnls > 0].sum()
        gross_l = -pnls[pnls < 0].sum()
        pf = gross_w / gross_l if gross_l > 0 else np.inf
        # max drawdown on cumulative net pnl
        eq = np.cumsum(net)
        dd = np.max(np.maximum.accumulate(eq) - eq)
        rows.append({
            "SL": sl, "TP": tp, "RR": round(tp / sl, 2),
            "winrate%": round(wins.mean() * 100, 1),
            "avg_net$": round(net.mean(), 3),
            "total_net$": round(net.sum(), 0),
            "PF": round(pf, 2),
            "maxDD$": round(dd, 0),
        })

res = pd.DataFrame(rows)
res = res.sort_values("avg_net$", ascending=False)

print("\n" + "=" * 95)
print("TOP 15 COMBOS BY EXPECTANCY (after $0.40 cost) — all signals")
print("=" * 95)
print(res.head(15).to_string(index=False))

print("\n" + "=" * 95)
print("REFERENCE: the avg high/low excursions suggested SL ~ $8.5-11.5 (1h p50-p75 adverse),")
print("TP ~ $8.5-10.7 (1h p75 favourable). Checking combos near that zone:")
print("=" * 95)
ref = res[(res.SL.isin([7.5, 10, 12.5])) & (res.TP.isin([7.5, 10, 12.5]))]
print(ref.to_string(index=False))

res.to_csv("sl_tp_grid_results.csv", index=False)
print("\n[OK] Saved sl_tp_grid_results.csv")
