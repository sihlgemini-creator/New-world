"""Backtest: VI tap + Supertrend(10,3) confirmed signals on 15m (2025-2026).
Entry = next bar open. SL = $7.5, TP = $12. Conservative: if a bar touches
both SL and TP, it counts as SL. Time-exit at 24h (close) if neither hit."""

import numpy as np
import pandas as pd
from analyze_tf_comparison import load_1m, resample, supertrend

SL = 15.0
TP = 12.0
MAX_BARS = 96  # 24h on 15m

df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

zones = signals = 0
results = []  # (direction, pnl, outcome, bars_held)

for i in range(1, n):
    co, cc = c[i-1], c[i]; oo, oc = o[i-1], o[i]
    ph, pl = h[i-1], l[i-1]; ch_, cl = h[i], l[i]
    dirs = []
    if oc > co and cl <= ph and cc > oc and co > oo:
        dirs.append(("bull", float(oc), float(co)))
    if oc < co and ch_ >= pl and cc < oc and co < oo:
        dirs.append(("bear", float(co), float(oc)))
    for d, top, bot in dirs:
        zones += 1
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
        signals += 1
        e_idx = tb + 1
        if e_idx >= n: continue
        e = float(o[e_idx])
        if d == "bull":
            sl_p, tp_p = e - SL, e + TP
        else:
            sl_p, tp_p = e + SL, e - TP

        end = min(e_idx + MAX_BARS, n)
        outcome, pnl, bars_held = "TIME", None, end - e_idx
        for j in range(e_idx, end):
            hit_sl = (l[j] <= sl_p) if d == "bull" else (h[j] >= sl_p)
            hit_tp = (h[j] >= tp_p) if d == "bull" else (l[j] <= tp_p)
            if hit_sl and hit_tp:
                outcome, pnl, bars_held = "SL", -SL, j - e_idx + 1
                break
            if hit_sl:
                outcome, pnl, bars_held = "SL", -SL, j - e_idx + 1
                break
            if hit_tp:
                outcome, pnl, bars_held = "TP", TP, j - e_idx + 1
                break
        else:
            exit_p = float(c[end - 1])
            pnl = (exit_p - e) if d == "bull" else (e - exit_p)
            outcome = "TIME"
        results.append((d, pnl, outcome, bars_held))

r = pd.DataFrame(results, columns=["dir", "pnl", "outcome", "bars"])
r["pnl_net"] = r["pnl"] - 0.0  # add spread/cost here if desired

print("\n" + "=" * 80)
print(f"BACKTEST: SL=${SL}  TP=${TP}  (15m, 2025-2026, VI tap + Supertrend filter)")
print("=" * 80)
print(f"Zones detected:      {zones:,}")
print(f"Confirmed signals:   {signals:,}")
print(f"Trades taken:        {len(r):,}")
print("-" * 80)
tp_n = (r.outcome == "TP").sum()
sl_n = (r.outcome == "SL").sum()
tm_n = (r.outcome == "TIME").sum()
print(f"TP hits ({TP}$):     {tp_n:,} ({tp_n/len(r)*100:.1f}%)")
print(f"SL hits (-{SL}$):    {sl_n:,} ({sl_n/len(r)*100:.1f}%)")
print(f"Time-exit (24h):     {tm_n:,} ({tm_n/len(r)*100:.1f}%)  avg pnl ${r[r.outcome=='TIME'].pnl.mean():.2f}")
print("-" * 80)
gross = r.pnl.sum()
avg = r.pnl.mean()
win = (r.pnl > 0).mean() * 100
g = r[r.pnl > 0].pnl.sum(); lo = -r[r.pnl < 0].pnl.sum()
print(f"Win rate (pnl>0):    {win:.1f}%")
print(f"Avg pnl / trade:     ${avg:.2f}")
print(f"Total pnl:           ${gross:,.0f} over {len(r)} trades")
print(f"Profit factor:       {g/lo:.2f}" if lo > 0 else "")
print(f"Avg bars held:       {r.bars.mean():.1f} ({r.bars.mean()*15/60:.1f} hours)")
print("-" * 80)
for d, lab in (("bull", "BUY"), ("bear", "SELL")):
    rd = r[r.dir == d]
    print(f"{lab}: n={len(rd):,} win%={(rd.pnl>0).mean()*100:.1f} avg=${rd.pnl.mean():.2f} total=${rd.pnl.sum():,.0f}")
print("=" * 80)
print("\nNote: assumes zero spread/commission. XAUUSD typical round cost ~$0.30-0.50/trade")
print(f"-> with $0.40 cost: total = ${gross - 0.40*len(r):,.0f}, avg = ${avg-0.40:.2f}/trade")
