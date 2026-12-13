"""Grid optimize SL/TP for ALTERNATING VI+ST signals, fixed 0.10 lot,
under new prop rules: $5K, P1 +$500, P2 +$400, max loss -$600, daily -$200.
0.10 lot = $10 per $1 move => SL$ = risk/10. Daily stop buffer -$180.
"""

import numpy as np
import pandas as pd
from analyze_tf_comparison import load_1m, resample, supertrend

LOT = 10.0          # $ per $1 move (0.10 lot = 10 oz)
COST_PTS = 0.40     # spread+comm per trade in points
MAX_BARS = 96
DAY_STOP = -180.0
T1, T2, MAXL, DAILY = 500.0, 400.0, -600.0, -200.0

df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

signals = []
for i in range(1, n):
    co, cc = c[i-1], c[i]; oo, oc = o[i-1], o[i]
    ph, pl = h[i-1], l[i-1]; ch_, cl = h[i], l[i]
    dirs = []
    if oc > co and cl <= ph and cc > oc and co > oo:
        dirs.append(("BUY", float(oc), float(co)))
    if oc < co and ch_ >= pl and cc < oc and co < oo:
        dirs.append(("SELL", float(co), float(oc)))
    for d, top, bot in dirs:
        s = i + 1
        if s >= n: continue
        hh, ll, cc_ = h[s:], l[s:], c[s:]
        if d == "BUY":
            mit = np.where(ll <= bot)[0]; tap = np.where((ll <= top) & (cc_ >= bot))[0]
        else:
            mit = np.where(hh >= top)[0]; tap = np.where((hh >= bot) & (cc_ <= top))[0]
        if len(tap) == 0: continue
        tr = tap[0]
        if len(mit) and mit[0] < tr: continue
        tb = s + tr
        std = st[tb]
        if (d == "BUY" and std != 1) or (d == "SELL" and std != -1): continue
        e_idx = tb + 1
        if e_idx >= n: continue
        e = float(o[e_idx])
        end = min(e_idx + MAX_BARS, n)
        if d == "BUY":
            fav = np.maximum.accumulate(h[e_idx:end] - e)
            adv = np.maximum.accumulate(e - l[e_idx:end])
            time_pnl = float(c[end - 1]) - e
        else:
            fav = np.maximum.accumulate(e - l[e_idx:end])
            adv = np.maximum.accumulate(h[e_idx:end] - e)
            time_pnl = e - float(c[end - 1])
        signals.append((e_idx, d, fav, adv, time_pnl))

signals.sort(key=lambda x: x[0])
trades, last = [], None
for s in signals:
    if s[1] != last:
        trades.append(s)
        last = s[1]
print(f"Alternating trades: {len(trades)}")

SL_grid = [5, 7.5, 10, 12.5, 15, 17.5]
TP_grid = [5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30]


def eval_combo(sl, tp):
    pnls = []
    for _, _, fav, adv, tpnl in trades:
        tpi = np.searchsorted(fav, tp); sli = np.searchsorted(adv, sl)
        if tpi >= len(fav) and sli >= len(adv):
            p = tpnl
        elif sli <= tpi:
            p = -sl
        else:
            p = tp
        pnls.append((p - COST_PTS) * LOT)
    return np.array(pnls)


def mc(pnls, runs=2000):
    rng = np.random.default_rng(7)
    pw = fm = fd = 0; days = []
    for _ in range(runs):
        eq = 0.0; nd = 0; ok = False
        while True:
            day = 0.0; nd += 1
            for _ in range(rng.integers(1, 7)):
                if day <= DAY_STOP: break
                p = pnls[rng.integers(0, len(pnls))]
                eq += p; day += p
                if eq <= MAXL: fm += 1; break
                if day <= DAILY: fd += 1; break
            else:
                if eq >= T1 + T2: pw += 1; days.append(nd); ok = True
                continue
            break
    return pw / runs * 100, fm / runs * 100, fd / runs * 100, (int(np.median(days)) if days else None)


rows = []
for sl in SL_grid:
    for tp in TP_grid:
        P = eval_combo(sl, tp)
        wins = P > 0
        pf = P[P > 0].sum() / -P[P < 0].sum() if (P < 0).any() else np.inf
        rows.append({"SL": sl, "TP": tp, "RR": round(tp/sl, 2),
                     "risk$": sl*LOT, "win%": round(wins.mean()*100, 1),
                     "avg$/trade": round(P.mean(), 2), "total$": round(P.sum(), 0),
                     "PF": round(pf, 2)})

res = pd.DataFrame(rows).sort_values("avg$/trade", ascending=False)
print("\nTOP 10 by avg $/trade (0.10 lot, after cost):")
print(res.head(10).to_string(index=False))

print("\nMonte Carlo pass-rate on top 6 combos (target $900, max -$600, daily -$200):")
for _, r in res.head(6).iterrows():
    P = eval_combo(r.SL, r.TP)
    pw, fm, fd, md = mc(P)
    print(f"SL {r.SL:>4} / TP {r.TP:<4} RR {r.RR:<4}: pass {pw:.1f}% | fail-max {fm:.1f}% | "
          f"fail-daily {fd:.1f}% | median {md} days")

res.to_csv("alternating_sl_tp_grid_0.10lot.csv", index=False)
print("\n[OK] Saved alternating_sl_tp_grid_0.10lot.csv")
