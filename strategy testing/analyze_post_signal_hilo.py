"""After confirmed VI+ST signal: distribution of how far price moves
UP (favorable high) and DOWN (adverse low) from entry, per time window.
15m timeframe, 2025-2026 data, valid trades only."""

import numpy as np
import pandas as pd
from analyze_tf_comparison import load_1m, resample, supertrend


def percentiles(name, arr):
    arr = np.array(arr)
    if len(arr) == 0:
        print(f"  {name}: none")
        return
    p = np.percentile(arr, [10, 25, 50, 75, 90, 95])
    print(f"  {name}: n={len(arr):,} avg=${arr.mean():.2f} | p10=${p[0]:.2f} p25=${p[1]:.2f} "
          f"p50=${p[2]:.2f} p75=${p[3]:.2f} p90=${p[4]:.2f} p95=${p[5]:.2f}")


df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

windows = {"30m": 2, "1h": 4, "2h": 8, "4h": 16, "24h": 96}
stats = {d: {w: {"fav": [], "adv": []} for w in windows} for d in ("bull", "bear")}
zones = valid = 0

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
        valid += 1
        e_idx = tb + 1
        if e_idx >= n: continue
        e = float(o[e_idx])
        for w, nb in windows.items():
            end = min(e_idx + nb, n)
            if d == "bull":
                fav = float(np.max(h[e_idx:end])) - e
                adv = e - float(np.min(l[e_idx:end]))
            else:
                fav = e - float(np.min(l[e_idx:end]))
                adv = float(np.max(h[e_idx:end])) - e
            stats[d][w]["fav"].append(fav)
            stats[d][w]["adv"].append(adv)

print(f"\nZones: {zones:,} | Valid VI+ST signals: {valid:,}")
for d, label in (("bull", "BUY (bull VI tap + ST up)"), ("bear", "SELL (bear VI tap + ST down)")):
    print(f"\n{'='*80}\n{label}\n{'='*80}")
    for w in windows:
        print(f"[{w} after entry]")
        percentiles("  FAVOURABLE (move in trade direction)", stats[d][w]["fav"])
        percentiles("  ADVERSE    (move against the trade) ", stats[d][w]["adv"])
