"""Multi-timeframe comparison: VI tap + Supertrend(10,3) filter on XAU 1m dataset.

Resamples the 1-minute data to 1m/3m/5m/10m/15m, detects Classic VI zones,
applies the Supertrend filter (bull tap valid only in ST-up, bear tap valid
only in ST-down), and compares accuracy + max favorable move per timeframe.
Bad ticks (1m bar range > $15) are removed before resampling.
"""

import glob
import time
import numpy as np
import pandas as pd


def load_1m(years=(2025, 2026)):
    files = sorted(glob.glob("XAU_Yearly_Data/XAU_1m_*.csv"))
    files = [f for f in files if any(str(y) in f for y in years)]
    dfs = []
    for f in files:
        d = pd.read_csv(f, usecols=["Date", "Open", "High", "Low", "Close"])
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df.columns = ["datetime", "open", "high", "low", "close"]
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    # bad-tick filter: a 1m gold bar wider than $15 is almost surely corrupt
    before = len(df)
    df = df[(df["high"] - df["low"]) <= 15.0].reset_index(drop=True)
    print(f"Loaded 1m: {before:,} bars, kept {len(df):,} after bad-tick filter")
    print(f"Range: {df['datetime'].min()} -> {df['datetime'].max()}")
    return df


def resample(df, minutes):
    d = df.set_index("datetime")
    rule = f"{minutes}min"
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    out = d.resample(rule).agg(agg).dropna().reset_index()
    # drop bars with gaps (sessions stitching) - keep only bars that follow the rule
    dt_diff = out["datetime"].diff().dt.total_seconds().div(60)
    out = out[(dt_diff == minutes) | (dt_diff.isna())].reset_index(drop=True)
    return out


def supertrend(highs, lows, closes, period=10, mult=3.0):
    n = len(closes)
    tr = np.empty(n)
    tr[0] = highs[0] - lows[0]
    tr[1:] = np.maximum(highs[1:] - lows[1:],
                        np.maximum(np.abs(highs[1:] - closes[:-1]),
                                   np.abs(lows[1:] - closes[:-1])))
    atr = np.empty(n)
    atr[:period] = np.nan
    atr[period] = tr[1:period + 1].mean()
    for i in range(period + 1, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    hl2 = (highs + lows) / 2.0
    fub = np.full(n, np.nan)
    flb = np.full(n, np.nan)
    trend = np.zeros(n, dtype=np.int8)
    fub[period] = hl2[period] + mult * atr[period]
    flb[period] = hl2[period] - mult * atr[period]
    trend[period] = 1 if closes[period] >= hl2[period] else -1
    for i in range(period + 1, n):
        ub = hl2[i] + mult * atr[i]
        lb = hl2[i] - mult * atr[i]
        fub[i] = ub if (ub < fub[i - 1] or closes[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb if (lb > flb[i - 1] or closes[i - 1] < flb[i - 1]) else flb[i - 1]
        if closes[i] > fub[i - 1]:
            trend[i] = 1
        elif closes[i] < flb[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    return trend


def analyze_tf(df, minutes):
    t0 = time.time()
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    n = len(df)
    st = supertrend(h, l, c)

    # bars per window: 15m, 1h, 2h, 4h, 24h
    b15 = max(1, round(15 / minutes))
    b1h = max(1, round(60 / minutes))
    b2h = max(1, round(120 / minutes))
    b4h = max(1, round(240 / minutes))
    b24 = max(1, round(1440 / minutes))

    zones = 0
    tapped = 0
    valid_n = 0
    avoid_n = 0
    fav_1h, fav_2h, fav_24 = [], [], []
    adv_1h = []
    net_2h = []
    wins_5 = 0  # 1h favorable move >= $5

    for i in range(1, n):
        co, cc = c[i - 1], c[i]
        oo, oc = o[i - 1], o[i]
        ph, pl = h[i - 1], l[i - 1]
        ch_, cl = h[i], l[i]

        dirs = []
        if oc > co and cl <= ph and cc > oc and co > oo:
            dirs.append(("bull", float(oc), float(co)))
        if oc < co and ch_ >= pl and cc < oc and co < oo:
            dirs.append(("bear", float(co), float(oc)))

        for d, top, bot in dirs:
            zones += 1
            s = i + 1
            if s >= n:
                continue
            hh, ll, cc_ = h[s:], l[s:], c[s:]
            if d == "bull":
                mit = np.where(ll <= bot)[0]
                tap = np.where((ll <= top) & (cc_ >= bot))[0]
            else:
                mit = np.where(hh >= top)[0]
                tap = np.where((hh >= bot) & (cc_ <= top))[0]
            if len(tap) == 0:
                continue
            tr = tap[0]
            if len(mit) and mit[0] < tr:
                continue
            tb = s + tr
            # supertrend filter
            std = st[tb]
            if d == "bull" and std != 1:
                avoid_n += 1
                continue
            if d == "bear" and std != -1:
                avoid_n += 1
                continue
            tapped += 1
            valid_n += 1
            e_idx = tb + 1
            if e_idx >= n:
                continue
            e = float(o[e_idx])
            end1 = min(e_idx + b1h, n)
            end2 = min(e_idx + b2h, n)
            end24 = min(e_idx + b24, n)
            mb = (s + mit[0]) if len(mit) else None
            scan_end = (mb + 1) if (mb is not None and mb >= e_idx) else end24
            if d == "bull":
                fav_1h.append(float(np.max(h[e_idx:end1])) - e)
                fav_2h.append(float(np.max(h[e_idx:end2])) - e)
                fav_24.append(float(np.max(h[e_idx:scan_end])) - e)
                adv_1h.append(e - float(np.min(l[e_idx:end1])))
                net_2h.append(float(c[min(e_idx + b2h - 1, n - 1)]) - e)
                wins_5 += (fav_1h[-1] >= 5.0)
            else:
                fav_1h.append(e - float(np.min(l[e_idx:end1])))
                fav_2h.append(e - float(np.min(l[e_idx:end2])))
                fav_24.append(e - float(np.min(l[e_idx:scan_end])))
                adv_1h.append(float(np.max(h[e_idx:end1])) - e)
                net_2h.append(e - float(c[min(e_idx + b2h - 1, n - 1)]))
                wins_5 += (fav_1h[-1] >= 5.0)

    fav_1h = np.array(fav_1h)
    fav_2h = np.array(fav_2h)
    fav_24 = np.array(fav_24)
    adv_1h = np.array(adv_1h)
    net_2h = np.array(net_2h)

    res = {
        "tf": f"{minutes}m",
        "bars": n,
        "zones": zones,
        "valid_trades": valid_n,
        "avoided": avoid_n,
        "winrate_1h_ge_$5": wins_5 / max(valid_n, 1) * 100,
        "avg_fav_1h": fav_1h.mean() if len(fav_1h) else np.nan,
        "med_fav_1h": np.median(fav_1h) if len(fav_1h) else np.nan,
        "avg_fav_2h": fav_2h.mean() if len(fav_2h) else np.nan,
        "avg_fav_max24h": fav_24.mean() if len(fav_24) else np.nan,
        "avg_adv_1h": adv_1h.mean() if len(adv_1h) else np.nan,
        "avg_net_2h": net_2h.mean() if len(net_2h) else np.nan,
        "net_2h_positive_%": (net_2h > 0).mean() * 100 if len(net_2h) else np.nan,
        "secs": round(time.time() - t0, 1),
    }
    return res


if __name__ == "__main__":
    df1 = load_1m()
    rows = []
    for tf in [1, 3, 5, 10, 15]:
        d = df1 if tf == 1 else resample(df1, tf)
        r = analyze_tf(d, tf)
        rows.append(r)
        print(f"\n[{r['tf']}] bars={r['bars']:,} zones={r['zones']:,} "
              f"valid={r['valid_trades']:,} avoided={r['avoided']:,} ({r['secs']}s)")
        print(f"  winrate(1h>=$5) = {r['winrate_1h_ge_$5']:.1f}% | "
              f"fav1h avg=${r['avg_fav_1h']:.2f} med=${r['med_fav_1h']:.2f} | "
              f"fav2h avg=${r['avg_fav_2h']:.2f} | favMax24h avg=${r['avg_fav_max24h']:.2f}")
        print(f"  adv1h avg=${r['avg_adv_1h']:.2f} | net2h avg=${r['avg_net_2h']:.2f} "
              f"(positive {r['net_2h_positive_%']:.1f}%)")

    out = pd.DataFrame(rows)
    out.to_csv("vi_supertrend_timeframe_comparison.csv", index=False)
    print("\n[OK] Saved vi_supertrend_timeframe_comparison.csv")
    print(out.to_string(index=False))
