"""VI Tap & Momentum Analyzer with Supertrend(10,3) Trend Filter.

Rule:
- Bullish VI zone tapped  -> BUY valid only if Supertrend is UP at tap.
- Bearish VI zone tapped  -> SELL valid only if Supertrend is DOWN at tap.
- Mismatch (bull tap in ST-down / bear tap in ST-up) -> trade AVOIDED.
Compares post-tap momentum: Valid trades vs Avoided trades.
"""

import os
import argparse
import pandas as pd
import numpy as np


def compute_supertrend(highs, lows, closes, period=10, multiplier=3.0):
    """Standard Supertrend. Returns final trend array: +1 uptrend, -1 downtrend."""
    n = len(closes)
    tr = np.empty(n)
    tr[0] = highs[0] - lows[0]
    prev_c = closes[:-1]
    tr[1:] = np.maximum(highs[1:] - lows[1:],
                        np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)))

    # Wilder-smoothed ATR
    atr = np.empty(n)
    atr[:period] = np.nan
    atr[period] = tr[1:period + 1].mean()
    for i in range(period + 1, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    hl2 = (highs + lows) / 2.0
    fub = np.full(n, np.nan)
    flb = np.full(n, np.nan)
    st = np.full(n, np.nan)

    fub[period] = hl2[period] + multiplier * atr[period]
    flb[period] = hl2[period] - multiplier * atr[period]
    st[period] = flb[period] if closes[period] > fub[period] else fub[period]
    trend = np.zeros(n, dtype=int)
    trend[period] = 1 if closes[period] >= hl2[period] else -1

    for i in range(period + 1, n):
        ub = hl2[i] + multiplier * atr[i]
        lb = hl2[i] - multiplier * atr[i]
        if ub < fub[i - 1] or closes[i - 1] > fub[i - 1]:
            fub[i] = ub
        else:
            fub[i] = fub[i - 1]
        if lb > flb[i - 1] or closes[i - 1] < flb[i - 1]:
            flb[i] = lb
        else:
            flb[i] = flb[i - 1]

        if closes[i] > fub[i - 1]:
            trend[i] = 1
        elif closes[i] < flb[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
        st[i] = flb[i] if trend[i] == 1 else fub[i]

    return trend, st


def analyze(csv_path: str, st_period: int = 10, st_mult: float = 3.0) -> pd.DataFrame:
    print("=" * 90)
    print(f"VI TAP + MOMENTUM WITH SUPER TREND({st_period},{st_mult:g}) FILTER: {os.path.basename(csv_path)}")
    print("=" * 90)

    df = pd.read_csv(csv_path)
    rename_map = {}
    for col in df.columns:
        cl = str(col).lower().strip()
        if cl in ("time", "datetime", "date", "timestamp"):
            rename_map[col] = "datetime"
        elif cl in ("open", "o"):
            rename_map[col] = "open"
        elif cl in ("high", "h"):
            rename_map[col] = "high"
        elif cl in ("low", "l"):
            rename_map[col] = "low"
        elif cl in ("close", "c"):
            rename_map[col] = "close"
    df.rename(columns=rename_map, inplace=True)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.drop_duplicates(subset=["datetime"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    total_bars = len(df)
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    datetimes = df["datetime"].to_numpy()

    print(f"Total 15m Bars: {total_bars:,}")
    print(f"Date Range: {df['datetime'].min()} to {df['datetime'].max()}")

    # ---- Supertrend ----
    st_trend, st_val = compute_supertrend(highs, lows, closes, st_period, st_mult)
    df["st_trend"] = st_trend
    print(f"Supertrend({st_period},{st_mult:g}): Uptrend bars = {(st_trend==1).sum():,} | Downtrend bars = {(st_trend==-1).sum():,}")

    # ---- Detect VI zones (same logic as before) ----
    zones = []
    seq = 0
    for i in range(1, total_bars):
        curr_o, curr_c = opens[i], closes[i]
        prev_o, prev_h, prev_c = opens[i-1], highs[i-1], closes[i-1]
        prev_l = lows[i-1]
        curr_l, curr_h = lows[i], highs[i]

        if curr_o > prev_c and curr_l <= prev_h and curr_c > curr_o and prev_c > prev_o:
            seq += 1
            zones.append({"zone_id": f"VI_BULL_{seq}", "direction": "bullish",
                          "created_bar_idx": i, "top": float(curr_o), "bottom": float(prev_c)})
        if curr_o < prev_c and curr_h >= prev_l and curr_c < curr_o and prev_c < prev_o:
            seq += 1
            zones.append({"zone_id": f"VI_BEAR_{seq}", "direction": "bearish",
                          "created_bar_idx": i, "top": float(prev_c), "bottom": float(curr_o)})

    print(f"Total Classic VI Formations Detected: {len(zones):,}")

    # ---- Lifecycle with Supertrend filter ----
    results = []
    for z in zones:
        c_idx = z["created_bar_idx"]
        is_bull = (z["direction"] == "bullish")
        top, bot = z["top"], z["bottom"]
        start_idx = c_idx + 1
        if start_idx >= total_bars:
            z.update(tapped=False, trade="NO_FUTURE_BARS")
            results.append(z)
            continue

        h_fwd = highs[start_idx:]
        l_fwd = lows[start_idx:]
        c_fwd = closes[start_idx:]

        if is_bull:
            mit_idx = np.where(l_fwd <= bot)[0]
            tap_idx = np.where((l_fwd <= top) & (c_fwd >= bot))[0]
        else:
            mit_idx = np.where(h_fwd >= top)[0]
            tap_idx = np.where((h_fwd >= bot) & (c_fwd <= top))[0]

        mit_rel = mit_idx[0] if len(mit_idx) else None
        tap_rel = tap_idx[0] if len(tap_idx) else None
        if tap_rel is not None and mit_rel is not None and mit_rel < tap_rel:
            tap_rel = None

        if tap_rel is None:
            z.update(tapped=False, trade="NOT_TAPPED",
                     st_at_tap=None, move_15m_pts=None, move_1h_pts=None,
                     move_2h_pts=None, max_fav_pts=None, max_adv_pts=None)
            results.append(z)
            continue

        tap_bar = start_idx + tap_rel
        st_dir = int(st_trend[tap_bar]) if not np.isnan(st_trend[tap_bar]) else 0

        # Supertrend filter
        if is_bull:
            valid = (st_dir == 1)
        else:
            valid = (st_dir == -1)

        # Post-tap momentum (entry next bar open)
        entry_idx = tap_bar + 1
        moves = {}
        if entry_idx < total_bars:
            e = float(opens[entry_idx])
            w1 = min(entry_idx + 1, total_bars)
            w4 = min(entry_idx + 4, total_bars)
            w8 = min(entry_idx + 8, total_bars)
            mit_bar = (start_idx + mit_rel) if mit_rel is not None else None
            if mit_bar is not None and mit_bar >= entry_idx:
                scan_end = mit_bar + 1
            else:
                scan_end = total_bars
            if is_bull:
                moves["move_15m_pts"] = round(float(np.max(highs[entry_idx:w1]) - e), 2)
                moves["move_1h_pts"] = round(float(np.max(highs[entry_idx:w4]) - e), 2)
                moves["move_2h_pts"] = round(float(np.max(highs[entry_idx:w8]) - e), 2)
                moves["max_fav_pts"] = round(max(0.0, float(np.max(highs[entry_idx:scan_end])) - e), 2)
                moves["max_adv_pts"] = round(max(0.0, e - float(np.min(lows[entry_idx:scan_end]))), 2)
            else:
                moves["move_15m_pts"] = round(float(e - np.min(lows[entry_idx:w1])), 2)
                moves["move_1h_pts"] = round(float(e - np.min(lows[entry_idx:w4])), 2)
                moves["move_2h_pts"] = round(float(e - np.min(lows[entry_idx:w8])), 2)
                moves["max_fav_pts"] = round(max(0.0, e - float(np.min(lows[entry_idx:scan_end]))), 2)
                moves["max_adv_pts"] = round(max(0.0, float(np.max(highs[entry_idx:scan_end])) - e), 2)

        z.update(tapped=True, trade="VALID_BUY" if (valid and is_bull) else
                 ("VALID_SELL" if (valid and not is_bull) else "AVOIDED"),
                 st_at_tap=st_dir, **moves)
        results.append(z)

    out = pd.DataFrame(results)
    tapped = out[out["tapped"]].copy()

    valid = tapped[tapped["trade"].isin(["VALID_BUY", "VALID_SELL"])]
    avoided = tapped[tapped["trade"] == "AVOIDED"]

    def block(name, d):
        print(f"\n--- {name} (n={len(d)}) ---")
        if len(d) == 0:
            print("  (none)")
            return
        print(f"  15m move:  Avg +${d['move_15m_pts'].mean():.2f} | Med +${d['move_15m_pts'].median():.2f}")
        print(f"  1h move:   Avg +${d['move_1h_pts'].mean():.2f} | Med +${d['move_1h_pts'].median():.2f}")
        print(f"  2h move:   Avg +${d['move_2h_pts'].mean():.2f} | Med +${d['move_2h_pts'].median():.2f}")
        print(f"  Win rate (1h move > $2):  {(d['move_1h_pts'] > 2).mean()*100:.1f}%")
        print(f"  Win rate (1h move > $5):  {(d['move_1h_pts'] > 5).mean()*100:.1f}%")
        print(f"  Loss check (1h move < 0):  {(d['move_1h_pts'] < 0).mean()*100:.1f}%")
        print(f"  Avg adverse excursion: ${d['max_adv_pts'].mean():.2f}")

    print("\n" + "=" * 90)
    print(f"RESULTS WITH SUPER TREND({st_period},{st_mult:g}) FILTER")
    print("=" * 90)
    print(f"Total zones:               {len(out):,}")
    print(f"Tapped:                    {len(tapped):,} ({len(tapped)/len(out)*100:.1f}%)")
    print(f"VALID (ST agrees):         {len(valid):,} ({len(valid)/len(tapped)*100:.1f}% of tapped)")
    print(f"  - Valid BUY  (bull VI + ST up):   {len(valid[valid['trade']=='VALID_BUY']):,}")
    print(f"  - Valid SELL (bear VI + ST down): {len(valid[valid['trade']=='VALID_SELL']):,}")
    print(f"AVOIDED (ST disagrees):    {len(avoided):,} ({len(avoided)/len(tapped)*100:.1f}% of tapped)")

    block("VALID TRADES (Supertrend in favor)", valid)
    block("AVOIDED TRADES (Supertrend against)", avoided)

    # Direction split for valid trades
    for t in ["VALID_BUY", "VALID_SELL"]:
        block(t, valid[valid["trade"] == t])

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="OANDA_XAUUSD, 15 (1).csv")
    parser.add_argument("--period", type=int, default=10)
    parser.add_argument("--mult", type=float, default=3.0)
    args = parser.parse_args()

    res = analyze(args.file, args.period, args.mult)
    out_csv = "oanda_xauusd_vi_supertrend_filtered.csv"
    res.to_csv(out_csv, index=False)
    print(f"\n[OK] Exported: {out_csv}")
