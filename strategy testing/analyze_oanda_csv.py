"""Specific Volume Imbalance Tap & Momentum Analyzer for OANDA XAUUSD 15m Dataset.

Tracks for every VI zone:
1. Exact formation candles (Created Bar & Previous Bar timestamps).
2. Zone coordinates (Top, Bottom, Size in $ points).
3. First Tap Only (Tap Bar, Timestamp, Minutes/Bars taken to tap).
4. Pure Price Momentum after Tap ($ points moved in 15m, 30m, 1h, 2h, and Max $ move).
5. Mitigation Details (Mitigation Bar, Timestamp, Minutes/Bars taken to mitigate).
"""

import os
import argparse
import pandas as pd
import numpy as np


def analyze_oanda_csv(csv_path: str, vi_type: str = "Classic", mitigation_type: str = "Engulf") -> pd.DataFrame:
    print("=" * 85)
    print(f"ANALYZING VOLUME IMBALANCE TAPS & MOMENTUM: {os.path.basename(csv_path)}")
    print("=" * 85)

    # 1. Load and prepare data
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
    print(f"Total 15m Bars: {total_bars:,}")
    print(f"Date Range: {df['datetime'].min()} to {df['datetime'].max()}")

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    datetimes = df["datetime"].to_numpy()

    # 2. Detect all VI zones
    zones = []
    seq = 0
    classic_mode = (vi_type == "Classic")

    for i in range(1, total_bars):
        curr_o, curr_h, curr_l, curr_c = opens[i], highs[i], lows[i], closes[i]
        prev_o, prev_h, prev_l, prev_c = opens[i-1], highs[i-1], lows[i-1], closes[i-1]

        # Bullish Type-1: open > close[1] and low <= high[1] and close > open and close[1] > open[1]
        if curr_o > prev_c and curr_l <= prev_h and curr_c > curr_o and prev_c > prev_o:
            seq += 1
            top = float(curr_o)
            bot = float(prev_c)
            zones.append({
                "zone_id": f"VI_BULL_{seq}",
                "direction": "bullish",
                "vi_type": "Type1",
                "prev_bar_idx": i - 1,
                "prev_bar_time": str(datetimes[i - 1]),
                "created_bar_idx": i,
                "created_bar_time": str(datetimes[i]),
                "top": top,
                "bottom": bot,
                "size_pts": round(top - bot, 3),
            })

        # Bearish Type-1: open < close[1] and high >= low[1] and close < open and close[1] < open[1]
        if curr_o < prev_c and curr_h >= prev_l and curr_c < curr_o and prev_c < prev_o:
            seq += 1
            top = float(prev_c)
            bot = float(curr_o)
            zones.append({
                "zone_id": f"VI_BEAR_{seq}",
                "direction": "bearish",
                "vi_type": "Type1",
                "prev_bar_idx": i - 1,
                "prev_bar_time": str(datetimes[i - 1]),
                "created_bar_idx": i,
                "created_bar_time": str(datetimes[i]),
                "top": top,
                "bottom": bot,
                "size_pts": round(top - bot, 3),
            })

    print(f"Total Classic VI Formations Detected: {len(zones):,}")

    # 3. Process Lifecycle (First Tap, Price Movement, Mitigation)
    results = []

    for z in zones:
        c_idx = z["created_bar_idx"]
        is_bull = (z["direction"] == "bullish")
        top = z["top"]
        bot = z["bottom"]

        start_idx = c_idx + 1
        if start_idx >= total_bars:
            z["tapped"] = False
            z["tap_bar_idx"] = None
            z["tap_time"] = None
            z["bars_to_tap"] = None
            z["mins_to_tap"] = None
            z["mitigated"] = False
            z["mitigation_bar_idx"] = None
            z["mitigation_time"] = None
            z["bars_to_mitigate"] = None
            z["mins_to_mitigate"] = None
            results.append(z)
            continue

        o_fwd = opens[start_idx:]
        h_fwd = highs[start_idx:]
        l_fwd = lows[start_idx:]
        c_fwd = closes[start_idx:]
        dt_fwd = datetimes[start_idx:]

        # A. Mitigation search (Wick cross: low <= bot for bullish, high >= top for bearish)
        if is_bull:
            mit_indices = np.where(l_fwd <= bot)[0]
        else:
            mit_indices = np.where(h_fwd >= top)[0]

        mit_rel = mit_indices[0] if len(mit_indices) > 0 else None
        mit_bar = (start_idx + mit_rel) if mit_rel is not None else None
        mit_time = str(dt_fwd[mit_rel]) if mit_rel is not None else None

        # B. First Tap Search (Only 1st tap counts!)
        # Bullish: low <= top and close >= bot
        # Bearish: high >= bot and close <= top
        if is_bull:
            tap_indices = np.where((l_fwd <= top) & (c_fwd >= bot))[0]
        else:
            tap_indices = np.where((h_fwd >= bot) & (c_fwd <= top))[0]

        first_tap_rel = tap_indices[0] if len(tap_indices) > 0 else None

        # Check if mitigated before ever getting tapped
        if first_tap_rel is not None and mit_rel is not None and mit_rel < first_tap_rel:
            # Zone was mitigated before it could be tapped
            tapped = False
            first_tap_rel = None
        else:
            tapped = (first_tap_rel is not None)

        z["tapped"] = tapped
        if tapped:
            tap_bar = start_idx + first_tap_rel
            tap_time = str(dt_fwd[first_tap_rel])
            bars_to_tap = first_tap_rel + 1
            mins_to_tap = bars_to_tap * 15

            z["tap_bar_idx"] = tap_bar
            z["tap_time"] = tap_time
            z["bars_to_tap"] = bars_to_tap
            z["mins_to_tap"] = mins_to_tap

            # Confirmation
            tap_o = o_fwd[first_tap_rel]
            tap_c = c_fwd[first_tap_rel]
            if is_bull:
                confirmed = (tap_c > tap_o)
            else:
                confirmed = (tap_c < tap_o)
            z["tap_confirmed_rejection"] = confirmed

            # C. Post-Tap Price Movement ($ Points Move)
            # Entry on next candle open after tap
            entry_idx = tap_bar + 1
            if entry_idx < total_bars:
                entry_price = float(opens[entry_idx])
                z["entry_price"] = entry_price

                # Window moves (15m, 30m, 1h, 2h)
                w1_end = min(entry_idx + 1, total_bars)
                w2_end = min(entry_idx + 2, total_bars)
                w4_end = min(entry_idx + 4, total_bars)
                w8_end = min(entry_idx + 8, total_bars)

                if is_bull:
                    # Move UP in $ points
                    z["move_15m_pts"] = round(float(np.max(highs[entry_idx:w1_end]) - entry_price), 2)
                    z["move_30m_pts"] = round(float(np.max(highs[entry_idx:w2_end]) - entry_price), 2)
                    z["move_1h_pts"] = round(float(np.max(highs[entry_idx:w4_end]) - entry_price), 2)
                    z["move_2h_pts"] = round(float(np.max(highs[entry_idx:w8_end]) - entry_price), 2)

                    # Max move before mitigation or end of data
                    max_scan_end = (mit_bar + 1) if mit_bar is not None and mit_bar >= entry_idx else total_bars
                    max_h = float(np.max(highs[entry_idx:max_scan_end]))
                    min_l = float(np.min(lows[entry_idx:max_scan_end]))
                    z["max_favourable_move_pts"] = round(max(0.0, max_h - entry_price), 2)
                    z["max_adverse_move_pts"] = round(max(0.0, entry_price - min_l), 2)
                else:
                    # Move DOWN in $ points
                    z["move_15m_pts"] = round(float(entry_price - np.min(lows[entry_idx:w1_end])), 2)
                    z["move_30m_pts"] = round(float(entry_price - np.min(lows[entry_idx:w2_end])), 2)
                    z["move_1h_pts"] = round(float(entry_price - np.min(lows[entry_idx:w4_end])), 2)
                    z["move_2h_pts"] = round(float(entry_price - np.min(lows[entry_idx:w8_end])), 2)

                    max_scan_end = (mit_bar + 1) if mit_bar is not None and mit_bar >= entry_idx else total_bars
                    min_l = float(np.min(lows[entry_idx:max_scan_end]))
                    max_h = float(np.max(highs[entry_idx:max_scan_end]))
                    z["max_favourable_move_pts"] = round(max(0.0, entry_price - min_l), 2)
                    z["max_adverse_move_pts"] = round(max(0.0, max_h - entry_price), 2)
            else:
                z["entry_price"] = None
                z["move_15m_pts"] = None
                z["move_30m_pts"] = None
                z["move_1h_pts"] = None
                z["move_2h_pts"] = None
                z["max_favourable_move_pts"] = None
                z["max_adverse_move_pts"] = None
        else:
            z["tap_bar_idx"] = None
            z["tap_time"] = None
            z["bars_to_tap"] = None
            z["mins_to_tap"] = None
            z["tap_confirmed_rejection"] = False
            z["entry_price"] = None
            z["move_15m_pts"] = None
            z["move_30m_pts"] = None
            z["move_1h_pts"] = None
            z["move_2h_pts"] = None
            z["max_favourable_move_pts"] = None
            z["max_adverse_move_pts"] = None

        # Mitigation metadata
        z["mitigated"] = (mit_bar is not None)
        z["mitigation_bar_idx"] = mit_bar
        z["mitigation_time"] = mit_time
        if mit_bar is not None:
            z["bars_to_mitigate"] = mit_bar - c_idx
            z["mins_to_mitigate"] = (mit_bar - c_idx) * 15
        else:
            z["bars_to_mitigate"] = None
            z["mins_to_mitigate"] = None

        results.append(z)

    df_out = pd.DataFrame(results)

    # 4. Print Summary & Statistics
    tapped_df = df_out[df_out["tapped"]]
    bull_tapped = tapped_df[tapped_df["direction"] == "bullish"]
    bear_tapped = tapped_df[tapped_df["direction"] == "bearish"]

    print("\n" + "=" * 85)
    print("VOLUME IMBALANCE (VI) TOUCH & MOMENTUM RESULTS (OANDA 15M):")
    print("=" * 85)
    print(f"Total Formations Detected:         {len(df_out):,}")
    print(f"  - Bullish VI (Green Lines):      {len(df_out[df_out['direction']=='bullish']):,}")
    print(f"  - Bearish VI (Red Lines):        {len(df_out[df_out['direction']=='bearish']):,}")
    print(f"Total Zones Tapped (First Tap):    {len(tapped_df):,} ({len(tapped_df)/len(df_out)*100:.2f}%)")
    print(f"  - Bullish Tapped:                {len(bull_tapped):,} ({len(bull_tapped)/len(df_out[df_out['direction']=='bullish'])*100:.2f}%)")
    print(f"  - Bearish Tapped:                {len(bear_tapped):,} ({len(bear_tapped)/len(df_out[df_out['direction']=='bearish'])*100:.2f}%)")
    print("-" * 85)
    print("TIME TAKEN FROM CREATION TO FIRST TAP:")
    print(f"  - Median Time to Tap:            {tapped_df['bars_to_tap'].median():.1f} bars ({tapped_df['mins_to_tap'].median():.0f} minutes)")
    print(f"  - Average Time to Tap:           {tapped_df['bars_to_tap'].mean():.1f} bars ({tapped_df['mins_to_tap'].mean():.0f} minutes)")
    print("-" * 85)
    print("PRICE MOMENTUM AFTER TAP ($ POINTS MOVED IN EXPECTED DIRECTION):")
    print(f"  - After 15 Mins (1st Bar):       Avg: +${tapped_df['move_15m_pts'].mean():.2f} | Median: +${tapped_df['move_15m_pts'].median():.2f}")
    print(f"  - After 30 Mins (2nd Bar):       Avg: +${tapped_df['move_30m_pts'].mean():.2f} | Median: +${tapped_df['move_30m_pts'].median():.2f}")
    print(f"  - After 1 Hour (4th Bar):        Avg: +${tapped_df['move_1h_pts'].mean():.2f} | Median: +${tapped_df['move_1h_pts'].median():.2f}")
    print(f"  - After 2 Hours (8th Bar):       Avg: +${tapped_df['move_2h_pts'].mean():.2f} | Median: +${tapped_df['move_2h_pts'].median():.2f}")
    print(f"  - Maximum Move (Full Excursion): Avg: +${tapped_df['max_favourable_move_pts'].mean():.2f} | Median: +${tapped_df['max_favourable_move_pts'].median():.2f}")
    print("=" * 85)

    # 5. Print Sample Detailed Rows
    print("\nSAMPLE 5 DETAILED ZONE LIFECYCLES (FORMATION -> TAP -> MOMENTUM -> MITIGATION):")
    print("-" * 85)
    for _, r in tapped_df.head(5).iterrows():
        print(f"Zone ID: {r['zone_id']} ({r['direction'].upper()})")
        print(f"  • Created Between: Bar {r['prev_bar_idx']} ({r['prev_bar_time']}) and Bar {r['created_bar_idx']} ({r['created_bar_time']})")
        print(f"  • Levels: Top = ${r['top']:.2f}, Bottom = ${r['bottom']:.2f}, Size = ${r['size_pts']:.2f}")
        print(f"  • First Tap: At Bar {r['tap_bar_idx']} ({r['tap_time']}) [Elapsed: {r['bars_to_tap']} bars / {r['mins_to_tap']} mins]")
        print(f"  • Price Move After Tap: 15m: +${r['move_15m_pts']} | 30m: +${r['move_30m_pts']} | 1h: +${r['move_1h_pts']} | Max: +${r['max_favourable_move_pts']}")
        print(f"  • Mitigated: At Bar {r['mitigation_bar_idx']} ({r['mitigation_time']}) [Elapsed: {r['bars_to_mitigate']} bars / {r['mins_to_mitigate']} mins]")
        print("-" * 85)

    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=r"C:\Users\dev00\Downloads\OANDA_XAUUSD, 15 (1).csv")
    args = parser.parse_args()

    results_df = analyze_oanda_csv(args.file)
    out_csv = "oanda_xauusd_vi_tap_momentum_analysis.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\n[OK] Exported full detailed lifecycle CSV to: {out_csv}")
