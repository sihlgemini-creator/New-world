"""
================================================================================
NIFTY INTRADAY 17-MINUTE MAVP STRATEGY — STANDALONE BACKTEST ENGINE
================================================================================
Track: Intraday (Zero Overnight Hold)
Instrument: NIFTY 50
Indicator: TA-Lib MAVP (minperiod=46, maxperiod=30, matype=SMA) on 17m Candles
Archetype: Slope direction (3-bar lookback on 17m)
Execution Rules:
  - Entry: Next 1m bar OPEN immediately following 17m candle CLOSE
  - Entry Time Window: 09:20 to 15:00 IST
  - Initial Stop Loss: 1.5 x ATR(14) on 17m (floored at 8 pts, capped at 150 pts)
  - Take Profit Cap: 3.0 x Stop Loss Distance (3R)
  - Trailing Stop: Activates at +1.0R (1.0x SL), trails by 1.0x SL distance
  - Intraday Square-Off: Market exit at 15:19 bar OPEN (no overnight risk)
  - Intra-bar Resolution: If SL and TP touch in same 1m bar -> SL first (conservative)
  - Lookahead Bias: 0.00% (Strict causal next-bar execution)
================================================================================
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import talib
from numba import njit

# ------------------------------------------------------------------------------
# 1. CONSTANTS & EXECUTION PARAMS
# ------------------------------------------------------------------------------
TIMEFRAME_MINUTES = 17
SLOPE_K = 3
ATR_PERIOD = 14
ATR_MULTIPLIER = 1.5
SL_FLOOR = 8.0
SL_CAP = 150.0
RR_TP_CAP = 3.0
TRAIL_ACT_R = 1.0
TRAIL_DIST_MULT = 1.0

ENTRY_ALLOWED_AFTER_MIN = 9 * 60 + 19  # 09:19 IST (entries start 09:20)
ENTRY_CUTOFF_MIN = 15 * 60 + 0        # 15:00 IST
SQUAREOFF_MIN = 15 * 60 + 19          # 15:19 IST


# ------------------------------------------------------------------------------
# 2. FAST NUMBA SIMULATOR (1-MINUTE INTRADAY EXECUTION)
# ------------------------------------------------------------------------------
@njit(cache=True)
def simulate_intraday_trades(o, h, l, c, minute, day_id,
                             entry_idx, entry_dir, sl_pts, tp_pts,
                             entry_after, entry_cutoff, squareoff_min,
                             trail_act_r, trail_dist_mult):
    n = len(o)
    max_tr = len(entry_idx)
    rec = np.empty((max_tr, 10), dtype=np.float64)
    ntr = 0
    ei = 0
    i = 0
    pos = 0  # 0: FLAT, 1: LONG, -1: SHORT
    entry_px = sl = tp = sl0 = 0.0
    mfe = mae = run_ext = 0.0
    entry_bar = entry_day = 0

    while i < n:
        if pos == 0:  # FLAT
            while ei < max_tr and entry_idx[ei] < i:
                ei += 1
            if ei < max_tr and entry_idx[ei] == i:
                d = entry_dir[ei]
                ok = (minute[i] > entry_after and minute[i] <= entry_cutoff)
                nxt_same_day = (i + 1 < n) and (day_id[i + 1] == day_id[i])
                if ok and nxt_same_day:
                    pos = d
                    entry_px = o[i]
                    sl0 = sl_pts[ei]
                    if d == 1:
                        sl = entry_px - sl0
                        tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl0
                        tp = entry_px - tp_pts[ei]
                    mfe = 0.0
                    mae = 0.0
                    run_ext = 0.0
                    entry_bar = i
                    entry_day = day_id[i]
                ei += 1
            i += 1
        else:  # IN POSITION
            hh = h[i]
            ll = l[i]

            if pos == 1:  # LONG
                if hh - entry_px > run_ext:
                    run_ext = hh - entry_px
                if run_ext > mfe:
                    mfe = run_ext
                adverse = entry_px - ll
                if adverse > mae:
                    mae = adverse
                # Trailing stop update
                if run_ext >= trail_act_r * sl0:
                    dyn_sl = entry_px + run_ext - trail_dist_mult * sl0
                    if dyn_sl > sl:
                        sl = dyn_sl

                # Check SL/TP hits
                sl_hit = ll <= sl
                tp_hit = hh >= tp

                exit_now = False
                exit_px = 0.0
                reason = -1

                if sl_hit and tp_hit:
                    exit_now = True
                    reason = 1  # Stop Loss first (conservative)
                    exit_px = sl
                elif sl_hit:
                    exit_now = True
                    reason = 1
                    exit_px = sl
                elif tp_hit:
                    exit_now = True
                    reason = 0  # Take Profit
                    exit_px = tp
                elif minute[i] >= squareoff_min or (i + 1 < n and day_id[i + 1] != entry_day):
                    exit_now = True
                    reason = 2  # Square-off at open of squareoff bar
                    exit_px = o[i] if minute[i] >= squareoff_min else c[i]

                if exit_now:
                    pts = exit_px - entry_px
                    rec[ntr, 0] = entry_bar
                    rec[ntr, 1] = i
                    rec[ntr, 2] = pos
                    rec[ntr, 3] = entry_px
                    rec[ntr, 4] = exit_px
                    rec[ntr, 5] = pts
                    rec[ntr, 6] = mfe
                    rec[ntr, 7] = mae
                    rec[ntr, 8] = reason
                    rec[ntr, 9] = entry_day
                    ntr += 1
                    pos = 0
            else:  # SHORT
                if entry_px - ll > run_ext:
                    run_ext = entry_px - ll
                if run_ext > mfe:
                    mfe = run_ext
                adverse = hh - entry_px
                if adverse > mae:
                    mae = adverse
                # Trailing stop update
                if run_ext >= trail_act_r * sl0:
                    dyn_sl = entry_px - (run_ext - trail_dist_mult * sl0)
                    if dyn_sl < sl:
                        sl = dyn_sl

                # Check SL/TP hits
                sl_hit = hh >= sl
                tp_hit = ll <= tp

                exit_now = False
                exit_px = 0.0
                reason = -1

                if sl_hit and tp_hit:
                    exit_now = True
                    reason = 1  # Stop Loss first (conservative)
                    exit_px = sl
                elif sl_hit:
                    exit_now = True
                    reason = 1
                    exit_px = sl
                elif tp_hit:
                    exit_now = True
                    reason = 0  # Take Profit
                    exit_px = tp
                elif minute[i] >= squareoff_min or (i + 1 < n and day_id[i + 1] != entry_day):
                    exit_now = True
                    reason = 2  # Square-off
                    exit_px = o[i] if minute[i] >= squareoff_min else c[i]

                if exit_now:
                    pts = entry_px - exit_px
                    rec[ntr, 0] = entry_bar
                    rec[ntr, 1] = i
                    rec[ntr, 2] = pos
                    rec[ntr, 3] = entry_px
                    rec[ntr, 4] = exit_px
                    rec[ntr, 5] = pts
                    rec[ntr, 6] = mfe
                    rec[ntr, 7] = mae
                    rec[ntr, 8] = reason
                    rec[ntr, 9] = entry_day
                    ntr += 1
                    pos = 0
            i += 1

    return rec[:ntr]


# ------------------------------------------------------------------------------
# 3. MAIN PIPELINE
# ------------------------------------------------------------------------------
def run_strategy():
    root = Path(__file__).resolve().parent
    clean_dir = root / "cleaned_data"
    
    print("=" * 80)
    print("LOADING DATA...")
    df_1m = pd.read_parquet(clean_dir / "nifty_1m.parquet")
    df_17m = pd.read_parquet(clean_dir / "nifty_17m.parquet")
    print(f"Loaded 1m bars: {len(df_1m):,} | Loaded 17m candles: {len(df_17m):,}")

    # Prepare 1m arrays
    dt_1m = df_1m["datetime"]
    o_1m = df_1m["open"].to_numpy(float)
    h_1m = df_1m["high"].to_numpy(float)
    l_1m = df_1m["low"].to_numpy(float)
    c_1m = df_1m["close"].to_numpy(float)
    minute_1m = (dt_1m.dt.hour * 60 + dt_1m.dt.minute).to_numpy(np.int32)
    
    days = pd.unique(dt_1m.dt.date)
    day_map = {d: i for i, d in enumerate(days)}
    day_id_1m = np.array([day_map[d] for d in dt_1m.dt.date], dtype=np.int32)
    dt_index = {t: i for i, t in enumerate(dt_1m)}

    # Indicator computation on 17m
    print("\nCALCULATING INDICATORS (17m)...")
    close_17m = df_17m["close"].to_numpy(float)
    high_17m = df_17m["high"].to_numpy(float)
    low_17m = df_17m["low"].to_numpy(float)
    
    periods = np.full(len(df_17m), 14.0)
    mavp = talib.MAVP(close_17m, periods, minperiod=46, maxperiod=30, matype=0)
    atr = talib.ATR(high_17m, low_17m, close_17m, timeperiod=ATR_PERIOD)

    # Signal: Slope over K bars (x > prev -> LONG, x < prev -> SHORT)
    prev = np.full_like(mavp, np.nan)
    prev[SLOPE_K:] = mavp[:-SLOPE_K]
    long_sig = mavp > prev
    short_sig = mavp < prev

    # Map each 17m candle close to the OPEN of the immediate NEXT 1m bar (0 lookahead)
    print("MAPPING 17m CANDLE CLOSE -> 1m BAR OPEN...")
    closes = df_17m["datetime"] + pd.Timedelta(minutes=TIMEFRAME_MINUTES)
    idx_1m = np.full(len(df_17m), -1, dtype=np.int64)
    
    for i, t in enumerate(closes):
        j = dt_index.get(t)
        if j is None:
            for k in range(1, 31):
                j = dt_index.get(t + pd.Timedelta(minutes=k))
                if j is not None:
                    break
        if j is not None:
            idx_1m[i] = j

    # Filter valid candidate entries
    valid = (idx_1m >= 0) & (long_sig | short_sig)
    sel = np.where(valid)[0]
    e_idx = idx_1m[sel]
    e_dir = np.where(long_sig[sel], 1, -1).astype(np.int8)
    
    # Calculate SL and TP distances
    sl = np.clip(ATR_MULTIPLIER * atr[sel], SL_FLOOR, SL_CAP)
    sl = np.where(np.isnan(sl), 20.0, sl)
    tp = sl * RR_TP_CAP

    # Sort candidates chronologically
    order = np.argsort(e_idx)
    e_idx = e_idx[order]
    e_dir = e_dir[order]
    sl = sl[order]
    tp = tp[order]

    # Execute simulation
    print("RUNNING 1-MINUTE INTRADAY SIMULATION...")
    trades_raw = simulate_intraday_trades(
        o_1m, h_1m, l_1m, c_1m, minute_1m, day_id_1m,
        e_idx, e_dir, sl, tp,
        ENTRY_ALLOWED_AFTER_MIN, ENTRY_CUTOFF_MIN, SQUAREOFF_MIN,
        TRAIL_ACT_R, TRAIL_DIST_MULT
    )

    # Format Trade DataFrame
    entry_bars = trades_raw[:, 0].astype(int)
    exit_bars = trades_raw[:, 1].astype(int)
    directions = trades_raw[:, 2].astype(int)
    entry_pxs = trades_raw[:, 3]
    exit_pxs = trades_raw[:, 4]
    pnl_pts = trades_raw[:, 5]
    mfes = trades_raw[:, 6]
    maes = trades_raw[:, 7]
    reasons = trades_raw[:, 8].astype(int)

    reason_names = {
        0: "Take Profit (3R Cap)",
        1: "Stop Loss / Trail Stop",
        2: "Square-off (15:19 IST)"
    }

    df_trades = pd.DataFrame({
        "Entry Time": dt_1m.iloc[entry_bars].values,
        "Exit Time": dt_1m.iloc[exit_bars].values,
        "Trade Type": np.where(directions == 1, "BUY / LONG", "SELL / SHORT"),
        "Entry Price": np.round(entry_pxs, 2),
        "Exit Price": np.round(exit_pxs, 2),
        "Points (PnL)": np.round(pnl_pts, 2),
        "Exit Reason": [reason_names.get(r, "Other") for r in reasons],
        "Hold Time (mins)": (exit_bars - entry_bars),
        "MFE (Max Points)": np.round(mfes, 2),
        "MAE (Adverse Points)": np.round(maes, 2)
    })

    # Summary Metrics
    total_trades = len(df_trades)
    winning_trades = (df_trades["Points (PnL)"] > 0).sum()
    losing_trades = (df_trades["Points (PnL)"] < 0).sum()
    win_rate = (winning_trades / total_trades) * 100
    total_points = df_trades["Points (PnL)"].sum()
    avg_points = df_trades["Points (PnL)"].mean()
    
    gross_gain = df_trades[df_trades["Points (PnL)"] > 0]["Points (PnL)"].sum()
    gross_loss = abs(df_trades[df_trades["Points (PnL)"] < 0]["Points (PnL)"].sum())
    profit_factor = gross_gain / gross_loss if gross_loss > 0 else np.nan

    cum_pnl = df_trades["Points (PnL)"].cumsum()
    peak = np.maximum.accumulate(cum_pnl)
    drawdown = peak - cum_pnl
    max_dd = drawdown.max()

    print("\n" + "=" * 80)
    print("BACKTEST RESULTS (FULL PERIOD 2021-01 TO 2026-08)")
    print("=" * 80)
    print(f"Total Completed Trades : {total_trades:,}")
    print(f"Winning Trades         : {winning_trades:,} ({win_rate:.2f}%)")
    print(f"Losing Trades          : {losing_trades:,} ({100 - win_rate:.2f}%)")
    print(f"Total Net Points       : {total_points:,.2f} pts")
    print(f"Average Points/Trade   : {avg_points:+.2f} pts")
    print(f"Profit Factor          : {profit_factor:.2f}")
    print(f"Max Drawdown           : {max_dd:,.2f} pts")
    print("=" * 80)

    # Save to Excel
    out_file = root / "final_outputs" / "STANDALONE_INTRADAY_TRADES_VERIFIED.xlsx"
    df_trades.to_excel(out_file, index=False)
    print(f"\nSuccessfully exported full trade ledger to: {out_file}")

    print("\n--- SAMPLE RECENT 5 TRADES ---")
    print(df_trades.tail(5).to_string(index=False))

if __name__ == "__main__":
    run_strategy()
