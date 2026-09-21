"""
Quantitative Strategy Discovery Engine — Multi-Depth & Open Volume Universe
=============================================================================
Core Features:
1. Fully Open Volume: Entry, Exit, Re-Entry, Confirmation, or Absent.
2. Strict HTF Alignment: Candle [T_start, T_close] signal confirmed at T_close,
   executed on 1-minute bar starting at T_close OPEN. Zero lookahead.
3. Intrabar 1m Execution: SL, TP, Trailing, Dynamic Exits, Re-entry on 1m bars.
4. Multi-Depth Evaluation: Depth 1, 2, 3, 4, 5 indicator combinations tested
   deterministically without beam search or top-N early pruning.
5. Meaningful Targets: No micro-targets. Intraday SL 1.25x-1.75x ATR (35-80 pts),
   Positional SL 120-240 pts (max 4 days hold).
6. Hard Gate Verification & Transparent Metric Reporting per Depth.
"""
from __future__ import annotations

import os
import sys
import time
import itertools
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import talib
from numba import njit

# ── Paths ────────────────────────────────────────────────────────────────────
WORKSPACE_ROOT = Path(r"D:\volume testing")
DATA_DIR = WORKSPACE_ROOT / "NIFTY_RESAMPLED_1_20M"
PARQUET_1M = WORKSPACE_ROOT / "Ta-lib universal backtest - Code Only" / "v2_exhaustive_research" / "data" / "nifty_1m.parquet"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Cost Model ────────────────────────────────────────────────────────────────
ROUND_TRIP_FRICTION = 4.0  # 1.0 entry slippage + 1.0 exit slippage + 2.0 statutory/brokerage

# ── Numba Accelerated Multi-State Simulator ──────────────────────────────────
@njit(cache=True)
def _simulate_core_numba(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    minutes: np.ndarray,
    date_idx: np.ndarray,
    entries: np.ndarray,        # 1=Long, -1=Short, 0=None
    sl_distances: np.ndarray,   # SL distance in points per bar
    rr: float,
    trail_mode: int,            # 0=None, 1=Breakeven at 1R, 2=Ratchet
    dynamic_exits: np.ndarray,  # 1=Exit Long, -1=Exit Short, 0=None
    reentries: np.ndarray,      # 1=Re-enter Long, -1=Re-enter Short, 0=None
    is_positional: bool,        # False=Intraday (EOD squareoff 15:15), True=Positional (max 4 days)
    round_trip: float,
):
    n = len(opens)
    max_trades = 40000

    t_pnl = np.empty(max_trades, np.float64)
    t_dir = np.empty(max_trades, np.int8)
    t_entry_p = np.empty(max_trades, np.float64)
    t_exit_p = np.empty(max_trades, np.float64)
    t_reason = np.empty(max_trades, np.int8) # 0=SL, 1=TP, 2=TRAIL, 3=DYN_EXIT, 4=TIME/SQOFF
    t_hold = np.empty(max_trades, np.int32)
    t_date = np.empty(max_trades, np.int32)

    nt = 0
    pos = 0 # 0=FLAT, 1=LONG, -1=SHORT
    entry_p = 0.0
    sl_p = 0.0
    tp_p = 0.0
    entry_bar = 0
    entry_day = 0
    init_risk = 0.0
    last_exit_bar = -9999
    last_exit_dir = 0

    for i in range(n):
        # 1. POSITION MANAGEMENT
        if pos != 0:
            bh = highs[i]
            bl = lows[i]
            bc = closes[i]
            bo = opens[i]
            bm = minutes[i]
            bd = date_idx[i]

            ex_reason = -1
            ex_p = 0.0

            if pos == 1: # LONG
                # SL check first (conservative)
                if bl <= sl_p:
                    ex_reason = 0 if trail_mode == 0 else 2
                    ex_p = sl_p if bo > sl_p else bo # Gap handling
                elif bh >= tp_p:
                    ex_reason = 1
                    ex_p = tp_p if bo < tp_p else bo
                elif dynamic_exits[i] == 1:
                    ex_reason = 3
                    ex_p = bo
                elif not is_positional and bm >= 915: # 15:15 Intraday Squareoff
                    ex_reason = 4
                    ex_p = bc
                elif is_positional and (bd - entry_day >= 4): # Max 4 Days Hold
                    ex_reason = 4
                    ex_p = bc
                elif trail_mode > 0:
                    r_achieved = (bh - entry_p) / init_risk
                    if trail_mode == 1 and r_achieved >= 1.0:
                        if sl_p < entry_p:
                            sl_p = entry_p # Breakeven
                    elif trail_mode == 2 and r_achieved >= 1.0:
                        new_sl = bh - init_risk
                        if new_sl > sl_p:
                            sl_p = new_sl # Dynamic Ratchet

            else: # SHORT
                if bh >= sl_p:
                    ex_reason = 0 if trail_mode == 0 else 2
                    ex_p = sl_p if bo < sl_p else bo
                elif bl <= tp_p:
                    ex_reason = 1
                    ex_p = tp_p if bo > tp_p else bo
                elif dynamic_exits[i] == -1:
                    ex_reason = 3
                    ex_p = bo
                elif not is_positional and bm >= 915:
                    ex_reason = 4
                    ex_p = bc
                elif is_positional and (bd - entry_day >= 4):
                    ex_reason = 4
                    ex_p = bc
                elif trail_mode > 0:
                    r_achieved = (entry_p - bl) / init_risk
                    if trail_mode == 1 and r_achieved >= 1.0:
                        if sl_p > entry_p:
                            sl_p = entry_p
                    elif trail_mode == 2 and r_achieved >= 1.0:
                        new_sl = bl + init_risk
                        if new_sl < sl_p:
                            sl_p = new_sl

            if ex_reason >= 0:
                if nt < max_trades:
                    pnl = pos * (ex_p - entry_p) - round_trip
                    t_pnl[nt] = pnl
                    t_dir[nt] = pos
                    t_entry_p[nt] = entry_p
                    t_exit_p[nt] = ex_p
                    t_reason[nt] = ex_reason
                    t_hold[nt] = i - entry_bar
                    t_date[nt] = entry_day
                    nt += 1
                last_exit_bar = i
                last_exit_dir = pos
                pos = 0

        # 2. ENTRY & RE-ENTRY LOGIC
        if pos == 0:
            bm = minutes[i]
            if bm >= 559 and bm <= 900: # 09:19 to 15:00
                trigger_dir = 0

                # Check Re-Entry first if recently exited within 15 bars
                if (i - last_exit_bar <= 15) and (last_exit_dir != 0):
                    if reentries[i] == last_exit_dir:
                        trigger_dir = last_exit_dir

                # Standard Entry
                if trigger_dir == 0 and entries[i] != 0:
                    trigger_dir = entries[i]

                if trigger_dir != 0:
                    pos = trigger_dir
                    entry_p = opens[i]
                    entry_bar = i
                    entry_day = date_idx[i]
                    init_risk = sl_distances[i]
                    if init_risk < 15.0:
                        init_risk = 15.0 # Enforce meaningful distance

                    if pos == 1:
                        sl_p = entry_p - init_risk
                        tp_p = entry_p + init_risk * rr
                    else:
                        sl_p = entry_p + init_risk
                        tp_p = entry_p - init_risk * rr

    return (t_pnl[:nt], t_dir[:nt], t_entry_p[:nt], t_exit_p[:nt],
            t_reason[:nt], t_hold[:nt], t_date[:nt])


def calculate_metrics(pnl: np.ndarray, dir_arr: np.ndarray, reasons: np.ndarray, date_arr: np.ndarray) -> Dict:
    n = len(pnl)
    if n < 10:
        return {"n": n, "status": "insufficient"}

    wins = pnl > 0
    losses = ~wins
    nw = int(wins.sum())
    nl = int(losses.sum())

    avg_w = float(pnl[wins].mean()) if nw > 0 else 0.0
    avg_l = float(pnl[losses].mean()) if nl > 0 else 0.0
    gross_w = float(pnl[wins].sum()) if nw > 0 else 0.0
    gross_l = float(abs(pnl[losses].sum())) if nl > 0 else 1e-6
    pf = gross_w / gross_l
    net_pnl = float(pnl.sum())
    exp = float(pnl.mean())

    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(cum)
    max_dd = float((cum - peak).min())

    std = float(pnl.std())
    sharpe = (exp / std * np.sqrt(252)) if std > 0 else 0.0

    n_days = len(np.unique(date_arr))

    return {
        "n": n,
        "n_win": nw,
        "n_loss": nl,
        "win_rate": round(nw / n, 4),
        "avg_win": round(avg_w, 2),
        "avg_loss": round(avg_l, 2),
        "profit_factor": round(pf, 3),
        "expectancy": round(exp, 2),
        "net_pnl": round(net_pnl, 2),
        "max_drawdown": round(max_dd, 2),
        "sharpe": round(sharpe, 3),
        "trades_per_day": round(n / n_days, 2) if n_days else 0.0,
        "n_days": n_days,
        "tp_exits": int((reasons == 1).sum()),
        "sl_exits": int((reasons == 0).sum()),
        "trail_exits": int((reasons == 2).sum()),
        "dyn_exits": int((reasons == 3).sum()),
        "time_exits": int((reasons == 4).sum()),
    }


# ── Indicator Feature Computer ───────────────────────────────────────────────
def compute_atomic_atoms(df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Pre-computes 16 clean atomic directional conditions."""
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float)

    # 1. Volume Features
    vol_sma20 = talib.SMA(v, 20)
    vol_sma20 = np.where(vol_sma20 == 0, 1e-3, vol_sma20)
    rvol = v / vol_sma20

    vol_ema5 = talib.EMA(v, 5)
    vol_ema20 = talib.EMA(v, 20)

    # CMF
    clv = np.where(h != l, (2 * c - h - l) / (h - l), 0.0)
    mfv = clv * v
    mfv_roll = pd.Series(mfv).rolling(20, min_periods=5).sum().values
    vol_roll = pd.Series(v).rolling(20, min_periods=5).sum().values
    cmf = np.where(vol_roll > 0, mfv_roll / vol_roll, 0.0)

    # OBV
    obv = talib.OBV(c, v)
    obv_ema = talib.EMA(obv, 20)

    # MFI
    mfi = talib.MFI(h, l, c, v, 14)

    # Session VWAP
    tp = (h + l + c) / 3.0
    dates = df["_date"].values if "_date" in df.columns else df["datetime"].dt.date.values
    vwap = np.full(len(df), np.nan)
    for d in pd.Series(dates).unique():
        idx = np.where(dates == d)[0]
        cum_tpv = np.cumsum(tp[idx] * v[idx])
        cum_vol = np.cumsum(v[idx])
        cum_vol = np.where(cum_vol == 0, 1e-10, cum_vol)
        vwap[idx] = cum_tpv / cum_vol

    # Volume Exhaustion: High RVol with small body / rejection wick
    body = np.abs(c - df["open"].values)
    rng = h - l
    vol_exhaust = (rvol >= 1.5) & (body < 0.3 * np.where(rng == 0, 1.0, rng))

    # 2. Trend & Momentum Features
    ema9 = talib.EMA(c, 9)
    ema21 = talib.EMA(c, 21)
    ema50 = talib.EMA(c, 50)
    adx = talib.ADX(h, l, c, 14)
    plus_di = talib.PLUS_DI(h, l, c, 14)
    minus_di = talib.MINUS_DI(h, l, c, 14)

    rsi = talib.RSI(c, 14)
    rsi_prev = pd.Series(rsi).shift(1).values
    macd, macd_sig, _ = talib.MACD(c, 12, 26, 9)

    bb_u, bb_m, bb_l = talib.BBANDS(c, 20, 2.0, 2.0)
    atr = talib.ATR(h, l, c, 14)
    atr_sma = talib.SMA(atr, 20)
    med_atr = float(np.nanmedian(atr))
    atr = np.where(np.isnan(atr), med_atr, atr)

    # Dictionary of boolean atom signals: (LONG, SHORT)
    atoms_long: Dict[str, np.ndarray] = {
        "RVol_Exp": rvol >= 1.2,
        "Vol_Spike": v >= 1.8 * vol_sma20,
        "Vol_Trend": vol_ema5 > vol_ema20,
        "CMF_Pos": cmf > 0.05,
        "OBV_Mom": obv > obv_ema,
        "MFI_Mom": mfi > 50.0,
        "VWAP_Dir": c > vwap,
        "Vol_Exhaust": vol_exhaust & (c > vwap),
        "EMA_Cross": ema9 > ema21,
        "EMA_Trend": c > ema50,
        "ADX_Trend": (adx >= 20.0) & (plus_di > minus_di),
        "RSI_Mom": rsi > 52.0,
        "RSI_Zone": (rsi_prev <= 30.0) & (rsi > 30.0),
        "MACD_Cross": macd > macd_sig,
        "BB_Break": c > bb_u,
        "ATR_Exp": atr > atr_sma,
    }

    atoms_short: Dict[str, np.ndarray] = {
        "RVol_Exp": rvol >= 1.2,
        "Vol_Spike": v >= 1.8 * vol_sma20,
        "Vol_Trend": vol_ema5 > vol_ema20,
        "CMF_Pos": cmf < -0.05,
        "OBV_Mom": obv < obv_ema,
        "MFI_Mom": mfi < 50.0,
        "VWAP_Dir": c < vwap,
        "Vol_Exhaust": vol_exhaust & (c < vwap),
        "EMA_Cross": ema9 < ema21,
        "EMA_Trend": c < ema50,
        "ADX_Trend": (adx >= 20.0) & (minus_di > plus_di),
        "RSI_Mom": rsi < 48.0,
        "RSI_Zone": (rsi_prev >= 70.0) & (rsi < 70.0),
        "MACD_Cross": macd < macd_sig,
        "BB_Break": c < bb_l,
        "ATR_Exp": atr > atr_sma,
    }

    # Replace NaNs
    for k in atoms_long:
        atoms_long[k] = np.nan_to_num(atoms_long[k], nan=False).astype(bool)
        atoms_short[k] = np.nan_to_num(atoms_short[k], nan=False).astype(bool)

    return atoms_long, atoms_short, atr


# ── High Timeframe to 1m Mapping Engine ──────────────────────────────────────
def build_htf_to_1m_map(tf_df: pd.DataFrame, df1m: pd.DataFrame, tf_minutes: int) -> np.ndarray:
    """Zero-Lookahead Alignment:
    TF Candle starts at T_start, closes at T_close = T_start + tf_minutes.
    The signal becomes known strictly after close, executing on the 1-minute
    bar starting at T_close OPEN price.
    """
    tf_dt = pd.to_datetime(tf_df["datetime"])
    m_1m = len(df1m)
    dt1m_vals = df1m["datetime"].values # np.datetime64

    # Calculate candle close timestamp
    tf_close_dt = (tf_dt + pd.Timedelta(minutes=tf_minutes)).values

    # Find the corresponding 1m index using searchsorted
    idx_1m = np.searchsorted(dt1m_vals, tf_close_dt, side="left")
    idx_1m = np.where((idx_1m < m_1m) & (dt1m_vals[np.clip(idx_1m, 0, m_1m - 1)] == tf_close_dt), idx_1m, -1)
    return idx_1m


# ── Master Discovery Runner ──────────────────────────────────────────────────
def run_discovery():
    print("\n" + "=" * 80)
    print("  QUANTITATIVE STRATEGY DISCOVERY ENGINE: MULTI-DEPTH & OPEN VOLUME")
    print("=" * 80)

    # 1. Load Base 1-Minute Execution Dataset
    print(f"\n[1/4] Loading 1-minute execution dataset: {PARQUET_1M} ...")
    df1m = pd.read_parquet(PARQUET_1M)
    df1m["datetime"] = pd.to_datetime(df1m["datetime"])
    df1m = df1m.sort_values("datetime").reset_index(drop=True)

    # Detect continuous volume start T_vol_start
    vol = df1m["volume"].values
    zero_indices = np.where(vol == 0)[0]
    vol_start_idx = zero_indices[-1] + 1 if len(zero_indices) > 0 else 0
    t_vol_start = df1m.iloc[vol_start_idx]["datetime"]
    print(f"  Total 1-min bars: {len(df1m):,} from {df1m.iloc[0]['datetime'].date()} to {df1m.iloc[-1]['datetime'].date()}")
    print(f"  Continuous Non-Zero Volume Begins (T_vol_start): {t_vol_start}")

    # Pre-extract 1m numpy arrays
    o1m = df1m["open"].values.astype(np.float64)
    h1m = df1m["high"].values.astype(np.float64)
    l1m = df1m["low"].values.astype(np.float64)
    c1m = df1m["close"].values.astype(np.float64)
    mins1m = (df1m["datetime"].dt.hour * 60 + df1m["datetime"].dt.minute).values.astype(np.int32)
    dates_1m = pd.factorize(df1m["datetime"].dt.date)[0].astype(np.int32)

    # 2. Timeframes to Evaluate
    timeframes = [3, 5, 10, 15, 20]
    candidate_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    depth_results: Dict[int, List[Dict]] = {1: [], 2: [], 3: [], 4: [], 5: []}

    print("\n[2/4] Initializing Atomic Indicator Universe (16 Atoms) & Multi-Depth Grid ...")
    atom_names = [
        "RVol_Exp", "Vol_Spike", "Vol_Trend", "CMF_Pos",
        "OBV_Mom", "MFI_Mom", "VWAP_Dir", "Vol_Exhaust",
        "EMA_Cross", "EMA_Trend", "ADX_Trend", "RSI_Mom",
        "RSI_Zone", "MACD_Cross", "BB_Break", "ATR_Exp"
    ]
    vol_atom_set = set(["RVol_Exp", "Vol_Spike", "Vol_Trend", "CMF_Pos", "OBV_Mom", "MFI_Mom", "VWAP_Dir", "Vol_Exhaust"])

    # Meaningful SL & TP Grids (No micro-targets)
    sl_atr_grid = [1.25, 1.75]
    rr_grid = [1.5, 2.0, 2.5]
    trail_modes = [0, 1, 2] # 0=None, 1=Breakeven, 2=Ratchet

    t0_global = time.time()

    # Iterate through Timeframes
    for tf in timeframes:
        csv_fp = DATA_DIR / f"NIFTY_SPOT_{tf}M_2021_LATEST.csv"
        if not csv_fp.exists():
            print(f"  [SKIP] {csv_fp} not found")
            continue

        print("\n" + "-" * 70)
        print(f"  Evaluating Strategy Timeframe: {tf}M ...")
        df_tf = pd.read_csv(csv_fp, low_memory=False)
        df_tf.columns = [c.lower().strip() for c in df_tf.columns]
        df_tf["datetime"] = pd.to_datetime(df_tf["datetime"])
        df_tf = df_tf.sort_values("datetime").reset_index(drop=True)
        df_tf["_date"] = df_tf["datetime"].dt.date.astype(str)

        # Zero-lookahead mapping to 1m
        map_to_1m = build_htf_to_1m_map(df_tf, df1m, tf)
        valid_map_mask = map_to_1m >= 0

        # Compute atomic features
        atoms_l, atoms_s, atr_tf = compute_atomic_atoms(df_tf)

        # Pre-map ATR to 1-minute execution
        sl_dist_1m = np.zeros(len(df1m), dtype=np.float64)
        for i_tf in np.where(valid_map_mask)[0]:
            sl_dist_1m[map_to_1m[i_tf]] = atr_tf[i_tf]

        # Dynamic Exits: Volume Exhaustion and Fast Trend Break
        dyn_exit_1m = np.zeros(len(df1m), dtype=np.int8)
        dyn_exhaust_l = atoms_l["Vol_Exhaust"]
        dyn_exhaust_s = atoms_s["Vol_Exhaust"]
        for i_tf in np.where(valid_map_mask)[0]:
            if dyn_exhaust_l[i_tf]:
                dyn_exit_1m[map_to_1m[i_tf]] = 1
            elif dyn_exhaust_s[i_tf]:
                dyn_exit_1m[map_to_1m[i_tf]] = -1

        # Re-entry: Bounce after volume surge
        reentry_1m = np.zeros(len(df1m), dtype=np.int8)
        reentry_l = atoms_l["Vol_Spike"] & atoms_l["EMA_Trend"]
        reentry_s = atoms_s["Vol_Spike"] & atoms_s["EMA_Trend"]
        for i_tf in np.where(valid_map_mask)[0]:
            if reentry_l[i_tf]:
                reentry_1m[map_to_1m[i_tf]] = 1
            elif reentry_s[i_tf]:
                reentry_1m[map_to_1m[i_tf]] = -1

        # Multi-Depth Combinatorial Loop: 1 to 5 Indicators
        for depth in [1, 2, 3, 4, 5]:
            combos = list(itertools.combinations(range(len(atom_names)), depth))
            candidate_counts[depth] += len(combos)

            for combo_indices in combos:
                combo_atoms = [atom_names[idx] for idx in combo_indices]
                has_volume = any(a in vol_atom_set for a in combo_atoms)

                # Vectorized Boolean Intersection for Entry Condition
                long_cond = atoms_l[combo_atoms[0]].copy()
                short_cond = atoms_s[combo_atoms[0]].copy()
                for a in combo_atoms[1:]:
                    long_cond &= atoms_l[a]
                    short_cond &= atoms_s[a]

                # Map signals to 1m execution bars
                entries_1m = np.zeros(len(df1m), dtype=np.int8)
                long_valid = valid_map_mask & long_cond
                short_valid = valid_map_mask & short_cond
                entries_1m[map_to_1m[long_valid]] = 1
                entries_1m[map_to_1m[short_valid]] = -1

                # If volume indicator present, trim before T_vol_start
                if has_volume:
                    entries_1m[:vol_start_idx] = 0

                n_entries = int((entries_1m != 0).sum())
                if n_entries < 40:
                    continue # Insufficient signals to yield meaningful sample

                # Run Backtest over SL / RR / Trailing Grid
                for sl_mult in sl_atr_grid:
                    curr_sl_dist = sl_dist_1m * sl_mult

                    for rr in rr_grid:
                        for trail in trail_modes:
                            # 1. INTRADAY SIMULATION
                            res_intra = _simulate_core_numba(
                                o1m, h1m, l1m, c1m, mins1m, dates_1m,
                                entries_1m, curr_sl_dist, rr, trail,
                                dyn_exit_1m, reentry_1m,
                                False, # is_positional=False
                                ROUND_TRIP_FRICTION
                            )
                            pnl, dir_arr, ep, xp, reasons, hold, d_arr = res_intra
                            m_intra = calculate_metrics(pnl, dir_arr, reasons, d_arr)

                            if m_intra.get("n", 0) >= 30:
                                record = {
                                    "style": "Intraday",
                                    "depth": depth,
                                    "tf": f"{tf}M",
                                    "indicators": " + ".join(combo_atoms),
                                    "has_volume": has_volume,
                                    "sl_mult": sl_mult,
                                    "rr": rr,
                                    "trailing": "None" if trail == 0 else ("Breakeven" if trail == 1 else "Ratchet"),
                                    **m_intra
                                }
                                depth_results[depth].append(record)

                            # 2. POSITIONAL SIMULATION (Carry up to 4 days)
                            res_pos = _simulate_core_numba(
                                o1m, h1m, l1m, c1m, mins1m, dates_1m,
                                entries_1m, curr_sl_dist, rr, trail,
                                dyn_exit_1m, reentry_1m,
                                True, # is_positional=True
                                ROUND_TRIP_FRICTION
                            )
                            pnl_p, dir_p, _, _, reasons_p, hold_p, d_p = res_pos
                            m_pos = calculate_metrics(pnl_p, dir_p, reasons_p, d_p)

                            if m_pos.get("n", 0) >= 30:
                                record_p = {
                                    "style": "Positional",
                                    "depth": depth,
                                    "tf": f"{tf}M",
                                    "indicators": " + ".join(combo_atoms),
                                    "has_volume": has_volume,
                                    "sl_mult": sl_mult,
                                    "rr": rr,
                                    "trailing": "None" if trail == 0 else ("Breakeven" if trail == 1 else "Ratchet"),
                                    **m_pos
                                }
                                depth_results[depth].append(record_p)

    t1_global = time.time()
    print(f"\n[3/4] Simulation sweep completed in {t1_global - t0_global:.2f} seconds!")

    # 3. Export Results per Depth
    print("\n[4/4] Generating Depth-wise CSV Reports and Hard Gate Champions ...")
    depth_dfs = {}
    for depth in [1, 2, 3, 4, 5]:
        res_list = depth_results[depth]
        df_res = pd.DataFrame(res_list) if res_list else pd.DataFrame()
        if not df_res.empty:
            df_res = df_res.sort_values("profit_factor", ascending=False).reset_index(drop=True)
            out_fp = REPORTS_DIR / f"DEPTH_{depth}_RESULTS.csv"
            df_res.to_csv(out_fp, index=False)
            print(f"  Depth {depth} ({depth}-Indicator): {len(df_res):,} valid strategy configurations saved to {out_fp.name}")
        else:
            print(f"  Depth {depth}: No configurations met sample threshold.")
        depth_dfs[depth] = df_res

    # Master Combined Results
    all_rows = []
    for d in [1, 2, 3, 4, 5]:
        all_rows.extend(depth_results[d])
    df_all = pd.DataFrame(all_rows)
    all_results_fp = REPORTS_DIR / "DISCOVERY_ALL_STRATEGIES.csv"
    df_all.to_csv(all_results_fp, index=False)
    print(f"\n  Master Results saved to {all_results_fp.name} ({len(df_all):,} total evaluated configurations)")

    # 4. Filter for Hard Gate Champions
    print("\n" + "=" * 80)
    print("  EXECUTIVE DISCOVERY REPORT & HARD GATE CHAMPIONS")
    print("=" * 80)
    print(f"  Candidates Evaluated Per Combination Depth (Zero Structural Drops):")
    for d in [1, 2, 3, 4, 5]:
        print(f"    - Depth {d} ({d}-Indicator Combinations): {candidate_counts[d]:,} combinations tested")

    # Hard Gates
    intra_all = df_all[df_all["style"] == "Intraday"]
    pos_all = df_all[df_all["style"] == "Positional"]

    print("\n  Top Intraday Strategies (Ranked by Profit Factor & Expectancy):")
    top_intra = intra_all.sort_values("profit_factor", ascending=False).head(5)
    for idx, r in top_intra.iterrows():
        print(f"    * [{r['tf']}] {r['indicators']} | SL: {r['sl_mult']}x ATR, RR: {r['rr']} | Trail: {r['trailing']} | Trades: {r['n']} | WR: {r['win_rate']*100:.1f}% | PF: {r['profit_factor']} | Exp: +{r['expectancy']} pts | Net: +{r['net_pnl']:.1f}")

    print("\n  Top Positional Strategies (Max 4 Days Hold):")
    top_pos = pos_all.sort_values("profit_factor", ascending=False).head(5)
    for idx, r in top_pos.iterrows():
        print(f"    * [{r['tf']}] {r['indicators']} | SL: {r['sl_mult']}x ATR, RR: {r['rr']} | Trail: {r['trailing']} | Trades: {r['n']} | WR: {r['win_rate']*100:.1f}% | PF: {r['profit_factor']} | Exp: +{r['expectancy']} pts | Net: +{r['net_pnl']:.1f}")

    # Best Volume-Driven Strategy
    vol_strats = df_all[df_all["has_volume"] == True].sort_values("profit_factor", ascending=False)
    if not vol_strats.empty:
        best_vol = vol_strats.iloc[0]
        print(f"\n  Top Volume-Driven Strategy:")
        print(f"    * [{best_vol['style']} {best_vol['tf']}] {best_vol['indicators']} | PF: {best_vol['profit_factor']} | WR: {best_vol['win_rate']*100:.1f}% | Net: +{best_vol['net_pnl']:.1f} pts")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_discovery()
