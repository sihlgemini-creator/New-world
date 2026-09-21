"""
NIFTY Fresh Comprehensive Volume + Price + VWAP Strategy Discovery Engine
==========================================================================
Strict Backtest Window: 2025-11-03 (03/11/2025) Onward.
Timeframes: 1m, 2m, 3m, 4m, 5m, 6m, 7m, 8m, 9m, 10m.
Depths: 1, 2, 3, 4, 5 Indicator Combinations Evaluated Deterministically.
Zero Lookahead, HTF Signal Confirmed at Close -> Executed on 1m Open.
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

# ── Paths & Setup ────────────────────────────────────────────────────────────
WORKSPACE_ROOT = Path(r"D:\volume testing")
DATA_DIR = WORKSPACE_ROOT / "NIFTY_RESAMPLED_1_20M"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

START_DATE_STR = "2025-11-03 09:15:00"
START_TS = pd.Timestamp(START_DATE_STR)

ROUND_TRIP_FRICTION = 4.0  # 1.0 entry slippage + 1.0 exit slippage + 2.0 statutory/brokerage

# ── Numba High-Speed Multi-State Execution Core ──────────────────────────────
@njit(cache=True)
def _simulate_intraday_numba(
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
    round_trip: float,
):
    n = len(opens)
    max_trades = 35000

    t_pnl = np.empty(max_trades, np.float64)
    t_gross = np.empty(max_trades, np.float64)
    t_dir = np.empty(max_trades, np.int8)
    t_entry_p = np.empty(max_trades, np.float64)
    t_exit_p = np.empty(max_trades, np.float64)
    t_reason = np.empty(max_trades, np.int8)  # 0=SL, 1=TP, 2=TRAIL, 3=DYN_EXIT, 4=EOD
    t_hold = np.empty(max_trades, np.int32)
    t_date = np.empty(max_trades, np.int32)

    nt = 0
    pos = 0  # 0=FLAT, 1=LONG, -1=SHORT
    entry_p = 0.0
    sl_p = 0.0
    tp_p = 0.0
    entry_bar = 0
    entry_day = 0
    init_risk = 0.0
    last_exit_bar = -9999
    last_exit_dir = 0

    for i in range(n):
        # 1. Active Position Management
        if pos != 0:
            bh = highs[i]
            bl = lows[i]
            bc = closes[i]
            bo = opens[i]
            bm = minutes[i]

            ex_reason = -1
            ex_p = 0.0

            if pos == 1:  # LONG
                if bl <= sl_p:
                    ex_reason = 0 if trail_mode == 0 else 2
                    ex_p = sl_p if bo > sl_p else bo  # Gap handling
                elif bh >= tp_p:
                    ex_reason = 1
                    ex_p = tp_p if bo < tp_p else bo
                elif dynamic_exits[i] == 1:
                    ex_reason = 3
                    ex_p = bo
                elif bm >= 915:  # 15:15 EOD Squareoff
                    ex_reason = 4
                    ex_p = bc
                elif trail_mode > 0:
                    r_achieved = (bh - entry_p) / init_risk
                    if trail_mode == 1 and r_achieved >= 1.0:
                        if sl_p < entry_p:
                            sl_p = entry_p  # Move to Breakeven
                    elif trail_mode == 2 and r_achieved >= 1.0:
                        new_sl = bh - init_risk
                        if new_sl > sl_p:
                            sl_p = new_sl  # Dynamic Ratchet
            else:  # SHORT
                if bh >= sl_p:
                    ex_reason = 0 if trail_mode == 0 else 2
                    ex_p = sl_p if bo < sl_p else bo
                elif bl <= tp_p:
                    ex_reason = 1
                    ex_p = tp_p if bo > tp_p else bo
                elif dynamic_exits[i] == -1:
                    ex_reason = 3
                    ex_p = bo
                elif bm >= 915:  # 15:15 EOD Squareoff
                    ex_reason = 4
                    ex_p = bc
                elif trail_mode > 0:
                    r_achieved = (entry_p - bl) / init_risk
                    if trail_mode == 1 and r_achieved >= 1.0:
                        if sl_p > entry_p:
                            sl_p = entry_p  # Breakeven
                    elif trail_mode == 2 and r_achieved >= 1.0:
                        new_sl = bl + init_risk
                        if new_sl < sl_p:
                            sl_p = new_sl  # Ratchet

            if ex_reason >= 0:
                if nt < max_trades:
                    gross = pos * (ex_p - entry_p)
                    pnl = gross - round_trip
                    t_gross[nt] = gross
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

        # 2. Entry & Re-Entry Logic
        if pos == 0:
            bm = minutes[i]
            if 559 <= bm <= 900:  # 09:19 to 15:00
                trigger_dir = 0

                # Re-entry check: if exited within last 12 bars and re-entry signal triggers in same direction
                if (i - last_exit_bar <= 12) and (last_exit_dir != 0):
                    if reentries[i] == last_exit_dir:
                        trigger_dir = last_exit_dir

                # Standard entry
                if trigger_dir == 0 and entries[i] != 0:
                    trigger_dir = entries[i]

                if trigger_dir != 0:
                    pos = trigger_dir
                    entry_p = opens[i]
                    entry_bar = i
                    entry_day = date_idx[i]
                    init_risk = sl_distances[i]
                    if init_risk < 15.0:
                        init_risk = 15.0  # Enforce meaningful minimum distance

                    if pos == 1:
                        sl_p = entry_p - init_risk
                        tp_p = entry_p + init_risk * rr
                    else:
                        sl_p = entry_p + init_risk
                        tp_p = entry_p - init_risk * rr

    return (t_pnl[:nt], t_gross[:nt], t_dir[:nt], t_entry_p[:nt], t_exit_p[:nt],
            t_reason[:nt], t_hold[:nt], t_date[:nt])


def calculate_metrics(pnl: np.ndarray, gross: np.ndarray, reasons: np.ndarray, date_arr: np.ndarray) -> Dict:
    n = len(pnl)
    if n == 0:
        return {"n": 0, "status": "no_trades"}

    wins = pnl > 0
    losses = ~wins
    nw = int(wins.sum())
    nl = int(losses.sum())

    avg_w = float(pnl[wins].mean()) if nw > 0 else 0.0
    avg_l = float(pnl[losses].mean()) if nl > 0 else 0.0
    gw = float(pnl[wins].sum()) if nw > 0 else 0.0
    gl = float(abs(pnl[losses].sum())) if nl > 0 else 1e-6
    pf = gw / gl
    net_pnl = float(pnl.sum())
    gross_pnl = float(gross.sum())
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
        "gross_pnl": round(gross_pnl, 2),
        "friction": round(n * ROUND_TRIP_FRICTION, 2),
        "net_pnl": round(net_pnl, 2),
        "max_drawdown": round(max_dd, 2),
        "sharpe": round(sharpe, 3),
        "trades_per_day": round(n / n_days, 2) if n_days else 0.0,
        "n_days": n_days,
        "tp_exits": int((reasons == 1).sum()),
        "sl_exits": int((reasons == 0).sum()),
        "trail_exits": int((reasons == 2).sum()),
        "dyn_exits": int((reasons == 3).sum()),
        "eod_exits": int((reasons == 4).sum()),
    }


# ── Expanded VWAP, Volume, & Technical Feature Engineering ──────────────────
def compute_comprehensive_atoms(df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Generates 20 distinct atomic features spanning VWAP, Volume, Price-Volume, and Confluence."""
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float)

    # 1. Comprehensive Session VWAP & Bands
    tp = (h + l + c) / 3.0
    dates = df["_date"].values if "_date" in df.columns else df["datetime"].dt.date.values
    vwap = np.full(len(df), np.nan)
    vwap_std = np.full(len(df), np.nan)

    for d in pd.Series(dates).unique():
        idx = np.where(dates == d)[0]
        cum_tpv = np.cumsum(tp[idx] * v[idx])
        cum_vol = np.cumsum(v[idx])
        cum_vol = np.where(cum_vol == 0, 1e-10, cum_vol)
        vd = cum_tpv / cum_vol
        vwap[idx] = vd
        dev = tp[idx] - vd
        vwap_std[idx] = np.sqrt(np.cumsum(dev**2) / np.arange(1, len(idx) + 1))

    vwap_std = np.where(np.isnan(vwap_std) | (vwap_std < 1.0), 5.0, vwap_std)
    vwap_upper1 = vwap + 1.0 * vwap_std
    vwap_lower1 = vwap - 1.0 * vwap_std
    vwap_upper2 = vwap + 2.0 * vwap_std
    vwap_lower2 = vwap - 2.0 * vwap_std

    # VWAP Slope
    vwap_prev = pd.Series(vwap).shift(1).values
    vwap_slope_up = vwap > vwap_prev
    vwap_slope_dn = vwap < vwap_prev

    # VWAP Crossover & Reclaim / Reject
    c_prev = pd.Series(c).shift(1).values
    vwap_cross_up = (c > vwap) & (c_prev <= vwap_prev)
    vwap_cross_dn = (c < vwap) & (c_prev >= vwap_prev)

    # Reclaim: Was below for >= 2 bars, now reclaims above VWAP
    c_prev2 = pd.Series(c).shift(2).values
    vwap_prev2 = pd.Series(vwap).shift(2).values
    vwap_reclaim_up = (c > vwap) & (c_prev <= vwap_prev) & (c_prev2 <= vwap_prev2)
    vwap_reclaim_dn = (c < vwap) & (c_prev >= vwap_prev) & (c_prev2 >= vwap_prev2)

    # Pullback to VWAP: Close > VWAP, Low within 0.3 std of VWAP, Close closes above VWAP
    vwap_pullback_up = (c > vwap) & (l <= vwap + 0.35 * vwap_std) & (c > o)
    vwap_pullback_dn = (c < vwap) & (h >= vwap - 0.35 * vwap_std) & (c < o)

    # 2. Volume-Derived Features
    vol_sma10 = talib.SMA(v, 10)
    vol_sma20 = talib.SMA(v, 20)
    vol_sma10 = np.where(vol_sma10 == 0, 1e-3, vol_sma10)
    vol_sma20 = np.where(vol_sma20 == 0, 1e-3, vol_sma20)
    rvol20 = v / vol_sma20

    vol_ema5 = talib.EMA(v, 5)
    vol_ema20 = talib.EMA(v, 20)
    vol_trend_up = vol_ema5 > vol_ema20
    vol_trend_dn = vol_ema5 < vol_ema20

    vol_spike = v >= 1.8 * vol_sma20
    v_prev = pd.Series(v).shift(1).values
    vol_accel = v >= 1.4 * np.where(v_prev == 0, 1.0, v_prev)

    # Volume Persistence: at least 3 of last 5 bars > 1.1 * SMA10
    v_abv_sma = (v > 1.1 * vol_sma10).astype(float)
    vol_persist = pd.Series(v_abv_sma).rolling(5, min_periods=3).sum().values >= 3.0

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

    # 3. Price + Volume Custom Features
    rng = h - l
    body = np.abs(c - o)
    atr = talib.ATR(h, l, c, 14)
    atr_sma = talib.SMA(atr, 20)
    med_atr = float(np.nanmedian(atr))
    atr = np.where(np.isnan(atr), med_atr, atr)

    bull_highvol = (c > o) & (rvol20 >= 1.25)
    bear_highvol = (c < o) & (rvol20 >= 1.25)
    vol_exhaust = (rvol20 >= 1.6) & (body < 0.35 * np.where(rng == 0, 1.0, rng))  # Absorption
    range_vol_exp = (rng > atr) & (rvol20 >= 1.3)  # Large Range Volume Breakout

    # 4. Standard Technical Indicators
    ema9 = talib.EMA(c, 9)
    ema21 = talib.EMA(c, 21)
    ema50 = talib.EMA(c, 50)
    rsi = talib.RSI(c, 14)
    rsi_prev = pd.Series(rsi).shift(1).values
    macd, macd_sig, _ = talib.MACD(c, 12, 26, 9)
    bb_u, bb_m, bb_l = talib.BBANDS(c, 20, 2.0, 2.0)

    # 5. Composite Atomic Dictionary (20 Curated Distinct Atoms)
    atoms_l: Dict[str, np.ndarray] = {
        # VWAP Group (6)
        "VWAP_Abv": c > vwap,
        "VWAP_Cross": vwap_cross_up,
        "VWAP_Reclaim": vwap_reclaim_up,
        "VWAP_Pullback": vwap_pullback_up,
        "VWAP_Slope": vwap_slope_up,
        "VWAP_Dev1_Break": c > vwap_upper1,
        # Volume Group (6)
        "RVol_Exp": rvol20 >= 1.25,
        "Vol_Spike": vol_spike,
        "Vol_Trend": vol_trend_up,
        "Vol_Persist": vol_persist,
        "CMF_Pos": cmf > 0.04,
        "OBV_Mom": obv > obv_ema,
        # Price-Volume Interaction Group (4)
        "Bull_HighVol": bull_highvol,
        "Range_Vol_Exp": range_vol_exp & (c > o),
        "VWAP_Vol_Break": vwap_cross_up & (rvol20 >= 1.2),
        "VWAP_Vol_Reclaim": vwap_reclaim_up & (rvol20 >= 1.15),
        # Technical Confluence Group (4)
        "EMA_Cross": ema9 > ema21,
        "EMA_Trend": c > ema50,
        "RSI_Mom": rsi > 52.0,
        "MACD_Cross": macd > macd_sig,
    }

    atoms_s: Dict[str, np.ndarray] = {
        # VWAP Group (6)
        "VWAP_Abv": c < vwap,
        "VWAP_Cross": vwap_cross_dn,
        "VWAP_Reclaim": vwap_reclaim_dn,
        "VWAP_Pullback": vwap_pullback_dn,
        "VWAP_Slope": vwap_slope_dn,
        "VWAP_Dev1_Break": c < vwap_lower1,
        # Volume Group (6)
        "RVol_Exp": rvol20 >= 1.25,
        "Vol_Spike": vol_spike,
        "Vol_Trend": vol_trend_up,
        "Vol_Persist": vol_persist,
        "CMF_Pos": cmf < -0.04,
        "OBV_Mom": obv < obv_ema,
        # Price-Volume Interaction Group (4)
        "Bull_HighVol": bear_highvol,
        "Range_Vol_Exp": range_vol_exp & (c < o),
        "VWAP_Vol_Break": vwap_cross_dn & (rvol20 >= 1.2),
        "VWAP_Vol_Reclaim": vwap_reclaim_dn & (rvol20 >= 1.15),
        # Technical Confluence Group (4)
        "EMA_Cross": ema9 < ema21,
        "EMA_Trend": c < ema50,
        "RSI_Mom": rsi < 48.0,
        "MACD_Cross": macd < macd_sig,
    }

    # Dynamic Exits & Re-Entry Signals
    dyn_exit_l = (c < vwap) | (vol_exhaust & (c > vwap))
    dyn_exit_s = (c > vwap) | (vol_exhaust & (c < vwap))
    reentry_l = vwap_pullback_up | (vol_spike & (c > vwap))
    reentry_s = vwap_pullback_dn | (vol_spike & (c < vwap))

    # Sanitize boolean arrays
    for k in atoms_l:
        atoms_l[k] = np.nan_to_num(atoms_l[k], nan=False).astype(bool)
        atoms_s[k] = np.nan_to_num(atoms_s[k], nan=False).astype(bool)

    dyn_exit_l = np.nan_to_num(dyn_exit_l, nan=False).astype(bool)
    dyn_exit_s = np.nan_to_num(dyn_exit_s, nan=False).astype(bool)
    reentry_l = np.nan_to_num(reentry_l, nan=False).astype(bool)
    reentry_s = np.nan_to_num(reentry_s, nan=False).astype(bool)

    return atoms_l, atoms_s, atr, dyn_exit_l, dyn_exit_s, reentry_l, reentry_s


# ── Strict Zero-Lookahead Alignment Engine ──────────────────────────────────
def build_zero_lookahead_map(tf_df: pd.DataFrame, df1m: pd.DataFrame, tf_minutes: int) -> np.ndarray:
    """Candle [T_start, T_close] signal confirmed at T_close.
    Executed on 1-minute bar starting at T_close OPEN price.
    """
    tf_dt = pd.to_datetime(tf_df["datetime"])
    m_1m = len(df1m)
    dt1m_vals = df1m["datetime"].values

    tf_close_dt = (tf_dt + pd.Timedelta(minutes=tf_minutes)).values
    idx_1m = np.searchsorted(dt1m_vals, tf_close_dt, side="left")
    idx_1m = np.where((idx_1m < m_1m) & (dt1m_vals[np.clip(idx_1m, 0, m_1m - 1)] == tf_close_dt), idx_1m, -1)
    return idx_1m


# ── Master Discovery Orchestrator ────────────────────────────────────────────
def run_vwap_volume_discovery():
    print("=" * 80)
    print("  FRESH NIFTY VOLUME + PRICE + VWAP STRATEGY DISCOVERY ENGINE")
    print(f"  Strict Backtest Window: {START_DATE_STR} Onwards (Zero Pre-03/11 Trades)")
    print("=" * 80)

    # 1. Load Clean 1-Minute Execution Dataset (From 2025-11-03)
    fp_1m = DATA_DIR / "NIFTY_SPOT_1M_2021_LATEST.csv"
    print(f"\n[1/5] Loading 1-minute execution dataset: {fp_1m.name} ...")
    df1m_raw = pd.read_csv(fp_1m, low_memory=False)
    df1m_raw.columns = [c.lower().strip() for c in df1m_raw.columns]
    df1m_raw["datetime"] = pd.to_datetime(df1m_raw["datetime"], dayfirst=True, format="mixed")
    df1m_raw = df1m_raw.sort_values("datetime").reset_index(drop=True)

    # Strictly filter >= 2025-11-03
    df1m = df1m_raw[df1m_raw["datetime"] >= START_TS].reset_index(drop=True)
    print(f"  Total Clean 1-min bars: {len(df1m):,} from {df1m.iloc[0]['datetime']} to {df1m.iloc[-1]['datetime']}")
    print(f"  Zero-Volume contamination check: {(df1m['volume'] == 0).sum()} zero-vol bars")

    o1m = df1m["open"].values.astype(np.float64)
    h1m = df1m["high"].values.astype(np.float64)
    l1m = df1m["low"].values.astype(np.float64)
    c1m = df1m["close"].values.astype(np.float64)
    mins1m = (df1m["datetime"].dt.hour * 60 + df1m["datetime"].dt.minute).values.astype(np.int32)
    dates_1m = pd.factorize(df1m["datetime"].dt.date)[0].astype(np.int32)

    # 2. Timeframes to Evaluate
    timeframes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    atom_categories = {
        "VWAP": ["VWAP_Abv", "VWAP_Cross", "VWAP_Reclaim", "VWAP_Pullback", "VWAP_Slope", "VWAP_Dev1_Break"],
        "Volume": ["RVol_Exp", "Vol_Spike", "Vol_Trend", "Vol_Persist", "CMF_Pos", "OBV_Mom"],
        "Price_Vol": ["Bull_HighVol", "Range_Vol_Exp", "VWAP_Vol_Break", "VWAP_Vol_Reclaim"],
        "Technical": ["EMA_Cross", "EMA_Trend", "RSI_Mom", "MACD_Cross"],
    }
    all_atom_names = list(itertools.chain.from_iterable(atom_categories.values()))
    print(f"\n[2/5] Initialized {len(all_atom_names)} Atomic Features across 4 Functional Domains.")

    # Meaningful Risk Grids
    sl_atr_grid = [1.0, 1.5, 2.0]
    rr_grid = [1.2, 1.5, 2.0, 2.5, 3.0]
    trail_modes = [0, 1, 2]  # 0=None, 1=Breakeven, 2=Ratchet

    depth_results: Dict[int, List[Dict]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    tf_best_results: Dict[int, Dict] = {}
    candidate_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    t0_global = time.time()

    # 3. Timeframe Loop
    for tf in timeframes:
        csv_fp = DATA_DIR / f"NIFTY_SPOT_{tf}M_2021_LATEST.csv"
        if not csv_fp.exists():
            print(f"  [SKIP] {csv_fp.name} not found")
            continue

        print("\n" + "-" * 75)
        print(f"  Evaluating Strategy Timeframe: {tf}M (Strictly from 03/11/2025) ...")

        df_raw = pd.read_csv(csv_fp, low_memory=False)
        df_raw.columns = [c.lower().strip() for c in df_raw.columns]
        df_raw["datetime"] = pd.to_datetime(df_raw["datetime"], dayfirst=True, format="mixed")
        df_raw = df_raw.sort_values("datetime").reset_index(drop=True)

        # Strictly filter >= 2025-11-03
        df_tf = df_raw[df_raw["datetime"] >= START_TS].reset_index(drop=True)
        df_tf["_date"] = df_tf["datetime"].dt.date.astype(str)
        print(f"  TF={tf}M rows: {len(df_tf):,} bars")

        # Zero-lookahead mapping to 1m execution
        map_to_1m = build_zero_lookahead_map(df_tf, df1m, tf)
        valid_map_mask = map_to_1m >= 0

        # Compute all 20 atomic features
        atoms_l, atoms_s, atr_tf, dyn_ex_l, dyn_ex_s, re_l, re_s = compute_comprehensive_atoms(df_tf)

        # Map execution arrays to 1m
        sl_dist_1m = np.zeros(len(df1m), dtype=np.float64)
        dyn_exit_1m = np.zeros(len(df1m), dtype=np.int8)
        reentry_1m = np.zeros(len(df1m), dtype=np.int8)

        for i_tf in np.where(valid_map_mask)[0]:
            k = map_to_1m[i_tf]
            sl_dist_1m[k] = atr_tf[i_tf]
            if dyn_ex_l[i_tf]:
                dyn_exit_1m[k] = 1
            elif dyn_ex_s[i_tf]:
                dyn_exit_1m[k] = -1

            if re_l[i_tf]:
                reentry_1m[k] = 1
            elif re_s[i_tf]:
                reentry_1m[k] = -1

        tf_best_pf = -1.0
        tf_best_record = None

        # Multi-Depth Combinatorial Evaluation: 1, 2, 3, 4, 5 Indicators
        for depth in [1, 2, 3, 4, 5]:
            combos = list(itertools.combinations(range(len(all_atom_names)), depth))
            candidate_counts[depth] += len(combos)

            for combo_indices in combos:
                combo_atoms = [all_atom_names[idx] for idx in combo_indices]

                # Categorize strategy structure
                has_vwap = any(a in atom_categories["VWAP"] or "VWAP" in a for a in combo_atoms)
                has_vol = any(a in atom_categories["Volume"] or "Vol" in a or "CMF" in a or "OBV" in a for a in combo_atoms)
                has_tech = any(a in atom_categories["Technical"] for a in combo_atoms)

                if has_vol and not has_vwap and not has_tech:
                    strat_type = "Volume-Only"
                elif has_vwap and not has_vol and not has_tech:
                    strat_type = "VWAP-Only"
                elif has_vol and has_vwap and not has_tech:
                    strat_type = "Volume + VWAP"
                elif has_vol and has_tech and not has_vwap:
                    strat_type = "Volume + Technical"
                elif has_vwap and has_tech and not has_vol:
                    strat_type = "VWAP + Technical"
                else:
                    strat_type = "Volume + VWAP + Technical"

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

                n_entries = int((entries_1m != 0).sum())
                if n_entries == 0:
                    continue  # No trades possible

                # Evaluate across Risk Grid (No trade limit, run broad discovery)
                for sl_mult in sl_atr_grid:
                    curr_sl_dist = sl_dist_1m * sl_mult

                    for rr in rr_grid:
                        for trail in trail_modes:
                            pnl, gross, dir_arr, ep, xp, reasons, hold, d_arr = _simulate_intraday_numba(
                                o1m, h1m, l1m, c1m, mins1m, dates_1m,
                                entries_1m, curr_sl_dist, rr, trail,
                                dyn_exit_1m, reentry_1m,
                                ROUND_TRIP_FRICTION
                            )
                            m = calculate_metrics(pnl, gross, reasons, d_arr)
                            if m.get("n", 0) >= 10:  # Minimum valid statistical sample
                                record = {
                                    "tf": f"{tf}M",
                                    "depth": depth,
                                    "type": strat_type,
                                    "indicators": " + ".join(combo_atoms),
                                    "sl_mult": sl_mult,
                                    "rr": rr,
                                    "trailing": "None" if trail == 0 else ("Breakeven" if trail == 1 else "Ratchet"),
                                    **m
                                }
                                depth_results[depth].append(record)

                                if record["profit_factor"] > tf_best_pf:
                                    tf_best_pf = record["profit_factor"]
                                    tf_best_record = record

        if tf_best_record:
            tf_best_results[tf] = tf_best_record
            print(f"  [TF={tf}M Best] {tf_best_record['indicators']} | PF: {tf_best_record['profit_factor']} | WR: {tf_best_record['win_rate']*100:.1f}% | Trades: {tf_best_record['n']} | Net: +{tf_best_record['net_pnl']} pts")

    t1_global = time.time()
    print(f"\n[4/5] Multi-depth simulation sweep completed in {t1_global - t0_global:.2f} seconds!")

    # 4. Generate Comprehensive Multi-Sheet Output Workbook & CSVs
    print("\n[5/5] Exporting Full Multi-Category Results & Master Workbook ...")
    all_records = []
    for d in [1, 2, 3, 4, 5]:
        all_records.extend(depth_results[d])

    df_all = pd.DataFrame(all_records)
    if df_all.empty:
        print("  [ERROR] No valid configurations found.")
        return

    # Master CSV
    master_fp = REPORTS_DIR / "VWAP_VOLUME_DISCOVERY_ALL.csv"
    df_all.to_csv(master_fp, index=False)
    print(f"  Master Results Saved: {master_fp.name} ({len(df_all):,} evaluated configurations)")

    # Depth CSVs
    for d in [1, 2, 3, 4, 5]:
        sub_df = pd.DataFrame(depth_results[d])
        if not sub_df.empty:
            sub_df = sub_df.sort_values("profit_factor", ascending=False).reset_index(drop=True)
            sub_fp = REPORTS_DIR / f"VWAP_VOLUME_DEPTH_{d}.csv"
            sub_df.to_csv(sub_fp, index=False)
            print(f"  Depth {d} Results: {len(sub_df):,} configurations saved to {sub_fp.name}")

    # Generate Multi-Sheet Excel Workbook
    excel_fp = REPORTS_DIR / "NIFTY_VWAP_VOLUME_RESEARCH_WORKBOOK.xlsx"
    with pd.ExcelWriter(excel_fp, engine="openpyxl") as writer:
        # 1. Executive Summary
        exec_summary = pd.DataFrame([
            {"Metric": "Backtest Start Date", "Value": START_DATE_STR},
            {"Metric": "Total Strategy Configurations Evaluated", "Value": len(df_all)},
            {"Metric": "Timeframes Evaluated", "Value": "1m, 2m, 3m, 4m, 5m, 6m, 7m, 8m, 9m, 10m"},
            {"Metric": "Combination Depths", "Value": "1, 2, 3, 4, 5 Indicators"},
            {"Metric": "Execution Fills", "Value": "Strict Zero-Lookahead on 1-Minute Open"},
            {"Metric": "Friction Model", "Value": "4.0 NIFTY index points round-trip"},
            {"Metric": "Depth 1 Combinations Tested", "Value": candidate_counts[1]},
            {"Metric": "Depth 2 Combinations Tested", "Value": candidate_counts[2]},
            {"Metric": "Depth 3 Combinations Tested", "Value": candidate_counts[3]},
            {"Metric": "Depth 4 Combinations Tested", "Value": candidate_counts[4]},
            {"Metric": "Depth 5 Combinations Tested", "Value": candidate_counts[5]},
        ])
        exec_summary.to_excel(writer, sheet_name="Executive_Summary", index=False)

        # 2. Timeframe Summary (Best per TF)
        tf_df = pd.DataFrame(list(tf_best_results.values()))
        tf_df.to_excel(writer, sheet_name="Timeframe_Summary", index=False)

        # 3. Strategy Types
        for stype in ["Volume-Only", "VWAP-Only", "Volume + VWAP"]:
            st_df = df_all[df_all["type"] == stype].sort_values("profit_factor", ascending=False).head(500)
            sheet_title = stype.replace("+", "Plus").replace(" ", "_")[:31]
            st_df.to_excel(writer, sheet_name=sheet_title, index=False)

        # 4. Top Win Rate & Top Profit
        df_all.sort_values("win_rate", ascending=False).head(500).to_excel(writer, sheet_name="Top_Win_Rate", index=False)
        df_all.sort_values("net_pnl", ascending=False).head(500).to_excel(writer, sheet_name="Top_Profit", index=False)
        df_all.sort_values("expectancy", ascending=False).head(500).to_excel(writer, sheet_name="Top_Expectancy", index=False)

        # 5. Top Qualifying Strategies (High PF + Meaningful Samples)
        top_qual = df_all[(df_all["profit_factor"] >= 1.25) & (df_all["expectancy"] >= 15.0)].sort_values("profit_factor", ascending=False).head(500)
        top_qual.to_excel(writer, sheet_name="Top_Qualifying", index=False)

    print(f"  Multi-Sheet Excel Workbook Saved: {excel_fp.name}")

    # Print Executive Summary Report to Console
    print("\n" + "=" * 80)
    print("  EXECUTIVE DISCOVERY SUMMARY (FROM 03/11/2025 ONWARDS)")
    print("=" * 80)
    print("  Best Strategy For EACH Timeframe:")
    for tf in timeframes:
        if tf in tf_best_results:
            r = tf_best_results[tf]
            print(f"    * [{r['tf']:3s}] {r['indicators']} | SL: {r['sl_mult']}x, RR: {r['rr']} | Trail: {r['trailing']} | Trades: {r['n']} | WR: {r['win_rate']*100:.1f}% | PF: {r['profit_factor']} | Exp: +{r['expectancy']} pts | Net: +{r['net_pnl']} pts")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_vwap_volume_discovery()
