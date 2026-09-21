"""Clean Quantitative Research & Simulation Engine (V3 / Clean Run)
Zero lookahead, strictly causal, deterministic, single-source-of-truth.
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import talib
from numba import njit

# ----------------------------------------------------------------------
# 1. Authoritative Configuration Constants (Single Source of Truth)
# ----------------------------------------------------------------------
START_DATE = "2026-01-01"
ENTRY_AFTER = 9 * 60 + 19        # entries after 09:19
ENTRY_CUTOFF = 15 * 60           # no new intraday entries after 15:00
SQUAREOFF_MIN = 15 * 60 + 19     # squareoff at 15:19
MAX_HOLD_POS_BARS = 1500         # 4 trading days x 375 bars

TFS = list(range(1, 21))         # 1m to 20m

# Finite Exit Grid (32 exit configurations per stream)
RR_GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0]
TRAIL_CONFIGS = [
    {"mode": 0, "act_r": 0.0, "dist": 0.0, "name": "fixed"},
    {"mode": 1, "act_r": 1.0, "dist": 1.0, "name": "be_trail_1R_1x"},
    {"mode": 2, "act_r": 1.0, "dist": 1.0, "name": "pure_trail_1R_1x"},
    {"mode": 2, "act_r": 0.75, "dist": 0.75, "name": "pure_trail_075R_075x"},
]
TRACKS = ["intraday", "positional"]

# Total evaluations per signal stream = 8 RR x 4 Trail x 2 Tracks = 64 evaluations

# ----------------------------------------------------------------------
# 2. Data Preparation & Causal Entry Mapping
# ----------------------------------------------------------------------
_DATA_CACHE = {}

def load_clean_1m(data_dir=Path("d:/Ta-lib universal backtest/v2_exhaustive_research/data")):
    if "1m" in _DATA_CACHE:
        return _DATA_CACHE["1m"]
    df = pd.read_parquet(data_dir / "nifty_1m.parquet")
    df["datetime"] = pd.to_datetime(df["datetime"])
    if START_DATE:
        df = df[df["datetime"] >= pd.to_datetime(START_DATE)].reset_index(drop=True)
    dt = df["datetime"]
    minute = (dt.dt.hour * 60 + dt.dt.minute).to_numpy(np.int32)
    days = dt.dt.date.to_numpy()
    day_id = pd.factorize(days)[0].astype(np.int32)
    n_days = int(day_id.max() + 1)
    
    # Chronological 60% Train / 20% Val / 20% Test split by day
    bounds = [0, int(n_days * 0.6), int(n_days * 0.8), n_days]
    split_day = np.zeros(n_days, np.int8)
    split_day[bounds[1]:bounds[2]] = 1
    split_day[bounds[2]:] = 2
    split_bar = split_day[day_id]
    
    vol = df["volume"].to_numpy(np.float64) if "volume" in df.columns else np.zeros(len(df), np.float64)
    
    res = {
        "df": df,
        "n": len(df),
        "o": df["open"].to_numpy(np.float64),
        "h": df["high"].to_numpy(np.float64),
        "l": df["low"].to_numpy(np.float64),
        "c": df["close"].to_numpy(np.float64),
        "v": vol,
        "dt": dt.values,
        "minute": minute,
        "day_id": day_id,
        "split_of_bar": split_bar,
        "split_of_day": split_day,
        "n_days": n_days,
        "bounds": bounds
    }
    _DATA_CACHE["1m"] = res
    return res

def load_clean_tf(tf, data_dir=Path("d:/Ta-lib universal backtest/v2_exhaustive_research/data")):
    key = f"tf_{tf}"
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    df = pd.read_parquet(data_dir / f"nifty_{tf}m.parquet")
    df["datetime"] = pd.to_datetime(df["datetime"])
    if START_DATE:
        df = df[df["datetime"] >= pd.to_datetime(START_DATE)].reset_index(drop=True)
    _DATA_CACHE[key] = df
    return df

def get_causal_entry_map(tf):
    """Maps completed HTF candle index -> 1m executable entry bar index (T+1 OPEN).
    Zero Lookahead Rule:
      Candle starts at T_start, completes at T_start + tf minutes.
      The executable entry is strictly the 1m bar at timestamp >= (T_start + tf).
    """
    key = f"emap_{tf}"
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
        
    d1 = load_clean_1m()
    dt_1m = d1["df"]["datetime"]
    min_1m = d1["minute"]
    days_1m = d1["day_id"]
    n_1m = d1["n"]
    
    dtf = load_clean_tf(tf)
    dt_tf = dtf["datetime"]
    start_min = (dt_tf.dt.hour * 60 + dt_tf.dt.minute).to_numpy(np.int64)
    end_min = start_min + tf
    days_tf = pd.factorize(dt_tf.dt.date)[0].astype(np.int64)
    
    emap = np.full(len(dtf), -1, np.int64)
    j = 0
    for i in range(len(dtf)):
        t_day, t_min = days_tf[i], end_min[i]
        while j < n_1m - 1 and (days_1m[j] < t_day or (days_1m[j] == t_day and min_1m[j] < t_min)):
            j += 1
        if j < n_1m and days_1m[j] == t_day and min_1m[j] == t_min:
            emap[i] = j
            
    _DATA_CACHE[key] = emap
    return emap

# ----------------------------------------------------------------------
# 3. Causal Signal & ATR Stream Generation
# ----------------------------------------------------------------------
def _cu(x, lv):
    p = np.roll(x, 1); p[0] = np.nan
    return (p <= lv) & (x > lv)

def _cd(x, lv):
    p = np.roll(x, 1); p[0] = np.nan
    return (p >= lv) & (x < lv)

def build_macd_signals(tf, fast, slow, signal, arch):
    """Computes MACD and returns (long_signals, short_signals, atr_pts)."""
    df_tf = load_clean_tf(tf)
    c = df_tf["close"].to_numpy(np.float64)
    h = df_tf["high"].to_numpy(np.float64)
    l = df_tf["low"].to_numpy(np.float64)
    
    macd, macdsignal, macdhist = talib.MACD(c, fastperiod=fast, slowperiod=slow, signalperiod=signal)
    atr = talib.ATR(h, l, c, timeperiod=14)
    
    n = len(c)
    lo = np.zeros(n, dtype=bool)
    sh = np.zeros(n, dtype=bool)
    
    if arch == "cross":
        lo = _cu(macd, macdsignal)
        sh = _cd(macd, macdsignal)
    elif arch == "hist0":
        lo = _cu(macdhist, 0.0)
        sh = _cd(macdhist, 0.0)
    elif arch == "slope_k3":
        # Slope turn: macd turns upward/downward relative to 3 bars ago
        p = np.roll(macd, 3); p[:3] = np.nan
        lo = _cu(macd, p)
        sh = _cd(macd, p)
    else:
        raise ValueError(f"Unknown MACD archetype: {arch}")
        
    return lo, sh, atr

def make_causal_stream(tf, lo, sh, atr):
    """Converts TF signals into mapped 1m entry events with exact causal timestamps."""
    emap = get_causal_entry_map(tf)
    sig_dir = np.zeros(len(lo), np.int8)
    sig_dir[lo] = 1
    sig_dir[sh] = -1
    
    sel = sig_dir != 0
    candles = np.where(sel)[0]
    bars = emap[candles]
    
    ok = bars >= 0
    candles, bars = candles[ok], bars[ok]
    sl = atr[candles]
    valid = ~np.isnan(sl) & (sl > 0)
    
    return bars[valid].astype(np.int64), sig_dir[candles][valid].astype(np.int8), sl[valid].astype(np.float64)

# ----------------------------------------------------------------------
# 4. High-Performance Deterministic Simulation Core
# ----------------------------------------------------------------------
FLAT, LONG, SHORT = 0, 1, -1

@njit(cache=True)
def simulate_intraday_core(o, h, l, c, minute, day_id, bar_split,
                           ei_, ed_, sl_pts, tp_pts,
                           entry_after, entry_cutoff, squareoff_min,
                           trail_mode, trail_act_r, trail_dist_mult):
    n = len(o)
    n_ei = len(ei_)
    max_tr = min(n_ei, 5000)
    rec = np.empty((max_tr, 13), np.float64)
    ntr = 0; ei = 0
    i = 0; pos = FLAT
    entry_px = sl = tp = sl0 = mfe = mae = run_ext = 0.0
    entry_bar = 0; entry_day = 0; entry_min = 0
    
    while i < n:
        if pos == FLAT:
            while ei < n_ei and ei_[ei] < i:
                ei += 1
            if ei < n_ei and ei_[ei] == i:
                d = ed_[ei]
                ok = (minute[i] > entry_after and minute[i] <= entry_cutoff)
                nxtsame = (i + 1 < n) and (day_id[i + 1] == day_id[i])
                if ok and nxtsame:
                    pos = d; entry_px = o[i]; sl0 = sl_pts[ei]
                    if d == LONG:
                        sl = entry_px - sl0; tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl0; tp = entry_px - tp_pts[ei]
                    mfe = mae = run_ext = 0.0
                    entry_bar = i; entry_day = day_id[i]; entry_min = minute[i]
                ei += 1
            i += 1
        else:
            hh = h[i]; ll = l[i]
            if pos == LONG:
                if hh - entry_px > run_ext: run_ext = hh - entry_px
                if run_ext > mfe: mfe = run_ext
                if entry_px - ll > mae: mae = entry_px - ll
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px + run_ext - trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px > nsl: nsl = entry_px
                    if nsl > sl: sl = nsl
                hit_sl = ll <= sl; hit_tp = hh >= tp
            else:
                if entry_px - ll > run_ext: run_ext = entry_px - ll
                if run_ext > mfe: mfe = run_ext
                if hh - entry_px > mae: mae = hh - entry_px
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px - run_ext + trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px < nsl: nsl = entry_px
                    if nsl < sl: sl = nsl
                hit_sl = hh >= sl; hit_tp = ll <= tp
                
            exit_now = False; ex = 0.0; reason = -1
            last_bar = (i + 1 >= n) or (day_id[i + 1] != day_id[i])
            if hit_sl and hit_tp:
                exit_now = True; reason = 1; ex = sl
            elif hit_sl:
                exit_now = True; reason = 1; ex = sl
            elif hit_tp:
                exit_now = True; reason = 0; ex = tp
            elif minute[i] == squareoff_min - 1 and not last_bar and minute[i + 1] >= squareoff_min:
                exit_now = True; reason = 2; ex = o[i + 1]; i += 1
            elif last_bar:
                exit_now = True; reason = 3; ex = c[i]
                
            if exit_now:
                pts = (ex - entry_px) * pos
                if ntr < max_tr:
                    rec[ntr] = [entry_bar, i, pos, entry_px, ex, pts, mfe, mae,
                                reason, entry_day, minute[i], minute[entry_bar],
                                bar_split[entry_bar]]
                    ntr += 1
                pos = FLAT
            i += 1
            
    return rec[:ntr].copy()

@njit(cache=True)
def simulate_positional_core(o, h, l, c, minute, day_id, bar_split,
                            ei_, ed_, sl_pts, tp_pts,
                            entry_after, max_hold_bars,
                            trail_mode, trail_act_r, trail_dist_mult):
    n = len(o)
    n_ei = len(ei_)
    max_tr = min(n_ei, 5000)
    rec = np.empty((max_tr, 13), np.float64)
    ntr = 0; ei = 0
    i = 0; pos = FLAT
    entry_px = sl = tp = sl0 = mfe = mae = run_ext = 0.0
    entry_bar = 0; entry_day = 0
    
    while i < n:
        if pos == FLAT:
            while ei < n_ei and ei_[ei] < i:
                ei += 1
            if ei < n_ei and ei_[ei] == i:
                d = ed_[ei]
                ok = (minute[i] > entry_after)
                if ok:
                    pos = d; entry_px = o[i]; sl0 = sl_pts[ei]
                    if d == LONG:
                        sl = entry_px - sl0; tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl0; tp = entry_px - tp_pts[ei]
                    mfe = mae = run_ext = 0.0
                    entry_bar = i; entry_day = day_id[i]
                ei += 1
            i += 1
        else:
            hh = h[i]; ll = l[i]
            if pos == LONG:
                if hh - entry_px > run_ext: run_ext = hh - entry_px
                if run_ext > mfe: mfe = run_ext
                if entry_px - ll > mae: mae = entry_px - ll
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px + run_ext - trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px > nsl: nsl = entry_px
                    if nsl > sl: sl = nsl
                hit_sl = ll <= sl; hit_tp = hh >= tp
            else:
                if entry_px - ll > run_ext: run_ext = entry_px - ll
                if run_ext > mfe: mfe = run_ext
                if hh - entry_px > mae: mae = hh - entry_px
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px - run_ext + trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px < nsl: nsl = entry_px
                    if nsl < sl: sl = nsl
                hit_sl = hh >= sl; hit_tp = ll <= tp
                
            exit_now = False; ex = 0.0; reason = -1
            if hit_sl and hit_tp:
                exit_now = True; reason = 1; ex = sl
            elif hit_sl:
                exit_now = True; reason = 1; ex = sl
            elif hit_tp:
                exit_now = True; reason = 0; ex = tp
            elif i - entry_bar >= max_hold_bars:
                exit_now = True; reason = 4
                ex = o[i] if i > entry_bar else c[i]
                
            if exit_now:
                pts = (ex - entry_px) * pos
                if ntr < max_tr:
                    rec[ntr] = [entry_bar, i, pos, entry_px, ex, pts, mfe, mae,
                                reason, entry_day, minute[i], minute[entry_bar],
                                bar_split[entry_bar]]
                    ntr += 1
                pos = FLAT
            i += 1
            
    return rec[:ntr].copy()

# ----------------------------------------------------------------------
# 5. Authoritative Unified Metrics Calculation
# ----------------------------------------------------------------------
def compute_authoritative_metrics(rec):
    """Single Source of Truth for metric calculations across all stages."""
    m = {
        "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
        "gross_pnl": 0.0, "net_pnl": 0.0, "avg_pnl": 0.0, "avg_r": 0.0,
        "profit_factor": 0.0, "max_dd": 0.0, "mfe": 0.0, "mae": 0.0,
        "forced_exits": 0, "forced_exit_pct": 0.0, "sharpe": 0.0
    }
    if rec is None or len(rec) == 0:
        return m
        
    pts = rec[:, 5]
    mfe_arr = rec[:, 6]
    mae_arr = rec[:, 7]
    reasons = rec[:, 8]
    
    wins = pts > 0
    losses = pts < 0
    n_tr = len(rec)
    
    m["trades"] = n_tr
    m["wins"] = int(wins.sum())
    m["losses"] = int(losses.sum())
    m["win_rate"] = float(wins.mean())
    m["gross_pnl"] = float(pts[wins].sum()) if wins.any() else 0.0
    m["net_pnl"] = float(pts.sum())
    m["avg_pnl"] = float(pts.mean())
    
    gl = -float(pts[losses].sum()) if losses.any() else 0.0
    m["profit_factor"] = float(m["gross_pnl"] / gl) if gl > 0 else (100.0 if m["gross_pnl"] > 0 else 0.0)
    
    cum = np.cumsum(pts)
    peak = np.maximum.accumulate(cum)
    m["max_dd"] = float((peak - cum).max()) if len(cum) else 0.0
    
    m["mfe"] = float(mfe_arr.mean())
    m["mae"] = float(mae_arr.mean())
    
    forced = (reasons == 2) | (reasons == 3) | (reasons == 4)
    m["forced_exits"] = int(forced.sum())
    m["forced_exit_pct"] = float(forced.mean())
    
    if len(pts) > 5 and pts.std() > 0:
        m["sharpe"] = float(pts.mean() / pts.std())
        
    return m

def calculate_selection_score(m_train):
    """Calculates model selection score strictly on In-Sample (Train) metrics."""
    if m_train["trades"] < 10:
        return -1e9
    pf = min(m_train["profit_factor"], 5.0)
    wr = m_train["win_rate"]
    exp = m_train["avg_pnl"]
    dd_factor = 1.0 / (1.0 + m_train["max_dd"] / 500.0)
    freq_factor = math.sqrt(min(m_train["trades"] / 50.0, 2.0))
    return exp * pf * wr * dd_factor * freq_factor
