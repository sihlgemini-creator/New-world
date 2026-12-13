"""Trade simulation, metrics, optimization grid, selection and sensitivity.

SIGNAL QUALITY BACKTEST -- NOT PORTFOLIO SIMULATION:
  - Overlapping trades are allowed (no position management). Net R is a
    signal-quality measure and is NOT a real portfolio return.

Efficiency design:
  - Signals are generated ONCE (all candidate rows in vi_signal_engine).
  - Quality / vi-type / body / CLV / trend / retest filtering is VECTORIZED
    post-filtering per combo.
  - Only SL-mode x RR simulation loops over bars, and even that is cached:
    trades are precomputed for all 4 SL modes x 8 RR values over the FULL
    confirmed-signal set, so each grid combo is boolean masking of cached
    numpy arrays.

Split: TRAIN / VAL / OOS = 50% / 25% / 25% by bar index (chronological).
Split-aware simulation (PART 7/12): a trade may only use bars inside its own
split; unresolved at the split boundary -> trade_status="SPLIT_END",
EXCLUDED from all optimization metrics. The same rule applies to all splits.

Volume: the data has NO volume. Volume-based filtering is disabled because
the input dataset contains no volume. RVOL is NOT a grid dimension.

Entry (PART 8): filled at the stop level; if the signal bar gaps through the
level, filled at its OPEN (gap_filled=True, entry_price_filled=open).

Trade statuses (PART 10/12): resolved = TP | SL | TIME (counted in metrics);
excluded = SPLIT_END | INVALID_SL | RISK_TOO_LARGE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class BacktestConfig:
    sl_mode: str = "zone"            # zone | rejection | zone_atr | swing
    sl_buffer: float = 0.0           # buffer for "zone" / "rejection" SL (price)
    atr_buffer: float = 0.5          # ATR(14) multiplier for "zone_atr" SL
    atr_period: int = 14
    swing_lookback: int = 20
    rr: float = 2.0
    max_hold_bars: int = 96
    max_risk_pct: float = 2.0        # risk/entry*100 above this -> RISK_TOO_LARGE
    # PART 15: retest="rejection" extra CLV cut (configurable defaults)
    rej_clv_long_min: float = 0.5    # long rejection candles: rej_clv >= this
    rej_clv_short_max: float = 0.5   # short rejection candles: rej_clv <= this


VI_TYPE_SETS: Dict[str, Tuple[str, ...]] = {
    "T1": ("Type1",),
    "T2": ("Type2",),
    "T3": ("Type3",),
    "T1+T2": ("Type1", "Type2"),
    "T1+T3": ("Type1", "Type3"),
    "T2+T3": ("Type2", "Type3"),
    "T1+T2+T3": ("Type1", "Type2", "Type3"),
}

# PART 13: RVOL is REMOVED from the grid entirely (no volume in the data).
GRID = {
    "vi_type": list(VI_TYPE_SETS.keys()),
    "quality": [60, 65, 70, 75, 80, 85],
    "body_eff": [0.40, 0.50, 0.60, 0.70, 0.80],
    "trend": ["OFF", "20_50", "50_100", "50_200"],
    "retest": ["touch", "enter_pct", "rejection", "close_outside"],
    "sl_mode": ["zone", "rejection", "zone_atr", "swing"],
    "rr": [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0],
}

# retest-mode grid name -> candidate flag column emitted by the signal engine
RETEST_FLAG = {"touch": "f_touch", "enter_pct": "f_enter",
               "rejection": "f_rejection", "close_outside": "f_closeout"}

# trade statuses counted in metrics (PART 10/12)
RESOLVED = ("TP", "SL", "TIME")


def _retest_mask(master: pd.DataFrame, retest: str,
                 cfg: BacktestConfig) -> np.ndarray:
    """Boolean mask for a retest mode. 'rejection' additionally applies the
    configurable directional rej_clv cut (PART 15)."""
    m = master[RETEST_FLAG[retest]].to_numpy(dtype=bool)
    if retest == "rejection":
        clv = master["rej_clv"].to_numpy(dtype=float)
        is_long = (master["direction"] == "bullish").to_numpy()
        clv_ok = np.where(is_long, clv >= cfg.rej_clv_long_min,
                          clv <= cfg.rej_clv_short_max)
        m = m & clv_ok
    return m


def split_bounds(n_bars: int) -> Tuple[int, int]:
    """[TRAIN, VAL, OOS) boundary bar indices; last usable bar per split is
    boundary - 1 (OOS last usable bar = n_bars - 1)."""
    return int(n_bars * 0.50), int(n_bars * 0.75)


# ============================================================================
# SL PRICE COMPUTATION
# ============================================================================

def _atr(bars: pd.DataFrame, period: int = 14) -> np.ndarray:
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(period, min_periods=1).mean().to_numpy()


def compute_sl_prices(signals: pd.DataFrame,
                      bars: pd.DataFrame,
                      sl_mode: str,
                      cfg: BacktestConfig) -> np.ndarray:
    """Vectorized stop-loss price for each signal. Only uses pre-entry info:
    zone edges, the rejection candle, ATR at the CREATION bar, or swing
    extremes of bars strictly before the signal bar."""
    entry = signals["entry_price"].to_numpy(dtype=float)
    is_long = (signals["direction"] == "bullish").to_numpy()
    top = signals["vi_top"].to_numpy(dtype=float)
    bot = signals["vi_bottom"].to_numpy(dtype=float)
    sb = signals["signal_bar"].to_numpy(dtype=int)
    cb = signals["created_bar"].to_numpy(dtype=int)
    n = len(bars)
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)

    if sl_mode == "zone":
        sl = np.where(is_long, bot - cfg.sl_buffer, top + cfg.sl_buffer)
    elif sl_mode == "rejection":
        rlo = signals["rej_low"].to_numpy(dtype=float)
        rhi = signals["rej_high"].to_numpy(dtype=float)
        sl = np.where(is_long, rlo - cfg.sl_buffer, rhi + cfg.sl_buffer)
    elif sl_mode == "zone_atr":
        atr = _atr(bars, cfg.atr_period)
        pad = cfg.atr_buffer * atr[cb]
        sl = np.where(is_long, bot - pad, top + pad)
    elif sl_mode == "swing":
        sl = np.empty(len(signals), dtype=float)
        k = cfg.swing_lookback
        for i in range(len(signals)):
            lo = max(0, sb[i] - k)
            seg_lo = l[lo:sb[i]]      # strictly pre-entry bars
            seg_hi = h[lo:sb[i]]
            if len(seg_lo) == 0:
                seg_lo = l[max(0, sb[i] - 1):sb[i] + 1]
                seg_hi = h[max(0, sb[i] - 1):sb[i] + 1]
            sl[i] = seg_lo.min() if is_long[i] else seg_hi.max()
    else:
        raise ValueError(f"unknown sl_mode {sl_mode}")
    return sl


# ============================================================================
# TRADE SIMULATION (split-aware; PART 7/8/10/11/12)
# ============================================================================

def _simulate_core(sig: pd.DataFrame,
                   bars: pd.DataFrame,
                   sl_mode: str,
                   rr: float,
                   cfg: BacktestConfig,
                   single_split: bool = False
                   ) -> Dict[str, np.ndarray]:
    """Core simulation over a signal set. Returns per-signal arrays:
    status (TP/SL/TIME/SPLIT_END/INVALID_SL/RISK_TOO_LARGE/NO_FILL),
    r, pct, gap_filled, entry_filled, exit_bar, exit_price, sl, tp, risk.

    Rules:
      - Entry on the signal bar: fill at the stop level; if the bar OPENS
        beyond it, fill at the OPEN (gap_filled=True). No theoretical fills.
      - From the ENTRY bar on: long SL if low<=SL, TP if high>=TP; short
        mirrored; both in the same bar -> LOSS (conservative, PART 11).
      - SL/TP/time-exit may only use bars inside the signal's OWN split
        (TRAIN/VAL/OOS); unresolved at the split end -> SPLIT_END (PART 7/12).
      - LONG SL>=entry or SHORT SL<=entry -> INVALID_SL; risk_pct above
        cfg.max_risk_pct -> RISK_TOO_LARGE (PART 10). Both excluded from
        metrics. All rows keep their status.
    """
    n = len(bars)
    if single_split:
        # FULL-history mode: one split covering all bars; the only
        # SPLIT_END cases are trades still open at the very end of the data.
        split_ends = np.array([n - 1])
        split_idx = np.zeros(len(sig), dtype=int)
    else:
        i_train_end, i_val_end = split_bounds(n)
        split_ends = np.array([i_train_end - 1, i_val_end - 1, n - 1])
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)

    sl = compute_sl_prices(sig, bars, sl_mode, cfg)
    level = sig["entry_price"].to_numpy(dtype=float)       # stop-market level
    is_long = (sig["direction"] == "bullish").to_numpy()
    sb = sig["signal_bar"].to_numpy(dtype=int)
    if single_split:
        split_idx = np.zeros(len(sig), dtype=int)
    else:
        split_idx = np.where(sb < i_train_end, 0,
                             np.where(sb < i_val_end, 1, 2))

    N = len(sig)
    status = np.empty(N, dtype=object)
    r_arr = np.full(N, np.nan)
    p_arr = np.full(N, np.nan)
    gap_arr = np.zeros(N, dtype=bool)
    fill_arr = np.full(N, np.nan)
    exit_bar_arr = np.full(N, np.nan)
    exit_price_arr = np.full(N, np.nan)
    risk_arr = np.full(N, np.nan)
    tp_arr = np.full(N, np.nan)

    for i in range(N):
        s = sb[i]
        send = split_ends[split_idx[i]]
        fill_arr[i] = fill = level[i]
        gap_arr[i] = gap = False
        # PART 8 -- gap-through: signal bar opens beyond the entry level
        if is_long[i]:
            if o[s] > level[i]:
                fill_arr[i] = fill = o[s]
                gap_arr[i] = gap = True
            elif h[s] < level[i]:
                status[i] = "NO_FILL"   # should not happen (confirmation gate)
                continue
        else:
            if o[s] < level[i]:
                fill_arr[i] = fill = o[s]
                gap_arr[i] = gap = True
            elif l[s] > level[i]:
                status[i] = "NO_FILL"
                continue
        # PART 10 -- degenerate stop / oversized risk
        if is_long[i]:
            ok_side = sl[i] < fill
            risk = fill - sl[i]
        else:
            ok_side = sl[i] > fill
            risk = sl[i] - fill
        if not ok_side or risk <= 0:
            status[i] = "INVALID_SL"
            risk_arr[i] = risk if risk > 0 else np.nan
            continue
        risk_pct = risk / fill * 100.0
        risk_arr[i] = risk
        if risk_pct > cfg.max_risk_pct:
            status[i] = "RISK_TOO_LARGE"
            continue
        tp = (fill + rr * risk) if is_long[i] else (fill - rr * risk)
        tp_arr[i] = tp
        # scan only bars inside this signal's own split (PART 7)
        last = min(s + cfg.max_hold_bars, send)
        if last < s:
            status[i] = "SPLIT_END"
            continue
        seg_lo = l[s:last + 1]
        seg_hi = h[s:last + 1]
        if is_long[i]:
            sl_hit = seg_lo <= sl[i]
            tp_hit = seg_hi >= tp
        else:
            sl_hit = seg_hi >= sl[i]
            tp_hit = seg_lo <= tp
        sl_rel = int(np.argmax(sl_hit)) if sl_hit.any() else 10 ** 9
        tp_rel = int(np.argmax(tp_hit)) if tp_hit.any() else 10 ** 9
        if sl_rel == 10 ** 9 and tp_rel == 10 ** 9:   # neither hit
            if s + cfg.max_hold_bars <= send:         # PART 12: time exit
                status[i] = "TIME"
                eb = s + cfg.max_hold_bars
                xp = c[eb]
            else:
                status[i] = "SPLIT_END"
                continue
        elif sl_rel <= tp_rel:                    # tie or SL first -> LOSS
            status[i] = "SL"
            eb = s + sl_rel
            xp = sl[i]
        else:
            status[i] = "TP"
            eb = s + tp_rel
            xp = tp
        pnl = (xp - fill) if is_long[i] else (fill - xp)
        exit_bar_arr[i] = eb
        exit_price_arr[i] = xp
        r_arr[i] = pnl / risk
        p_arr[i] = pnl / fill * 100.0

    return {"status": status, "r": r_arr, "pct": p_arr,
            "gap_filled": gap_arr, "entry_filled": fill_arr,
            "exit_bar": exit_bar_arr, "exit_price": exit_price_arr,
            "sl": sl, "tp": tp_arr, "risk": risk_arr}


def simulate_trades(signals_df: pd.DataFrame,
                    bars_df: pd.DataFrame,
                    config: Optional[BacktestConfig] = None,
                    single_split: bool = False) -> pd.DataFrame:
    """Simulate trades for a (already filtered) signals DataFrame and return
    a trades DataFrame. Every row keeps a `trade_status`; only TP/SL/TIME
    rows are counted by compute_metrics. `single_split=True` evaluates over
    the whole dataset as one split (full-history mode)."""
    cfg = config or BacktestConfig()
    sig = signals_df.reset_index(drop=True)
    bars = bars_df.reset_index(drop=True)
    core = _simulate_core(sig, bars, cfg.sl_mode, cfg.rr, cfg,
                          single_split=single_split)
    trades = sig.copy()
    trades["trade_status"] = core["status"]
    trades["exit_bar"] = core["exit_bar"]
    trades["exit_price"] = core["exit_price"]
    trades["r_multiple"] = core["r"]
    trades["pct_return"] = core["pct"]
    trades["bars_held"] = trades["exit_bar"] - trades["signal_bar"]
    trades["entry_price_filled"] = core["entry_filled"]
    trades["gap_filled"] = core["gap_filled"]
    trades["risk_price"] = core["risk"]
    trades["risk_pct"] = np.where(np.isfinite(core["risk"]),
                                  core["risk"] / core["entry_filled"] * 100.0,
                                  np.nan)
    trades["sl_price"] = core["sl"]
    trades["tp_price"] = core["tp"]
    return trades


# ============================================================================
# METRICS
# ============================================================================

def compute_metrics(trades: pd.DataFrame) -> Dict[str, float]:
    """Full metric set over RESOLVED trades only (TP/SL/TIME). Sharpe is
    PER-TRADE (mean/std of R); not annualized."""
    trades = trades[trades["trade_status"].isin(RESOLVED)]
    m: Dict[str, float] = {}
    r = trades["r_multiple"].to_numpy(dtype=float)
    pct = trades["pct_return"].to_numpy(dtype=float)
    wins = r[r > 0]
    losses = r[r < 0]
    m["total_trades"] = int(len(r))
    m["wins"] = int(len(wins))
    m["losses"] = int(len(losses))
    m["win_rate"] = len(wins) / len(r) if len(r) else 0.0
    m["avg_winner_r"] = float(wins.mean()) if len(wins) else 0.0
    m["avg_loser_r"] = float(losses.mean()) if len(losses) else 0.0
    m["avg_rr_realized"] = (m["avg_winner_r"] / abs(m["avg_loser_r"])
                            if m["avg_loser_r"] != 0 else np.inf)
    m["expectancy_r"] = float(r.mean()) if len(r) else 0.0
    gw = float(wins.sum())
    gl = abs(float(losses.sum()))
    m["profit_factor"] = gw / gl if gl > 0 else (np.inf if gw > 0 else 0.0)
    m["net_r"] = float(r.sum())
    m["net_pct"] = float(pct.sum())
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    m["max_drawdown_r"] = float((eq - peak).min()) if len(r) else 0.0
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    m["sharpe_per_trade"] = float(r.mean() / sd) if sd > 0 else 0.0
    m["median_trade_r"] = float(np.median(r)) if len(r) else 0.0
    m["largest_win_r"] = float(wins.max()) if len(wins) else 0.0
    m["largest_loss_r"] = float(losses.min()) if len(losses) else 0.0
    # max consecutive losses
    max_cl = cur = 0
    for x in r:
        cur = cur + 1 if x < 0 else 0
        max_cl = max(max_cl, cur)
    m["max_consec_losses"] = int(max_cl)
    for side in ("bullish", "bearish"):
        sub = trades.loc[trades["direction"] == side, "r_multiple"]
        m[f"win_rate_{side}"] = float((sub > 0).mean()) if len(sub) else 0.0
    for t in ("Type1", "Type2", "Type3"):
        sub = trades.loc[trades["vi_type"] == t, "r_multiple"]
        m[f"win_rate_{t}"] = float((sub > 0).mean()) if len(sub) else 0.0
        m[f"trades_{t}"] = int(len(sub))
    return m


def _fast_metrics(r: np.ndarray, pct: np.ndarray) -> Dict[str, float]:
    """Numpy-only metric subset for the optimization grid (speed)."""
    n = len(r)
    out = {"total_trades": float(n)}
    if n == 0:
        for k in ("win_rate", "avg_winner_r", "avg_loser_r", "avg_rr_realized",
                  "expectancy_r", "profit_factor", "net_r", "net_pct",
                  "max_drawdown_r", "sharpe_per_trade"):
            out[k] = 0.0
        return out
    win = r > 0
    loss = r < 0
    gw = r[win].sum()
    gl = -r[loss].sum()
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    sd = r.std(ddof=1) if n > 1 else 0.0
    out.update({
        "win_rate": win.sum() / n,
        "avg_winner_r": r[win].mean() if win.any() else 0.0,
        "avg_loser_r": r[loss].mean() if loss.any() else 0.0,
        "expectancy_r": r.mean(),
        "profit_factor": gw / gl if gl > 0 else (np.inf if gw > 0 else 0.0),
        "net_r": r.sum(),
        "net_pct": pct.sum(),
        "max_drawdown_r": (eq - peak).min(),
        "sharpe_per_trade": r.mean() / sd if sd > 0 else 0.0,
    })
    al = out["avg_loser_r"]
    out["avg_rr_realized"] = (out["avg_winner_r"] / abs(al)) if al != 0 else np.inf
    return out


# ============================================================================
# OPTIMIZATION
# ============================================================================

def _build_master(confirmed: pd.DataFrame,
                  bars: pd.DataFrame,
                  cfg: BacktestConfig
                  ) -> Tuple[pd.DataFrame,
                             Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Sort confirmed signals by signal_bar; precompute trades for every
    (sl_mode, rr) combo over the FULL set. Each cached block is
    (r_array, pct_array, resolved_mask) so grid combos only boolean-mask."""
    master = confirmed.sort_values("signal_bar").reset_index(drop=True)
    blocks: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sl_mode in GRID["sl_mode"]:
        for rr in GRID["rr"]:
            core = _simulate_core(master, bars, sl_mode, float(rr), cfg)
            resolved = np.isin(core["status"], RESOLVED)
            r_clean = np.where(resolved, core["r"], 0.0)
            p_clean = np.where(resolved, core["pct"], 0.0)
            blocks[(sl_mode, float(rr))] = (r_clean, p_clean, resolved)
    return master, blocks


def run_optimization(confirmed: pd.DataFrame,
                     bars: pd.DataFrame,
                     cfg: Optional[BacktestConfig] = None,
                     progress_every: int = 20000) -> Tuple[pd.DataFrame, Dict]:
    """Vectorized grid search. Returns (results_df, context dict with
    master/blocks/split indices for selection & sensitivity)."""
    cfg = cfg or BacktestConfig()
    master, blocks = _build_master(confirmed, bars, cfg)
    n_bars = len(bars)
    i_train_end = int(n_bars * 0.50)
    i_val_end = int(n_bars * 0.75)
    sb = master["signal_bar"].to_numpy(dtype=int)
    is_train = sb < i_train_end
    is_val = (sb >= i_train_end) & (sb < i_val_end)

    vi_arr = master["vi_type"].to_numpy()
    qual = master["quality_score"].to_numpy(dtype=float)
    body = master["rej_body_efficiency"].to_numpy(dtype=float)
    trend_cols = {t: master[f"trend_{t}"].to_numpy(dtype=bool)
                  for t in ("20_50", "50_100", "50_200")}
    retest_masks = {m: _retest_mask(master, m, cfg) for m in RETEST_FLAG}

    rows = []
    combo_n = (len(GRID["vi_type"]) * len(GRID["quality"]) * len(GRID["body_eff"])
               * len(GRID["trend"]) * len(GRID["retest"])
               * len(GRID["sl_mode"]) * len(GRID["rr"]))
    done = 0
    for vi_sel in GRID["vi_type"]:
        vi_mask = np.isin(vi_arr, list(VI_TYPE_SETS[vi_sel]))
        for q in GRID["quality"]:
            q_mask = qual >= q
            for b in GRID["body_eff"]:
                b_mask = body >= b
                base = vi_mask & q_mask & b_mask
                if not base.any():
                    for _t in GRID["trend"]:
                        for _r in GRID["retest"]:
                            for sl in GRID["sl_mode"]:
                                for rr in GRID["rr"]:
                                    rows.append({"vi_type": vi_sel,
                                                 "quality": q, "body_eff": b,
                                                 "trend": _t,
                                                 "retest": _r, "sl_mode": sl,
                                                 "rr": rr,
                                                 "train_total_trades": 0.0})
                                    done += 1
                    continue
                for trend in GRID["trend"]:
                    t_mask = base if trend == "OFF" else (base & trend_cols[trend])
                    for retest in GRID["retest"]:
                        m_mask = t_mask & retest_masks[retest]
                        tr_m = m_mask & is_train
                        va_m = m_mask & is_val
                        for sl in GRID["sl_mode"]:
                            for rr in GRID["rr"]:
                                r_arr, p_arr, resolved = blocks[(sl, float(rr))]
                                tr_mr = tr_m & resolved
                                va_mr = va_m & resolved
                                tm = _fast_metrics(r_arr[tr_mr], p_arr[tr_mr])
                                vm = _fast_metrics(r_arr[va_mr], p_arr[va_mr])
                                row = {"vi_type": vi_sel, "quality": q,
                                       "body_eff": b,
                                       "trend": trend, "retest": retest,
                                       "sl_mode": sl, "rr": rr}
                                row.update({f"train_{k}": v for k, v in tm.items()})
                                row.update({f"val_{k}": v for k, v in vm.items()})
                                rows.append(row)
                                done += 1
                        if done % progress_every < 100:
                            print(f"    grid progress: {done}/{combo_n} combos")
    results = pd.DataFrame(rows)
    ctx = {"master": master, "blocks": blocks, "is_train": is_train,
           "is_val": is_val, "i_train_end": i_train_end,
           "i_val_end": i_val_end, "config": cfg}
    return results, ctx


# ============================================================================
# SELECTION
# ============================================================================

SELECTION_RULE = {
    "min_trades": 30,
    "min_win_rate": 0.60,
    "min_avg_rr": 1.0,
    "min_profit_factor": 1.5,
}

def select_best(results: pd.DataFrame) -> Tuple[Optional[pd.Series], pd.DataFrame]:
    """Gate on TRAIN (win_rate>=60%, realized avg RR>=1.0, PF>=1.5,
    expectancy>0, trades>=30), then choose on VALIDATION by
    expectancy -> profit factor -> drawdown -> trades. Returns
    (best_row or None, eligible_df)."""
    r = results
    rule = SELECTION_RULE
    eligible = r[
        (r["train_total_trades"] >= rule["min_trades"])
        & (r["train_win_rate"] >= rule["min_win_rate"])
        & (r["train_avg_rr_realized"] >= rule["min_avg_rr"])
        & (r["train_profit_factor"] >= rule["min_profit_factor"])
        & (r["train_expectancy_r"] > 0)
    ].copy()
    if len(eligible) == 0:
        return None, eligible
    eligible = eligible.sort_values(
        by=["val_expectancy_r", "val_profit_factor",
            "val_max_drawdown_r", "val_total_trades"],
        ascending=[False, False, False, False])
    return eligible.iloc[0], eligible


def evaluate_chosen(master: pd.DataFrame,
                    blocks: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray, np.ndarray]],
                    chosen: pd.Series,
                    i_train_end: int,
                    i_val_end: int,
                    cfg: Optional[BacktestConfig] = None) -> pd.DataFrame:
    """Evaluate the chosen config ONCE on OOS (plus train/val for the report).
    Metrics count resolved trades only."""
    cfg = cfg or BacktestConfig()
    sel_mask = np.ones(len(master), dtype=bool)
    sel_mask &= np.isin(master["vi_type"].to_numpy(),
                        list(VI_TYPE_SETS[chosen["vi_type"]]))
    sel_mask &= master["quality_score"].to_numpy(dtype=float) >= chosen["quality"]
    sel_mask &= master["rej_body_efficiency"].to_numpy(dtype=float) >= chosen["body_eff"]
    if chosen["trend"] != "OFF":
        sel_mask &= master[f"trend_{chosen['trend']}"].to_numpy(dtype=bool)
    sel_mask &= _retest_mask(master, chosen["retest"], cfg)

    r_arr, p_arr, resolved = blocks[(chosen["sl_mode"], float(chosen["rr"]))]
    sb = master["signal_bar"].to_numpy(dtype=int)
    parts = []
    for name, mask in (("TRAIN", sel_mask & (sb < i_train_end)),
                       ("VAL", sel_mask & (sb >= i_train_end) & (sb < i_val_end)),
                       ("OOS", sel_mask & (sb >= i_val_end))):
        m = mask & resolved
        met = _fast_metrics(r_arr[m], p_arr[m])
        met["split"] = name
        met["signals"] = int(mask.sum())
        met["trades"] = int(m.sum())
        parts.append(met)
    summary = pd.DataFrame(parts)[["split", "signals", "trades", "win_rate",
                                   "avg_winner_r", "avg_loser_r",
                                   "avg_rr_realized", "expectancy_r",
                                   "profit_factor", "net_r", "net_pct",
                                   "max_drawdown_r", "sharpe_per_trade"]]
    return summary


# ============================================================================
# SENSITIVITY ANALYSIS
# ============================================================================

def sensitivity_analysis(master: pd.DataFrame,
                         blocks: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray, np.ndarray]],
                         chosen: pd.Series,
                         is_val: np.ndarray,
                         cfg: Optional[BacktestConfig] = None) -> pd.DataFrame:
    """PART 17: for each dimension, vary the value around the chosen one
    (holding all other chosen values fixed) and report VALIDATION expectancy.
    Adds the two filter dims that are not in the main grid (zone size cap,
    retest window). Verdicts: an isolated peak (chosen value good, both
    neighbors clearly worse) is flagged 'POSSIBLE_OVERFIT'; a plateau is
    flagged 'ROBUST'; anything else 'NEUTRAL'."""
    cfg = cfg or BacktestConfig()

    def base_mask(row_override: Dict) -> np.ndarray:
        p = {"vi_type": chosen["vi_type"], "quality": chosen["quality"],
             "body_eff": chosen["body_eff"], "trend": chosen["trend"],
             "retest": chosen["retest"],
             "zone_size_max": np.inf, "max_retest": np.inf}
        p.update(row_override)
        m = np.isin(master["vi_type"].to_numpy(),
                    list(VI_TYPE_SETS[p["vi_type"]]))
        m &= master["quality_score"].to_numpy(dtype=float) >= p["quality"]
        m &= master["rej_body_efficiency"].to_numpy(dtype=float) >= p["body_eff"]
        if p["trend"] != "OFF":
            m &= master[f"trend_{p['trend']}"].to_numpy(dtype=bool)
        m &= _retest_mask(master, p["retest"], cfg)
        m &= master["zone_size_pct"].to_numpy(dtype=float) <= p["zone_size_max"]
        m &= master["retest_dist"].to_numpy(dtype=float) <= p["max_retest"]
        return m

    dims: List[Tuple[str, List]] = [
        ("vi_type", GRID["vi_type"]),
        ("quality", GRID["quality"]),
        ("body_eff", GRID["body_eff"]),
        ("trend", GRID["trend"]),
        ("retest", GRID["retest"]),
        ("sl_mode", GRID["sl_mode"]),
        ("rr", GRID["rr"]),
        ("zone_size_max", [0.3, 0.5, 1.0, 1.5, np.inf]),
        ("max_retest", [24, 48, 96]),
    ]
    rows = []
    for dim, values in dims:
        series = []
        for v in values:
            m = base_mask({dim: v}) & is_val
            # vary the trade-simulation block when the dimension is sl_mode/rr
            if dim == "sl_mode":
                block_key = (v, float(chosen["rr"]))
            elif dim == "rr":
                block_key = (chosen["sl_mode"], float(v))
            else:
                block_key = (chosen["sl_mode"], float(chosen["rr"]))
            r_arr, p_arr, resolved = blocks[block_key]
            mm = m & resolved
            met = _fast_metrics(r_arr[mm], p_arr[mm])
            series.append((v, met["expectancy_r"], met["total_trades"],
                           met["win_rate"]))
        exp = [s[1] for s in series]
        cval = chosen.get(dim, None)
        ci = values.index(cval) if cval in values else -1
        verdict = "NEUTRAL"
        if ci >= 0:
            left = exp[ci - 1] if ci > 0 else None
            right = exp[ci + 1] if ci < len(exp) - 1 else None
            is_strict_max = exp[ci] == max(exp)
            worse_both = ((left is None or exp[ci] > left + 0.05)
                          and (right is None or exp[ci] > right + 0.05))
            if is_strict_max and worse_both:
                verdict = "POSSIBLE_OVERFIT"
            else:
                spread = max(exp) - min(exp)
                if exp[ci] >= max(exp) - max(0.05, 0.1 * spread):
                    verdict = "ROBUST"
        for v, e, nt, wr in series:
            rows.append({"dimension": dim, "value": str(v),
                         "chosen": bool(v == cval),
                         "val_expectancy_r": e, "val_trades": nt,
                         "val_win_rate": wr,
                         "verdict": verdict if v == cval else ""})
    return pd.DataFrame(rows)


# ============================================================================
# PRE-OPTIMIZER ASSERTIONS (PART 19) -- STOP with exact failure if any fails
# ============================================================================

def preflight_assertions(final_signals: pd.DataFrame,
                         bars: pd.DataFrame,
                         zones_quality: pd.DataFrame,
                         cfg: Optional[BacktestConfig] = None,
                         seed: int = 42,
                         skip_split_checks: bool = False) -> Dict[str, pd.DataFrame]:
    """Run all 14 pre-optimizer assertions. Raises AssertionError listing
    every failure. Returns the per-sl_mode simulated trades (rr=1.0) for
    reuse. Assertion numbering follows the spec exactly.
    `skip_split_checks=True` skips assertions 9-11 (split containment) --
    used by full-history mode where a single split covers all bars."""
    cfg = cfg or BacktestConfig()
    fails = []

    def check(num: int, cond: bool, msg: str) -> None:
        if not bool(cond):
            fails.append(f"ASSERTION {num} FAILED: {msg}")

    fs = final_signals.reset_index(drop=True)
    n = len(bars)
    i_train_end, i_val_end = split_bounds(n)

    # (1) every confirmed signal has first_signal True
    check(1, (fs["first_signal"] == True).all(),  # noqa: E712
          "confirmed signals without first_signal=True exist")
    # (2) zone_id unique among final signals
    check(2, fs["zone_id"].is_unique, "zone_id not unique among final signals")
    # (3) signal_bar > retest_bar ; (4) signal_bar == retest_bar + 1
    sb = fs["signal_bar"].to_numpy(dtype=int)
    rb = fs["retest_bar"].to_numpy(dtype=int)
    check(3, (sb > rb).all(), "signal_bar <= retest_bar found")
    check(4, (sb == rb + 1).all(), "signal_bar != retest_bar + 1 found")
    # (5) LONG entry == rej_high ; (6) SHORT entry == rej_low
    is_long = (fs["direction"] == "bullish").to_numpy()
    check(5, np.isclose(fs["entry_price"].to_numpy(float)[is_long],
                        fs["rej_high"].to_numpy(float)[is_long]).all(),
          "LONG entry != rejection high")
    check(6, np.isclose(fs["entry_price"].to_numpy(float)[~is_long],
                        fs["rej_low"].to_numpy(float)[~is_long]).all(),
          "SHORT entry != rejection low")

    # (7) LONG SL < entry ; (8) SHORT SL > entry ; (9-11) split containment,
    # (13) one zone one trade -- all checked on simulated trades per SL mode.
    trades_by_mode: Dict[str, pd.DataFrame] = {}
    filled = fs["entry_price_filled"].to_numpy(dtype=float)
    for sl_mode in GRID["sl_mode"]:
        tr = simulate_trades(fs, bars, BacktestConfig(
            sl_mode=sl_mode, rr=1.0, max_risk_pct=cfg.max_risk_pct,
            rej_clv_long_min=cfg.rej_clv_long_min,
            rej_clv_short_max=cfg.rej_clv_short_max))
        trades_by_mode[sl_mode] = tr
        sl = tr["sl_price"].to_numpy(dtype=float)
        res_mask = tr["trade_status"].isin(RESOLVED).to_numpy()
        lo = is_long & res_mask
        sh = (~is_long) & res_mask
        check(7, (sl[lo] < filled[lo]).all(),
              f"[{sl_mode}] LONG SL >= entry on resolved trades")
        check(8, (sl[sh] > filled[sh]).all(),
              f"[{sl_mode}] SHORT SL <= entry on resolved trades")
        check(13, tr["zone_id"].is_unique, f"[{sl_mode}] duplicate zone trades")
        eb = tr["exit_bar"].to_numpy(dtype=float)
        st = tr["trade_status"].to_numpy()
        in_train = sb < i_train_end
        in_val = (sb >= i_train_end) & (sb < i_val_end)
        in_oos = sb >= i_val_end
        ok = ~np.isnan(eb)
        if not skip_split_checks:
            # (9) TRAIN trades never use VAL/OOS bars
            check(9, bool((eb[in_train & ok] < i_train_end).all()),
                  f"[{sl_mode}] TRAIN trade exit_bar crosses into VAL/OOS")
            # (10) VAL trades never use OOS bars
            check(10, bool((eb[in_val & ok] < i_val_end).all()),
                  f"[{sl_mode}] VAL trade exit_bar crosses into OOS")
            # (11) OOS trades never go beyond data end
            check(11, bool((eb[in_oos & ok] < n).all()),
                  f"[{sl_mode}] OOS trade exit_bar beyond data end")
        del st

    # (12) causal EMA / ATR / swing / quality spot-check at 3 random signals
    rng = np.random.default_rng(seed)
    pick = fs.iloc[rng.choice(len(fs), size=min(3, len(fs)), replace=False)]
    close = bars["close"].to_numpy(dtype=float)
    emas = {p: pd.Series(close).ewm(span=p, adjust=False).mean().to_numpy()
            for p in (20, 50, 100, 200)}
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    atr = _atr(bars, cfg.atr_period)
    o = bars["open"].to_numpy(dtype=float)
    c = close
    for _, s in pick.iterrows():
        sb_i, cb_i = int(s["signal_bar"]), int(s["created_bar"])
        tag = f"signal {s['zone_id']}@{sb_i}"
        for p in (20, 50, 100, 200):
            check(12, np.isclose(s[f"ema{p}"], emas[p][sb_i], rtol=1e-10),
                  f"[{tag}] ema{p} not causal/matching")
        check(12, np.isclose(s["quality_score"],
                             zones_quality.loc[
                                 zones_quality["created_bar"] == cb_i,
                                 "quality_score"].iloc[0], rtol=1e-10),
              f"[{tag}] quality_score != equality-join on created_bar")
        rng_c = h[cb_i] - l[cb_i]
        be_c = abs(c[cb_i] - o[cb_i]) / rng_c if rng_c > 0 else 0.0
        check(12, np.isclose(s["body_efficiency"], be_c, rtol=1e-10),
              f"[{tag}] creation body_efficiency mismatch")
        sl_sw = compute_sl_prices(fs.loc[[s.name]].reset_index(drop=True),
                                  bars, "swing", cfg)[0]
        lo_w = max(0, sb_i - cfg.swing_lookback)
        expect = l[lo_w:sb_i].min() if s["direction"] == "bullish" \
            else h[lo_w:sb_i].max()
        check(12, np.isclose(sl_sw, expect, rtol=1e-10),
              f"[{tag}] swing SL not over pre-entry window")
        # zone_atr SL uses ATR at the creation bar
        sl_atr = compute_sl_prices(fs.loc[[s.name]].reset_index(drop=True),
                                   bars, "zone_atr", cfg)[0]
        pad = cfg.atr_buffer * atr[cb_i]
        expect_atr = (s["vi_bottom"] - pad) if s["direction"] == "bullish" \
            else (s["vi_top"] + pad)
        check(12, np.isclose(sl_atr, expect_atr, rtol=1e-10),
              f"[{tag}] zone_atr SL does not use ATR[created_bar]")

    # (14) RVOL absent from the grid / cannot affect selection
    check(14, "rvol" not in GRID, "RVOL still present in optimization grid")

    if fails:
        raise AssertionError("\n".join(fails))
    return trades_by_mode
