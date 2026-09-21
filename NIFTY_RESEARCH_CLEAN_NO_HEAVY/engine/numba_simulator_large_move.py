"""
High-Performance Numba Intraday Large-Move Execution Core (1-Minute Resolution)
================================================================================
- Strictly evaluates trades entered >= start_eval_bar.
- Wide fixed-point Stop Loss & Take Profit regimes.
- Open-Ended Runner Mode (TP = -1.0) for letting large directional rallies run.
- Trailing Stop Architectures:
    * Mode 0: None
    * Mode 1: Breakeven Stop
    * Mode 2: Dynamic Ratchet
    * Mode 3: Profit-Activated Runner Trailing
- Isolated Long / Short Dynamic Exits (prevents signal overwriting bug).
- Conservative Intrabar Tie-Breaking: If SL and TP touch in same 1m bar -> SL triggers first.
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def simulate_large_move_numba(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    minutes: np.ndarray,
    date_idx: np.ndarray,
    entries: np.ndarray,            # 1=Long, -1=Short, 0=None
    start_eval_bar: int,            # Strict start bar for evaluation
    sl_points: float,               # Fixed SL points
    tp_points: float,               # Fixed TP points (or -1.0 for open-ended runner)
    trail_mode: int,                # 0=None, 1=Breakeven, 2=Ratchet, 3=Profit Runner
    trail_trigger: float,           # Profit points to activate trailing
    trail_distance: float,          # Trailing distance in points
    dyn_exits_long: np.ndarray,     # Boolean / int array for Long dynamic exits
    dyn_exits_short: np.ndarray,    # Boolean / int array for Short dynamic exits
    max_hold_bars: int,             # Max hold bars (e.g. 370 for full intraday session)
    round_trip: float,              # Friction in index points
) -> tuple:
    n = len(opens)
    max_trades = 50000

    t_entry_bar = np.empty(max_trades, np.int32)
    t_exit_bar = np.empty(max_trades, np.int32)
    t_dir = np.empty(max_trades, np.int8)
    t_entry_p = np.empty(max_trades, np.float64)
    t_exit_p = np.empty(max_trades, np.float64)
    t_pts = np.empty(max_trades, np.float64)
    t_gross = np.empty(max_trades, np.float64)
    t_net = np.empty(max_trades, np.float64)
    t_reason = np.empty(max_trades, np.int8)  # 0=SL, 1=TP, 2=TRAIL, 3=DYN_EXIT, 4=EOD_SQOFF, 5=MAX_HOLD
    t_mfe = np.empty(max_trades, np.float64)
    t_mae = np.empty(max_trades, np.float64)
    t_hold = np.empty(max_trades, np.int32)
    t_date = np.empty(max_trades, np.int32)

    nt = 0
    pos = 0  # 0=FLAT, 1=LONG, -1=SHORT
    entry_p = 0.0
    sl_p = 0.0
    tp_p = 0.0
    entry_bar = 0
    entry_day = 0
    mfe = 0.0
    mae = 0.0
    trail_active = False

    for i in range(start_eval_bar, n):
        # 1. POSITION MANAGEMENT (Intrabar Evaluation)
        if pos != 0:
            bh = highs[i]
            bl = lows[i]
            bc = closes[i]
            bo = opens[i]
            bm = minutes[i]
            hold_bars = i - entry_bar

            ex_reason = -1
            ex_p = 0.0

            if pos == 1:  # LONG POSITION
                run_up = bh - entry_p
                run_dn = entry_p - bl
                if run_up > mfe:
                    mfe = run_up
                if run_dn > mae:
                    mae = run_dn

                # Update Trailing Stop
                if trail_mode == 1:  # Breakeven
                    if mfe >= trail_trigger and sl_p < entry_p:
                        sl_p = entry_p
                elif trail_mode == 2:  # Dynamic Ratchet
                    if mfe >= trail_trigger:
                        new_sl = bh - trail_distance
                        if new_sl > sl_p:
                            sl_p = new_sl
                elif trail_mode == 3:  # Profit-activated runner
                    if mfe >= trail_trigger:
                        trail_active = True
                    if trail_active:
                        new_sl = bh - trail_distance
                        if new_sl > sl_p:
                            sl_p = new_sl

                # Check SL / TP
                sl_hit = bl <= sl_p
                tp_hit = (bh >= tp_p) if tp_points > 0 else False

                if sl_hit and tp_hit:
                    # Conservative tie-break: SL hit first
                    is_trail = trail_active or (sl_p > (entry_p - sl_points + 1e-4))
                    ex_reason = 2 if is_trail else 0
                    ex_p = sl_p if bo > sl_p else bo
                elif sl_hit:
                    is_trail = trail_active or (sl_p > (entry_p - sl_points + 1e-4))
                    ex_reason = 2 if is_trail else 0
                    ex_p = sl_p if bo > sl_p else bo
                elif tp_hit:
                    ex_reason = 1
                    ex_p = tp_p if bo < tp_p else bo
                elif dyn_exits_long[i] != 0:
                    ex_reason = 3
                    ex_p = bo
                elif bm >= 915:  # 15:15 EOD Square-off
                    ex_reason = 4
                    ex_p = bc
                elif hold_bars >= max_hold_bars:
                    ex_reason = 5
                    ex_p = bo

            else:  # SHORT POSITION
                run_up = entry_p - bl
                run_dn = bh - entry_p
                if run_up > mfe:
                    mfe = run_up
                if run_dn > mae:
                    mae = run_dn

                # Update Trailing Stop
                if trail_mode == 1:  # Breakeven
                    if mfe >= trail_trigger and sl_p > entry_p:
                        sl_p = entry_p
                elif trail_mode == 2:  # Dynamic Ratchet
                    if mfe >= trail_trigger:
                        new_sl = bl + trail_distance
                        if new_sl < sl_p:
                            sl_p = new_sl
                elif trail_mode == 3:  # Profit-activated runner
                    if mfe >= trail_trigger:
                        trail_active = True
                    if trail_active:
                        new_sl = bl + trail_distance
                        if new_sl < sl_p:
                            sl_p = new_sl

                sl_hit = bh >= sl_p
                tp_hit = (bl <= tp_p) if tp_points > 0 else False

                if sl_hit and tp_hit:
                    is_trail = trail_active or (sl_p < (entry_p + sl_points - 1e-4))
                    ex_reason = 2 if is_trail else 0
                    ex_p = sl_p if bo < sl_p else bo
                elif sl_hit:
                    is_trail = trail_active or (sl_p < (entry_p + sl_points - 1e-4))
                    ex_reason = 2 if is_trail else 0
                    ex_p = sl_p if bo < sl_p else bo
                elif tp_hit:
                    ex_reason = 1
                    ex_p = tp_p if bo > tp_p else bo
                elif dyn_exits_short[i] != 0:
                    ex_reason = 3
                    ex_p = bo
                elif bm >= 915:
                    ex_reason = 4
                    ex_p = bc
                elif hold_bars >= max_hold_bars:
                    ex_reason = 5
                    ex_p = bo

            if ex_reason >= 0:
                if nt < max_trades:
                    pts = pos * (ex_p - entry_p)
                    gross = pts
                    net = pts - round_trip

                    t_entry_bar[nt] = entry_bar
                    t_exit_bar[nt] = i
                    t_dir[nt] = pos
                    t_entry_p[nt] = entry_p
                    t_exit_p[nt] = ex_p
                    t_pts[nt] = pts
                    t_gross[nt] = gross
                    t_net[nt] = net
                    t_reason[nt] = ex_reason
                    t_mfe[nt] = mfe
                    t_mae[nt] = mae
                    t_hold[nt] = hold_bars
                    t_date[nt] = entry_day
                    nt += 1

                pos = 0

        # 2. ENTRY LOGIC (Strictly >= start_eval_bar)
        if pos == 0 and i >= start_eval_bar:
            bm = minutes[i]
            # Entry window: 09:19 to 14:45 IST
            if 559 <= bm <= 885:
                if entries[i] != 0:
                    pos = entries[i]
                    entry_p = opens[i]
                    entry_bar = i
                    entry_day = date_idx[i]
                    mfe = 0.0
                    mae = 0.0
                    trail_active = False

                    if pos == 1:
                        sl_p = entry_p - sl_points
                        tp_p = (entry_p + tp_points) if tp_points > 0 else -1.0
                    else:
                        sl_p = entry_p + sl_points
                        tp_p = (entry_p - tp_points) if tp_points > 0 else -1.0

    return (
        t_entry_bar[:nt], t_exit_bar[:nt], t_dir[:nt],
        t_entry_p[:nt], t_exit_p[:nt], t_pts[:nt],
        t_gross[:nt], t_net[:nt], t_reason[:nt],
        t_mfe[:nt], t_mae[:nt], t_hold[:nt], t_date[:nt]
    )


def calculate_large_move_metrics(
    net_pnl: np.ndarray,
    gross_pnl: np.ndarray,
    reasons: np.ndarray,
    mfes: np.ndarray,
    maes: np.ndarray,
    holds: np.ndarray,
    date_arr: np.ndarray,
    round_trip_friction: float = 4.0
) -> Dict:
    """Calculates comprehensive large-move metrics, MFE capture %, holding stats, and Tier classification."""
    n = len(net_pnl)
    if n == 0:
        return {"n": 0, "status": "no_trades", "tier": "None"}

    wins = net_pnl > 0
    losses = net_pnl < 0
    nw = int(wins.sum())
    nl = int(losses.sum())

    avg_w = float(net_pnl[wins].mean()) if nw > 0 else 0.0
    avg_l = float(net_pnl[losses].mean()) if nl > 0 else 0.0
    max_w = float(net_pnl.max()) if n > 0 else 0.0
    max_l = float(net_pnl.min()) if n > 0 else 0.0

    gw = float(net_pnl[wins].sum()) if nw > 0 else 0.0
    gl = float(abs(net_pnl[losses].sum())) if nl > 0 else 1e-6
    pf = gw / gl if gl > 0 else np.nan

    tot_net = float(net_pnl.sum())
    tot_gross = float(gross_pnl.sum())
    exp = float(net_pnl.mean())

    cum = np.cumsum(net_pnl)
    peak = np.maximum.accumulate(cum)
    max_dd = float((cum - peak).min())

    std = float(net_pnl.std())
    sharpe = (exp / std * np.sqrt(252)) if std > 0 else 0.0
    n_days = len(np.unique(date_arr)) if len(date_arr) > 0 else 1

    mean_mfe = float(mfes.mean()) if n > 0 else 0.0
    mean_mae = float(maes.mean()) if n > 0 else 0.0
    mean_hold = float(holds.mean()) if n > 0 else 0.0
    mfe_cap_pct = round(float((exp / (mean_mfe + 1e-6)) * 100.0), 2) if mean_mfe > 0 else 0.0

    if exp >= 800.0:
        tier = "Tier E (800-1000+ pts)"
    elif exp >= 600.0:
        tier = "Tier D (600-800 pts)"
    elif exp >= 400.0:
        tier = "Tier C (400-600 pts)"
    elif exp >= 250.0:
        tier = "Tier B (250-400 pts)"
    elif exp >= 100.0:
        tier = "Tier A (100-250 pts)"
    else:
        tier = "Sub-Tier (<100 pts)"

    return {
        "n": n,
        "n_win": nw,
        "n_loss": nl,
        "win_rate": round(nw / n, 4),
        "avg_win": round(avg_w, 2),
        "avg_loss": round(avg_l, 2),
        "max_win": round(max_w, 2),
        "max_loss": round(max_l, 2),
        "profit_factor": round(pf, 3),
        "expectancy": round(exp, 2),
        "gross_pnl": round(tot_gross, 2),
        "friction": round(n * round_trip_friction, 2),
        "net_pnl": round(tot_net, 2),
        "max_drawdown": round(max_dd, 2),
        "sharpe": round(sharpe, 3),
        "mean_mfe": round(mean_mfe, 2),
        "mean_mae": round(mean_mae, 2),
        "mfe_capture_pct": mfe_cap_pct,
        "mean_hold_mins": round(mean_hold, 1),
        "tier": tier,
        "trades_per_day": round(n / n_days, 2) if n_days else 0.0,
        "n_days": n_days,
        "sl_exits": int((reasons == 0).sum()),
        "tp_exits": int((reasons == 1).sum()),
        "trail_exits": int((reasons == 2).sum()),
        "dyn_exits": int((reasons == 3).sum()),
        "eod_exits": int((reasons == 4).sum()),
        "max_hold_exits": int((reasons == 5).sum()),
    }
