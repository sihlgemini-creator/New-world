"""Backtest engine — causal SL/TP trade simulation.

Rules:
- Signal at bar T close → Entry at bar T+1 OPEN
- SL/TP evaluated bar-by-bar (SL checked first, then TP)
- Intraday: mandatory square-off at 15:15, no new entries after 15:00
- Entry only allowed 09:19 onwards
- Full cost model applied per trade
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Dict, List
from config import (
    ENTRY_AFTER_MIN, ENTRY_CUTOFF_MIN, SQUAREOFF_MIN, ROUND_TRIP
)


def simulate(df: pd.DataFrame,
             signals: np.ndarray,
             atr:     np.ndarray,
             sl_mult: float = 1.0,
             rr:      float = 1.5,
             ) -> List[Dict]:
    """Run trade simulation. Returns list of trade dicts."""
    opens   = df["open"].values
    highs   = df["high"].values
    lows    = df["low"].values
    closes  = df["close"].values
    minutes = df["_min"].values
    dates   = df["_date"].values
    n       = len(df)

    trades: List[Dict] = []
    in_trade  = False
    direction = 0
    entry_price = sl_price = tp_price = 0.0
    entry_bar = 0

    for i in range(n):
        # ── Manage open trade ─────────────────────────────────────────────
        if in_trade:
            bar_h, bar_l, bar_c = highs[i], lows[i], closes[i]
            exit_reason = exit_price = None

            if direction == 1:     # LONG
                if bar_l <= sl_price:
                    exit_reason = "SL";   exit_price = sl_price
                elif bar_h >= tp_price:
                    exit_reason = "TP";   exit_price = tp_price
            else:                  # SHORT
                if bar_h >= sl_price:
                    exit_reason = "SL";   exit_price = sl_price
                elif bar_l <= tp_price:
                    exit_reason = "TP";   exit_price = tp_price

            # Intraday square-off
            if exit_reason is None:
                if minutes[i] >= SQUAREOFF_MIN:
                    exit_reason = "SQOFF"; exit_price = bar_c
                elif dates[i] != dates[entry_bar]:
                    exit_reason = "EOD";   exit_price = opens[i]

            if exit_reason:
                pnl = direction * (exit_price - entry_price) - ROUND_TRIP
                trades.append({
                    "entry_bar":    entry_bar,
                    "exit_bar":     i,
                    "direction":    direction,
                    "entry":        entry_price,
                    "exit":         exit_price,
                    "pnl":          pnl,
                    "exit_reason":  exit_reason,
                    "hold":         i - entry_bar,
                    "date":         dates[entry_bar],
                    "entry_min":    minutes[entry_bar],
                })
                in_trade = False

        # ── Look for new entry ────────────────────────────────────────────
        if not in_trade and i + 1 < n:
            sig = int(signals[i])
            if sig == 0:
                continue
            m = int(minutes[i])
            if m < ENTRY_AFTER_MIN or m > ENTRY_CUTOFF_MIN:
                continue

            entry_bar   = i + 1
            entry_price = opens[entry_bar]
            direction   = sig
            sl_d        = max(float(atr[i]) * sl_mult, 1.0)

            if direction == 1:
                sl_price = entry_price - sl_d
                tp_price = entry_price + sl_d * rr
            else:
                sl_price = entry_price + sl_d
                tp_price = entry_price - sl_d * rr

            in_trade = True

    return trades


def metrics(trades: List[Dict], label: str = "") -> Dict:
    """Compute full performance statistics from a list of trade dicts."""
    if len(trades) < 2:
        return {"label": label, "n": len(trades), "status": "insufficient"}

    pnl = np.array([t["pnl"] for t in trades], dtype=float)
    wins = pnl > 0
    losses = ~wins
    n = len(pnl)
    nw = wins.sum()
    nl = losses.sum()

    avg_w = pnl[wins].mean()   if nw > 0 else 0.0
    avg_l = pnl[losses].mean() if nl > 0 else 0.0
    gross_w = pnl[wins].sum()  if nw > 0 else 0.0
    gross_l = abs(pnl[losses].sum()) if nl > 0 else 1e-10

    pf  = gross_w / gross_l
    exp = nw/n * avg_w + nl/n * avg_l

    cum_pnl = np.cumsum(pnl)
    peak    = np.maximum.accumulate(cum_pnl)
    dd      = cum_pnl - peak
    max_dd  = float(dd.min())

    std_pnl = pnl.std()
    sharpe  = (pnl.mean() / std_pnl * math.sqrt(252)) if std_pnl > 0 else 0.0
    neg_std = pnl[pnl < 0].std() if (pnl < 0).sum() > 1 else 1e-10
    sortino = (pnl.mean() / neg_std * math.sqrt(252)) if neg_std > 0 else 0.0

    long_trades  = [t for t in trades if t["direction"] ==  1]
    short_trades = [t for t in trades if t["direction"] == -1]
    l_pnl = np.array([t["pnl"] for t in long_trades])
    s_pnl = np.array([t["pnl"] for t in short_trades])

    n_days = len(set(t["date"] for t in trades))
    tp_exits = sum(1 for t in trades if t["exit_reason"] == "TP")
    sl_exits = sum(1 for t in trades if t["exit_reason"] == "SL")

    return {
        "label":         label,
        "n":             n,
        "n_win":         int(nw),
        "n_loss":        int(nl),
        "win_rate":      round(nw / n, 4),
        "avg_win":       round(float(avg_w), 2),
        "avg_loss":      round(float(avg_l), 2),
        "profit_factor": round(pf, 4),
        "expectancy":    round(float(exp), 4),
        "net_pnl":       round(float(cum_pnl[-1]), 2),
        "max_drawdown":  round(max_dd, 2),
        "sharpe":        round(sharpe, 4),
        "sortino":       round(sortino, 4),
        "n_long":        len(long_trades),
        "n_short":       len(short_trades),
        "long_wr":       round(float((l_pnl > 0).mean()), 4) if len(l_pnl) else 0.0,
        "short_wr":      round(float((s_pnl > 0).mean()), 4) if len(s_pnl) else 0.0,
        "trades_per_day":round(n / n_days, 2) if n_days else 0.0,
        "n_days":        n_days,
        "tp_exits":      tp_exits,
        "sl_exits":      sl_exits,
        "avg_hold":      round(np.array([t["hold"] for t in trades]).mean(), 2),
    }
