"""Numba-accelerated backtest simulation.

The inner trade-loop is compiled to native code with @njit.
Runs ~50-100x faster than pure Python for large datasets.
"""
from __future__ import annotations
import numpy as np
from numba import njit
import math

# ── Numba JIT core ─────────────────────────────────────────────────────────

@njit(cache=True)
def _simulate_core(
    opens:    np.ndarray,   # float64
    highs:    np.ndarray,
    lows:     np.ndarray,
    closes:   np.ndarray,
    minutes:  np.ndarray,   # int32
    date_idx: np.ndarray,   # int32 — integer day index per bar
    signals:  np.ndarray,   # int8: 1=L,-1=S,0=N
    atr:      np.ndarray,   # float64
    sl_mult:  float,
    rr:       float,
    entry_after:  int,      # minute threshold
    entry_cutoff: int,
    squareoff:    int,
    round_trip:   float,
):
    """Returns parallel arrays for each trade (fixed max = n/2)."""
    n = len(opens)
    max_trades = n

    # Pre-allocate result arrays
    t_entry   = np.empty(max_trades, np.int32)
    t_exit    = np.empty(max_trades, np.int32)
    t_dir     = np.empty(max_trades, np.int8)
    t_pnl     = np.empty(max_trades, np.float64)
    t_entry_p = np.empty(max_trades, np.float64)
    t_exit_p  = np.empty(max_trades, np.float64)
    t_reason  = np.empty(max_trades, np.int8)   # 0=SL,1=TP,2=SQOFF,3=EOD
    t_hold    = np.empty(max_trades, np.int32)
    t_emin    = np.empty(max_trades, np.int32)
    t_date    = np.empty(max_trades, np.int32)

    nt = 0
    in_trade = False
    direction = 0
    entry_bar = 0
    entry_p = sl_p = tp_p = 0.0

    for i in range(n):
        if in_trade:
            bh = highs[i]
            bl = lows[i]
            bc = closes[i]
            bm = minutes[i]
            bd = date_idx[i]
            exit_reason = -1
            exit_p      = 0.0

            if direction == 1:          # LONG: SL first, then TP
                if bl <= sl_p:
                    exit_reason = 0; exit_p = sl_p
                elif bh >= tp_p:
                    exit_reason = 1; exit_p = tp_p
            else:                       # SHORT
                if bh >= sl_p:
                    exit_reason = 0; exit_p = sl_p
                elif bl <= tp_p:
                    exit_reason = 1; exit_p = tp_p

            if exit_reason == -1:
                if bm >= squareoff:
                    exit_reason = 2; exit_p = bc
                elif bd != date_idx[entry_bar]:
                    exit_reason = 3; exit_p = opens[i]

            if exit_reason >= 0:
                if nt < max_trades:
                    pnl = direction * (exit_p - entry_p) - round_trip
                    t_entry[nt]   = entry_bar
                    t_exit[nt]    = i
                    t_dir[nt]     = direction
                    t_pnl[nt]     = pnl
                    t_entry_p[nt] = entry_p
                    t_exit_p[nt]  = exit_p
                    t_reason[nt]  = exit_reason
                    t_hold[nt]    = i - entry_bar
                    t_emin[nt]    = minutes[entry_bar]
                    t_date[nt]    = date_idx[entry_bar]
                    nt += 1
                in_trade = False

        if not in_trade and i + 1 < n:
            sig = signals[i]
            if sig == 0:
                continue
            m = minutes[i]
            if m < entry_after or m > entry_cutoff:
                continue

            entry_bar = i + 1
            entry_p   = opens[entry_bar]
            direction = int(sig)
            sl_d      = atr[i] * sl_mult
            if sl_d < 1.0:
                sl_d = 1.0

            if direction == 1:
                sl_p = entry_p - sl_d
                tp_p = entry_p + sl_d * rr
            else:
                sl_p = entry_p + sl_d
                tp_p = entry_p - sl_d * rr

            in_trade = True

    return (t_entry[:nt], t_exit[:nt], t_dir[:nt], t_pnl[:nt],
            t_entry_p[:nt], t_exit_p[:nt], t_reason[:nt],
            t_hold[:nt], t_emin[:nt], t_date[:nt])


# ── Metrics from arrays ─────────────────────────────────────────────────────

def metrics_fast(
    t_pnl:   np.ndarray,
    t_dir:   np.ndarray,
    t_emin:  np.ndarray,
    t_date:  np.ndarray,
    t_reason:np.ndarray,
    t_hold:  np.ndarray,
    label:   str = "",
) -> dict:
    n = len(t_pnl)
    if n < 2:
        return {"label": label, "n": n, "status": "insufficient"}

    wins   = t_pnl > 0
    losses = ~wins
    nw = int(wins.sum())
    nl = int(losses.sum())

    avg_w = float(t_pnl[wins].mean())   if nw > 0 else 0.0
    avg_l = float(t_pnl[losses].mean()) if nl > 0 else 0.0
    gw    = float(t_pnl[wins].sum())    if nw > 0 else 0.0
    gl    = float(abs(t_pnl[losses].sum())) if nl > 0 else 1e-10
    pf    = gw / gl
    exp   = nw/n * avg_w + nl/n * avg_l

    cum  = np.cumsum(t_pnl)
    peak = np.maximum.accumulate(cum)
    max_dd = float((cum - peak).min())

    std = t_pnl.std()
    sharpe  = (t_pnl.mean() / std  * math.sqrt(252)) if std > 0 else 0.0
    neg = t_pnl[t_pnl < 0]
    ns  = neg.std() if len(neg) > 1 else 1e-10
    sortino = (t_pnl.mean() / ns * math.sqrt(252)) if ns > 0 else 0.0

    long_m  = t_dir == 1
    short_m = t_dir == -1
    lw = float((t_pnl[long_m]  > 0).mean()) if long_m.sum()  > 0 else 0.0
    sw = float((t_pnl[short_m] > 0).mean()) if short_m.sum() > 0 else 0.0

    n_days = len(set(t_date.tolist()))

    return {
        "label":         label,
        "n":             n,
        "n_win":         nw,
        "n_loss":        nl,
        "win_rate":      round(nw / n, 4),
        "avg_win":       round(avg_w, 2),
        "avg_loss":      round(avg_l, 2),
        "profit_factor": round(pf, 4),
        "expectancy":    round(exp, 4),
        "net_pnl":       round(float(cum[-1]), 2),
        "max_drawdown":  round(max_dd, 2),
        "sharpe":        round(sharpe, 4),
        "sortino":       round(sortino, 4),
        "n_long":        int(long_m.sum()),
        "n_short":       int(short_m.sum()),
        "long_wr":       round(lw, 4),
        "short_wr":      round(sw, 4),
        "trades_per_day":round(n / n_days, 2) if n_days else 0.0,
        "n_days":        n_days,
        "tp_exits":      int((t_reason == 1).sum()),
        "sl_exits":      int((t_reason == 0).sum()),
        "avg_hold":      round(float(t_hold.mean()), 2),
    }


# ── Public wrapper ──────────────────────────────────────────────────────────

def simulate_fast(
    opens:    np.ndarray,
    highs:    np.ndarray,
    lows:     np.ndarray,
    closes:   np.ndarray,
    minutes:  np.ndarray,
    date_idx: np.ndarray,
    signals:  np.ndarray,
    atr:      np.ndarray,
    sl_mult:  float,
    rr:       float,
    entry_after:  int,
    entry_cutoff: int,
    squareoff:    int,
    round_trip:   float,
) -> tuple:
    """Run simulation and return raw result arrays."""
    return _simulate_core(
        opens.astype(np.float64),
        highs.astype(np.float64),
        lows.astype(np.float64),
        closes.astype(np.float64),
        minutes.astype(np.int32),
        date_idx.astype(np.int32),
        signals.astype(np.int8),
        atr.astype(np.float64),
        float(sl_mult), float(rr),
        int(entry_after), int(entry_cutoff), int(squareoff),
        float(round_trip),
    )


def warmup():
    """JIT-compile the numba function once with tiny dummy data."""
    n = 50
    dummy = np.ones(n, dtype=np.float64) * 100.0
    mins  = np.tile(np.arange(555, 915, 7, dtype=np.int32), n // 50 + 1)[:n]
    didx  = np.zeros(n, dtype=np.int32)
    sigs  = np.zeros(n, dtype=np.int8); sigs[0] = 1; sigs[10] = -1
    atr   = np.ones(n, dtype=np.float64) * 20.0
    _simulate_core(dummy, dummy+5, dummy-5, dummy, mins, didx,
                   sigs, atr, 1.0, 1.5, 559, 900, 915, 4.0)
    print("  [numba] JIT warm-up done.", flush=True)


if __name__ == "__main__":
    warmup()
    print("Numba backtest engine ready.")
