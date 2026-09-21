"""
Virat Bharat strategy backtest engine.
This module extracts ONLY the indicator and execution logic from the live
strategy file. No logic is modified — only parameterized so the optimizer can
vary vb_per, vb_mult, use_sltp, sl_pct, tp_pct and qty_pct.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False
    njit = None

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# NUMBA-COMPILED INDICATORS  (logic identical to the original implementation)
# ─────────────────────────────────────────────────────────────────────────────
if HAS_NUMBA:
    @njit(cache=False)
    def _compute_ema_numba(series, length):
        alpha = 2.0 / (length + 1)
        n = len(series)
        result = np.full(n, np.nan)
        valid_count = 0
        first_valid_idx = -1
        for i in range(n):
            if not np.isnan(series[i]):
                if first_valid_idx == -1:
                    first_valid_idx = i
                valid_count += 1
                if valid_count == length:
                    break
        if valid_count < length:
            return result
        seed_pos = first_valid_idx + length - 1
        ema_val = 0.0
        for i in range(first_valid_idx, seed_pos + 1):
            ema_val += series[i]
        ema_val = ema_val / length
        result[seed_pos] = ema_val
        for i in range(seed_pos + 1, n):
            v = series[i]
            if not np.isnan(v):
                ema_val = alpha * v + (1 - alpha) * ema_val
            result[i] = ema_val
        return result

    @njit(cache=False)
    def _compute_smoothrng_numba(x, t, m):
        diff = np.abs(x - np.roll(x, 1))
        diff[0] = np.nan
        avrng = _compute_ema_numba(diff, t)
        return _compute_ema_numba(avrng, t * 2 - 1) * m

    @njit(cache=False)
    def _compute_rngfilt_numba(x, r):
        n = len(x)
        rf = np.full(n, np.nan)
        for i in range(n):
            if np.isnan(x[i]) or np.isnan(r[i]):
                continue
            if i == 0 or np.isnan(rf[i - 1]):
                rf[i] = x[i]
            else:
                prev = rf[i - 1]
                if x[i] > prev:
                    rf[i] = prev if (x[i] - r[i] < prev) else (x[i] - r[i])
                else:
                    rf[i] = prev if (x[i] + r[i] > prev) else (x[i] + r[i])
        return rf

    @njit(cache=False)
    def _compute_vb_signals_numba(src, per, mult):
        smrng = _compute_smoothrng_numba(src, per, mult)
        filt = _compute_rngfilt_numba(src, smrng)
        n = len(src)
        up = np.zeros(n)
        dn = np.zeros(n)
        for i in range(1, n):
            if np.isnan(filt[i]) or np.isnan(filt[i - 1]):
                continue
            if filt[i] > filt[i - 1]:
                up[i] = up[i - 1] + 1
                dn[i] = 0
            elif filt[i] < filt[i - 1]:
                up[i] = 0
                dn[i] = dn[i - 1] + 1
            else:
                up[i] = up[i - 1]
                dn[i] = dn[i - 1]

        longCond = np.zeros(n, dtype=np.bool_)
        shortCond = np.zeros(n, dtype=np.bool_)
        for i in range(1, n):
            if np.isnan(src[i]) or np.isnan(filt[i]):
                continue
            longCond[i] = (src[i] > filt[i]) and (src[i] != src[i - 1]) and (up[i] > 0)
            shortCond[i] = (src[i] < filt[i]) and (src[i] != src[i - 1]) and (dn[i] > 0)

        CondIni = np.zeros(n)
        long_sig = np.zeros(n, dtype=np.bool_)
        short_sig = np.zeros(n, dtype=np.bool_)
        for i in range(1, n):
            if longCond[i]:
                CondIni[i] = 1
            elif shortCond[i]:
                CondIni[i] = -1
            else:
                CondIni[i] = CondIni[i - 1]
            long_sig[i] = longCond[i] and CondIni[i - 1] == -1
            short_sig[i] = shortCond[i] and CondIni[i - 1] == 1

        return long_sig, short_sig


# ─────────────────────────────────────────────────────────────────────────────
# INDICATORS  (pure-Python fallback; kept identical to the original implementation)
# ─────────────────────────────────────────────────────────────────────────────
def compute_ema(series: np.ndarray, length: int) -> np.ndarray:
    alpha = 2.0 / (length + 1)
    result = np.full(len(series), np.nan)
    valid = np.where(~np.isnan(series))[0]
    if len(valid) < length:
        return result
    ema_val = float(np.mean(series[valid[:length]]))
    seed_pos = valid[length - 1]
    result[seed_pos] = ema_val
    for i in range(seed_pos + 1, len(series)):
        v = series[i]
        if not np.isnan(v):
            ema_val = alpha * v + (1 - alpha) * ema_val
        result[i] = ema_val
    return result


def compute_smoothrng(x: np.ndarray, t: int, m: float) -> np.ndarray:
    diff = np.abs(x - np.roll(x, 1))
    diff[0] = np.nan
    avrng = compute_ema(diff, t)
    return compute_ema(avrng, t * 2 - 1) * m


def compute_rngfilt(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    n = len(x)
    rf = np.full(n, np.nan)
    for i in range(n):
        if np.isnan(x[i]) or np.isnan(r[i]):
            continue
        if i == 0 or np.isnan(rf[i - 1]):
            rf[i] = x[i]
        else:
            prev = rf[i - 1]
            if x[i] > prev:
                rf[i] = prev if (x[i] - r[i] < prev) else (x[i] - r[i])
            else:
                rf[i] = prev if (x[i] + r[i] > prev) else (x[i] + r[i])
    return rf


def compute_vb_signals(src: np.ndarray, per: int, mult: float) -> tuple[np.ndarray, np.ndarray]:
    if HAS_NUMBA:
        return _compute_vb_signals_numba(src.astype(np.float64), per, float(mult))
    smrng = compute_smoothrng(src, per, mult)
    filt = compute_rngfilt(src, smrng)
    n = len(src)
    up = np.zeros(n)
    dn = np.zeros(n)
    for i in range(1, n):
        if np.isnan(filt[i]) or np.isnan(filt[i - 1]):
            continue
        if filt[i] > filt[i - 1]:
            up[i] = up[i - 1] + 1
            dn[i] = 0
        elif filt[i] < filt[i - 1]:
            up[i] = 0
            dn[i] = dn[i - 1] + 1
        else:
            up[i] = up[i - 1]
            dn[i] = dn[i - 1]

    longCond = np.zeros(n, bool)
    shortCond = np.zeros(n, bool)
    for i in range(1, n):
        if np.isnan(src[i]) or np.isnan(filt[i]):
            continue
        longCond[i] = (src[i] > filt[i]) and (src[i] != src[i - 1]) and (up[i] > 0)
        shortCond[i] = (src[i] < filt[i]) and (src[i] != src[i - 1]) and (dn[i] > 0)

    CondIni = np.zeros(n)
    long_sig = np.zeros(n, bool)
    short_sig = np.zeros(n, bool)
    for i in range(1, n):
        if longCond[i]:
            CondIni[i] = 1
        elif shortCond[i]:
            CondIni[i] = -1
        else:
            CondIni[i] = CondIni[i - 1]
        long_sig[i] = longCond[i] and CondIni[i - 1] == -1
        short_sig[i] = shortCond[i] and CondIni[i - 1] == 1

    return long_sig, short_sig


# ─────────────────────────────────────────────────────────────────────────────
# NUMBA EXECUTION ENGINE  (logic identical to original; instrumented for metrics)
# ─────────────────────────────────────────────────────────────────────────────
if HAS_NUMBA:
    @njit(cache=False)
    def _execute_backtest_detailed(
        src, op, hi, lo, long_sig, short_sig,
        use_sltp_i, sl_pct, tp_pct, qty_pct,
        initial_capital, commission, long_only_i
    ):
        n = len(src)
        position = 0
        entry_price = 0.0
        entry_qty = 0.0
        sl_price = 0.0
        tp_price = 0.0
        equity = float(initial_capital)
        entry_bar = -1

        max_trades = n
        t_entry_bar = np.zeros(max_trades, dtype=np.int32)
        t_exit_bar = np.zeros(max_trades, dtype=np.int32)
        t_entry_price = np.zeros(max_trades, dtype=np.float64)
        t_exit_price = np.zeros(max_trades, dtype=np.float64)
        t_pnl = np.zeros(max_trades, dtype=np.float64)
        t_qty = np.zeros(max_trades, dtype=np.float64)
        t_direction = np.zeros(max_trades, dtype=np.int8)
        t_is_win = np.zeros(max_trades, dtype=np.int8)
        trade_idx = 0

        equity_curve = np.zeros(n, dtype=np.float64)

        for i in range(n):
            o = op[i]
            h = hi[i]
            l = lo[i]
            c = src[i]

            # 1. Manage Exits (SL/TP) — identical logic to the original
            if position != 0 and use_sltp_i == 1 and i > entry_bar:
                exited = 0
                xp = 0.0

                if position == 1:  # Long
                    if c > o:
                        if o >= tp_price:
                            xp, exited = o, 1
                        elif h >= tp_price:
                            xp, exited = tp_price, 1
                        elif o <= sl_price:
                            xp, exited = o, 1
                        elif l <= sl_price:
                            xp, exited = sl_price, 1
                    else:
                        if o <= sl_price:
                            xp, exited = o, 1
                        elif l <= sl_price:
                            xp, exited = sl_price, 1
                        elif o >= tp_price:
                            xp, exited = o, 1
                        elif h >= tp_price:
                            xp, exited = tp_price, 1
                elif position == -1:  # Short
                    if c < o:
                        if o <= tp_price:
                            xp, exited = o, 1
                        elif l <= tp_price:
                            xp, exited = tp_price, 1
                        elif o >= sl_price:
                            xp, exited = o, 1
                        elif h >= sl_price:
                            xp, exited = sl_price, 1
                    else:
                        if o >= sl_price:
                            xp, exited = o, 1
                        elif h >= sl_price:
                            xp, exited = sl_price, 1
                        elif o <= tp_price:
                            xp, exited = o, 1
                        elif l <= tp_price:
                            xp, exited = tp_price, 1

                if exited:
                    pnl_ticks = (xp - entry_price) if position == 1 else (entry_price - xp)
                    comm = entry_qty * (entry_price + xp) * (commission / 100.0)
                    trade_pnl = entry_qty * pnl_ticks - comm
                    equity += trade_pnl

                    t_entry_bar[trade_idx] = entry_bar
                    t_exit_bar[trade_idx] = i
                    t_entry_price[trade_idx] = entry_price
                    t_exit_price[trade_idx] = xp
                    t_pnl[trade_idx] = trade_pnl
                    t_qty[trade_idx] = entry_qty
                    t_direction[trade_idx] = position
                    t_is_win[trade_idx] = 1 if pnl_ticks > 0 else 0
                    trade_idx += 1
                    position = 0

            # 2. Long Entry
            if long_sig[i]:
                if position == -1:
                    pnl_ticks = entry_price - c
                    comm = entry_qty * (entry_price + c) * (commission / 100.0)
                    trade_pnl = entry_qty * pnl_ticks - comm
                    equity += trade_pnl

                    t_entry_bar[trade_idx] = entry_bar
                    t_exit_bar[trade_idx] = i
                    t_entry_price[trade_idx] = entry_price
                    t_exit_price[trade_idx] = c
                    t_pnl[trade_idx] = trade_pnl
                    t_qty[trade_idx] = entry_qty
                    t_direction[trade_idx] = -1
                    t_is_win[trade_idx] = 1 if pnl_ticks > 0 else 0
                    trade_idx += 1
                    position = 0

                position = 1
                entry_price = c
                entry_bar = i
                entry_qty = (equity * qty_pct / 100.0) / c if c > 0 else 0.0
                if use_sltp_i == 1:
                    sl_price = entry_price * (1.0 - sl_pct / 100.0)
                    tp_price = entry_price * (1.0 + tp_pct / 100.0)

            # 3. Short Entry (only if long_only is False)
            elif short_sig[i] and long_only_i == 0:
                if position == 1:
                    pnl_ticks = c - entry_price
                    comm = entry_qty * (entry_price + c) * (commission / 100.0)
                    trade_pnl = entry_qty * pnl_ticks - comm
                    equity += trade_pnl

                    t_entry_bar[trade_idx] = entry_bar
                    t_exit_bar[trade_idx] = i
                    t_entry_price[trade_idx] = entry_price
                    t_exit_price[trade_idx] = c
                    t_pnl[trade_idx] = trade_pnl
                    t_qty[trade_idx] = entry_qty
                    t_direction[trade_idx] = 1
                    t_is_win[trade_idx] = 1 if pnl_ticks > 0 else 0
                    trade_idx += 1
                    position = 0

                position = -1
                entry_price = c
                entry_bar = i
                entry_qty = (equity * qty_pct / 100.0) / c if c > 0 else 0.0
                if use_sltp_i == 1:
                    sl_price = entry_price * (1.0 + sl_pct / 100.0)
                    tp_price = entry_price * (1.0 - tp_pct / 100.0)

            # Mark-to-market equity for the equity curve
            mtm = equity
            if position == 1:
                mtm += entry_qty * (c - entry_price)
            elif position == -1:
                mtm += entry_qty * (entry_price - c)
            equity_curve[i] = mtm

        return (
            equity_curve,
            t_entry_bar[:trade_idx],
            t_exit_bar[:trade_idx],
            t_entry_price[:trade_idx],
            t_exit_price[:trade_idx],
            t_pnl[:trade_idx],
            t_qty[:trade_idx],
            t_direction[:trade_idx],
            t_is_win[:trade_idx],
            equity,
        )


# Pure-Python fallback — used only when Numba is unavailable.
def _execute_backtest_detailed_python(
    src, op, hi, lo, long_sig, short_sig,
    use_sltp, sl_pct, tp_pct, qty_pct,
    initial_capital, commission, long_only
):
    n = len(src)
    position = 0
    entry_price = 0.0
    entry_qty = 0.0
    sl_price = 0.0
    tp_price = 0.0
    equity = float(initial_capital)
    entry_bar = -1

    trades = []
    equity_curve = np.zeros(n, dtype=np.float64)

    for i in range(n):
        o, h, l, c = op[i], hi[i], lo[i], src[i]

        if position != 0 and use_sltp and i > entry_bar:
            exited = False
            xp = 0.0
            if position == 1:
                if c > o:
                    if o >= tp_price:
                        xp, exited = o, True
                    elif h >= tp_price:
                        xp, exited = tp_price, True
                    elif o <= sl_price:
                        xp, exited = o, True
                    elif l <= sl_price:
                        xp, exited = sl_price, True
                else:
                    if o <= sl_price:
                        xp, exited = o, True
                    elif l <= sl_price:
                        xp, exited = sl_price, True
                    elif o >= tp_price:
                        xp, exited = o, True
                    elif h >= tp_price:
                        xp, exited = tp_price, True
            else:
                if c < o:
                    if o <= tp_price:
                        xp, exited = o, True
                    elif l <= tp_price:
                        xp, exited = tp_price, True
                    elif o >= sl_price:
                        xp, exited = o, True
                    elif h >= sl_price:
                        xp, exited = sl_price, True
                else:
                    if o >= sl_price:
                        xp, exited = o, True
                    elif h >= sl_price:
                        xp, exited = sl_price, True
                    elif o <= tp_price:
                        xp, exited = o, True
                    elif l <= tp_price:
                        xp, exited = tp_price, True

            if exited:
                pnl_ticks = (xp - entry_price) if position == 1 else (entry_price - xp)
                comm = entry_qty * (entry_price + xp) * (commission / 100.0)
                trade_pnl = entry_qty * pnl_ticks - comm
                equity += trade_pnl
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": xp,
                    "pnl": trade_pnl, "qty": entry_qty,
                    "direction": position, "is_win": pnl_ticks > 0,
                })
                position = 0

        if long_sig[i]:
            if position == -1:
                pnl_ticks = entry_price - c
                comm = entry_qty * (entry_price + c) * (commission / 100.0)
                trade_pnl = entry_qty * pnl_ticks - comm
                equity += trade_pnl
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": c,
                    "pnl": trade_pnl, "qty": entry_qty,
                    "direction": -1, "is_win": pnl_ticks > 0,
                })
                position = 0
            position = 1
            entry_price = c
            entry_bar = i
            entry_qty = (equity * qty_pct / 100.0) / c if c > 0 else 0.0
            if use_sltp:
                sl_price = entry_price * (1.0 - sl_pct / 100.0)
                tp_price = entry_price * (1.0 + tp_pct / 100.0)
        elif short_sig[i] and not long_only:
            if position == 1:
                pnl_ticks = c - entry_price
                comm = entry_qty * (entry_price + c) * (commission / 100.0)
                trade_pnl = entry_qty * pnl_ticks - comm
                equity += trade_pnl
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": c,
                    "pnl": trade_pnl, "qty": entry_qty,
                    "direction": 1, "is_win": pnl_ticks > 0,
                })
                position = 0
            position = -1
            entry_price = c
            entry_bar = i
            entry_qty = (equity * qty_pct / 100.0) / c if c > 0 else 0.0
            if use_sltp:
                sl_price = entry_price * (1.0 + sl_pct / 100.0)
                tp_price = entry_price * (1.0 - tp_pct / 100.0)

        mtm = equity
        if position == 1:
            mtm += entry_qty * (c - entry_price)
        elif position == -1:
            mtm += entry_qty * (entry_price - c)
        equity_curve[i] = mtm

    df_trades = pd.DataFrame(trades)
    if df_trades.empty:
        df_trades = pd.DataFrame(columns=[
            "entry_bar", "exit_bar", "entry_price", "exit_price",
            "pnl", "qty", "direction", "is_win"
        ])
    return equity_curve, df_trades, equity


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC INTERFACE
# ─────────────────────────────────────────────────────────────────────────────
def load_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a Sensex spot CSV and return a chronologically sorted DataFrame."""
    df = pd.read_csv(csv_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume"
    })
    return df


def _run_backtest_core(
    df: pd.DataFrame,
    long_sig: np.ndarray,
    short_sig: np.ndarray,
    use_sltp: bool,
    sl_pct: float,
    tp_pct: float,
    qty_pct: float,
    initial_capital: float,
    commission: float,
    long_only: bool,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Internal backtest core that uses pre-computed signal arrays."""
    src = df["close"].values.astype(np.float64)
    op = df["open"].values.astype(np.float64)
    hi = df["high"].values.astype(np.float64)
    lo = df["low"].values.astype(np.float64)

    if HAS_NUMBA:
        (
            equity_curve,
            t_entry_bar, t_exit_bar,
            t_entry_price, t_exit_price,
            t_pnl, t_qty, t_direction, t_is_win,
            final_equity,
        ) = _execute_backtest_detailed(
            src, op, hi, lo,
            long_sig.astype(np.int8), short_sig.astype(np.int8),
            1 if use_sltp else 0,
            float(sl_pct), float(tp_pct), float(qty_pct),
            float(initial_capital), float(commission), 1 if long_only else 0,
        )
        trades = pd.DataFrame({
            "entry_bar": t_entry_bar,
            "exit_bar": t_exit_bar,
            "entry_price": t_entry_price,
            "exit_price": t_exit_price,
            "pnl": t_pnl,
            "qty": t_qty,
            "direction": t_direction,
            "is_win": t_is_win,
        })
    else:
        equity_curve, trades, final_equity = _execute_backtest_detailed_python(
            src, op, hi, lo, long_sig, short_sig,
            use_sltp, sl_pct, tp_pct, qty_pct,
            initial_capital, commission, long_only,
        )

    trades["entry_time"] = df["Datetime"].iloc[trades["entry_bar"].values].values
    trades["exit_time"] = df["Datetime"].iloc[trades["exit_bar"].values].values
    trades["holding_bars"] = trades["exit_bar"] - trades["entry_bar"]
    return trades, equity_curve, final_equity


def run_backtest(
    df: pd.DataFrame,
    vb_per: int,
    vb_mult: float,
    use_sltp: bool,
    sl_pct: float,
    tp_pct: float,
    qty_pct: float,
    initial_capital: float = 100_000.0,
    commission: float = 0.02,
    long_only: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """
    Run the Virat Bharat backtest on the supplied OHLCV DataFrame.

    Returns
    -------
    trades : pd.DataFrame
        One row per closed trade.
    equity_curve : np.ndarray
        Mark-to-market equity at every bar.
    final_equity : float
        Realized equity after the last closed trade.
    """
    src = df["close"].values.astype(np.float64)
    long_sig, short_sig = compute_vb_signals(src, vb_per, vb_mult)
    return _run_backtest_core(
        df, long_sig, short_sig,
        use_sltp, sl_pct, tp_pct, qty_pct,
        initial_capital, commission, long_only,
    )


def run_backtest_with_signals(
    df: pd.DataFrame,
    long_sig: np.ndarray,
    short_sig: np.ndarray,
    use_sltp: bool,
    sl_pct: float,
    tp_pct: float,
    qty_pct: float,
    initial_capital: float = 100_000.0,
    commission: float = 0.02,
    long_only: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """
    Run the backtest using pre-computed signal arrays (avoids recomputing
    indicators for every SL/TP/qty permutation).
    """
    return _run_backtest_core(
        df, long_sig, short_sig,
        use_sltp, sl_pct, tp_pct, qty_pct,
        initial_capital, commission, long_only,
    )
