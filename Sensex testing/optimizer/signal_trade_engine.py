"""
Signal-to-signal and SL/TP trade engines using:
- Entry at OPEN of next candle after signal
- No-SL/TP: exit at CLOSE of opposite-signal candle
- SL/TP: exit on SL/TP hit during a candle, else on opposite signal
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False
    njit = None

warnings.filterwarnings("ignore")

from optimizer.vb_strategy import compute_vb_signals


@njit(cache=False)
def _simulate_signal_to_signal(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    buy_sig: np.ndarray,
    sell_sig: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Alternating long/short trades. Entry at open of next candle after signal.
    Exit at close of candle where opposite signal fires.
    Returns arrays of trade details.
    """
    n = len(op)
    # Pre-allocate max possible trades
    max_trades = n
    t_entry_idx = np.zeros(max_trades, dtype=np.int32)
    t_exit_idx = np.zeros(max_trades, dtype=np.int32)
    t_entry_price = np.zeros(max_trades, dtype=np.float64)
    t_exit_price = np.zeros(max_trades, dtype=np.float64)
    t_pnl = np.zeros(max_trades, dtype=np.float64)
    t_type = np.zeros(max_trades, dtype=np.int8)  # 1=LONG, -1=SHORT
    t_is_win = np.zeros(max_trades, dtype=np.int8)

    position = 0  # 0=none, 1=long, -1=short
    entry_idx = -1
    entry_price = 0.0
    trade_idx = 0

    for i in range(n):
        # Check for opposite signal to exit
        if position == 1 and sell_sig[i]:
            exit_price = cl[i]
            pnl = exit_price - entry_price
            t_entry_idx[trade_idx] = entry_idx
            t_exit_idx[trade_idx] = i
            t_entry_price[trade_idx] = entry_price
            t_exit_price[trade_idx] = exit_price
            t_pnl[trade_idx] = pnl
            t_type[trade_idx] = 1
            t_is_win[trade_idx] = 1 if pnl > 0 else 0
            trade_idx += 1
            position = 0

        elif position == -1 and buy_sig[i]:
            exit_price = cl[i]
            pnl = entry_price - exit_price
            t_entry_idx[trade_idx] = entry_idx
            t_exit_idx[trade_idx] = i
            t_entry_price[trade_idx] = entry_price
            t_exit_price[trade_idx] = exit_price
            t_pnl[trade_idx] = pnl
            t_type[trade_idx] = -1
            t_is_win[trade_idx] = 1 if pnl > 0 else 0
            trade_idx += 1
            position = 0

        # Enter new position if flat and signal present
        if position == 0:
            if buy_sig[i] and i + 1 < n:
                position = 1
                entry_idx = i + 1
                entry_price = op[i + 1]
            elif sell_sig[i] and i + 1 < n:
                position = -1
                entry_idx = i + 1
                entry_price = op[i + 1]

    return (
        t_entry_idx[:trade_idx],
        t_exit_idx[:trade_idx],
        t_entry_price[:trade_idx],
        t_exit_price[:trade_idx],
        t_pnl[:trade_idx],
        t_type[:trade_idx],
        t_is_win[:trade_idx],
    )


@njit(cache=False)
def _simulate_with_sltp(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    buy_sig: np.ndarray,
    sell_sig: np.ndarray,
    sl_pct: float,
    tp_pct: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Alternating long/short trades with SL/TP.
    Entry at open of next candle after signal.
    Exit at first hit of SL or TP, or at opposite signal if neither hits.
    """
    n = len(op)
    max_trades = n
    t_entry_idx = np.zeros(max_trades, dtype=np.int32)
    t_exit_idx = np.zeros(max_trades, dtype=np.int32)
    t_entry_price = np.zeros(max_trades, dtype=np.float64)
    t_exit_price = np.zeros(max_trades, dtype=np.float64)
    t_pnl = np.zeros(max_trades, dtype=np.float64)
    t_type = np.zeros(max_trades, dtype=np.int8)
    t_is_win = np.zeros(max_trades, dtype=np.int8)

    position = 0
    entry_idx = -1
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    trade_idx = 0

    for i in range(n):
        # Exit existing position if SL/TP hit during this bar
        if position != 0:
            exited = False
            xp = 0.0
            if position == 1:
                # Long: check if low <= SL or high >= TP
                if lo[i] <= sl_price:
                    xp = sl_price
                    exited = True
                elif hi[i] >= tp_price:
                    xp = tp_price
                    exited = True
            else:
                # Short: check if high >= SL or low <= TP
                if hi[i] >= sl_price:
                    xp = sl_price
                    exited = True
                elif lo[i] <= tp_price:
                    xp = tp_price
                    exited = True

            if exited:
                pnl = (xp - entry_price) if position == 1 else (entry_price - xp)
                t_entry_idx[trade_idx] = entry_idx
                t_exit_idx[trade_idx] = i
                t_entry_price[trade_idx] = entry_price
                t_exit_price[trade_idx] = xp
                t_pnl[trade_idx] = pnl
                t_type[trade_idx] = position
                t_is_win[trade_idx] = 1 if pnl > 0 else 0
                trade_idx += 1
                position = 0

        # Check opposite signal exit (only if still in position and not already exited)
        if position == 1 and sell_sig[i]:
            xp = cl[i]
            pnl = xp - entry_price
            t_entry_idx[trade_idx] = entry_idx
            t_exit_idx[trade_idx] = i
            t_entry_price[trade_idx] = entry_price
            t_exit_price[trade_idx] = xp
            t_pnl[trade_idx] = pnl
            t_type[trade_idx] = 1
            t_is_win[trade_idx] = 1 if pnl > 0 else 0
            trade_idx += 1
            position = 0
        elif position == -1 and buy_sig[i]:
            xp = cl[i]
            pnl = entry_price - xp
            t_entry_idx[trade_idx] = entry_idx
            t_exit_idx[trade_idx] = i
            t_entry_price[trade_idx] = entry_price
            t_exit_price[trade_idx] = xp
            t_pnl[trade_idx] = pnl
            t_type[trade_idx] = -1
            t_is_win[trade_idx] = 1 if pnl > 0 else 0
            trade_idx += 1
            position = 0

        # Enter new position if flat and signal present
        if position == 0:
            if buy_sig[i] and i + 1 < n:
                position = 1
                entry_idx = i + 1
                entry_price = op[i + 1]
                sl_price = entry_price * (1.0 - sl_pct / 100.0)
                tp_price = entry_price * (1.0 + tp_pct / 100.0)
            elif sell_sig[i] and i + 1 < n:
                position = -1
                entry_idx = i + 1
                entry_price = op[i + 1]
                sl_price = entry_price * (1.0 + sl_pct / 100.0)
                tp_price = entry_price * (1.0 - tp_pct / 100.0)

    return (
        t_entry_idx[:trade_idx],
        t_exit_idx[:trade_idx],
        t_entry_price[:trade_idx],
        t_exit_price[:trade_idx],
        t_pnl[:trade_idx],
        t_type[:trade_idx],
        t_is_win[:trade_idx],
    )


def trades_to_dataframe(
    df: pd.DataFrame,
    entry_idx: np.ndarray,
    exit_idx: np.ndarray,
    entry_price: np.ndarray,
    exit_price: np.ndarray,
    pnl: np.ndarray,
    ttype: np.ndarray,
    is_win: np.ndarray,
) -> pd.DataFrame:
    if len(entry_idx) == 0:
        return pd.DataFrame(columns=[
            "Trade #", "Trade Type", "Entry DateTime", "Entry Price",
            "Exit DateTime", "Exit Price", "Points Captured", "Win"
        ])

    return pd.DataFrame({
        "Trade #": np.arange(1, len(entry_idx) + 1),
        "Trade Type": np.where(ttype == 1, "LONG", "SHORT"),
        "Entry DateTime": df["Datetime"].iloc[entry_idx].values,
        "Entry Price": entry_price,
        "Exit DateTime": df["Datetime"].iloc[exit_idx].values,
        "Exit Price": exit_price,
        "Points Captured": pnl,
        "Win": is_win.astype(bool),
    })


def simulate_signal_to_signal(df: pd.DataFrame, vb_per: int, vb_mult: float) -> pd.DataFrame:
    src = df["close"].values.astype(np.float64)
    buy_sig, sell_sig = compute_vb_signals(src, vb_per, vb_mult)
    op = df["open"].values.astype(np.float64)
    hi = df["high"].values.astype(np.float64)
    lo = df["low"].values.astype(np.float64)
    cl = df["close"].values.astype(np.float64)

    arrays = _simulate_signal_to_signal(op, hi, lo, cl, buy_sig.astype(np.int8), sell_sig.astype(np.int8))
    return trades_to_dataframe(df, *arrays)


def simulate_with_sltp(df: pd.DataFrame, vb_per: int, vb_mult: float, sl_pct: float, tp_pct: float) -> pd.DataFrame:
    src = df["close"].values.astype(np.float64)
    buy_sig, sell_sig = compute_vb_signals(src, vb_per, vb_mult)
    op = df["open"].values.astype(np.float64)
    hi = df["high"].values.astype(np.float64)
    lo = df["low"].values.astype(np.float64)
    cl = df["close"].values.astype(np.float64)

    arrays = _simulate_with_sltp(op, hi, lo, cl, buy_sig.astype(np.int8), sell_sig.astype(np.int8), sl_pct, tp_pct)
    return trades_to_dataframe(df, *arrays)


def compute_trade_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_points": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "avg_trade": 0.0}
    wins = trades[trades["Points Captured"] > 0]
    losses = trades[trades["Points Captured"] <= 0]
    gross_profit = float(wins["Points Captured"].sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses["Points Captured"].sum())) if len(losses) else 0.0
    pf = gross_profit / gross_loss if gross_loss > 1e-9 else float("inf")
    return {
        "trades": n,
        "win_rate": len(wins) / n,
        "profit_factor": pf,
        "net_points": float(trades["Points Captured"].sum()),
        "avg_win": float(wins["Points Captured"].mean()) if len(wins) else 0.0,
        "avg_loss": float(losses["Points Captured"].mean()) if len(losses) else 0.0,
        "avg_trade": float(trades["Points Captured"].mean()),
    }
