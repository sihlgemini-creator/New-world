"""
Pine Script parity backtest engine for the Micro Dots / Color Signals strategy.

This is a line-by-line, parameterizable port of the exact logic in backtester.py.
The indicator math, signal definitions, and bar-by-bar execution order are kept
identical to the TradingView implementation. Only the input parameters are exposed
for optimization.

The Numba JIT path is used when numba is available. The pure-Python fallback mirrors
the same logic so the two paths are interchangeable.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False
    njit = None

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Indicator helpers — exact Pine semantics
# ---------------------------------------------------------------------------
def _nz(x, replacement=0.0):
    """Exact Pine nz(): only na/None/NaN is replaced."""
    if x is None:
        return replacement
    try:
        if np.isnan(x):
            return replacement
    except Exception:
        pass
    return x


def _is_na(x):
    if x is None:
        return True
    try:
        return np.isnan(x)
    except Exception:
        return False


if HAS_NUMBA:
    @njit(cache=True)
    def _true_range_numba(high, low, close):
        n = len(high)
        tr = np.empty(n, dtype=np.float64)
        for i in range(n):
            if i == 0:
                tr[i] = high[i] - low[i]
            else:
                a = high[i] - low[i]
                b = abs(high[i] - close[i - 1])
                c = abs(low[i] - close[i - 1])
                m = a if a > b else b
                tr[i] = m if m > c else c
        return tr

    @njit(cache=True)
    def _atr_rma_numba(tr, length):
        n = len(tr)
        atr = np.full(n, np.nan)
        for i in range(n):
            if i < length - 1:
                atr[i] = np.nan
            elif i == length - 1:
                s = 0.0
                for j in range(length):
                    s += tr[j]
                atr[i] = s / length
            else:
                atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
        return atr

    @njit(cache=True)
    def _sma_numba(x, length):
        n = len(x)
        out = np.full(n, np.nan)
        cum = 0.0
        for i in range(n):
            cum += x[i]
            if i >= length:
                cum -= x[i - length]
            if i >= length - 1:
                out[i] = cum / length
        return out

    @njit(cache=True)
    def _vidya_numba(src, length):
        k = 1.0 / length
        n = len(src)
        pdm = np.zeros(n)
        mdm = np.zeros(n)
        pdmS = np.zeros(n)
        mdmS = np.zeros(n)
        pdiS = np.zeros(n)
        mdiS = np.zeros(n)
        iS = np.zeros(n)
        vma_ = np.zeros(n)
        for i in range(n):
            if i == 0:
                pdm[i] = 0.0
                mdm[i] = 0.0
            else:
                pdm[i] = max(src[i] - src[i - 1], 0.0)
                mdm[i] = max(src[i - 1] - src[i], 0.0)
            prev_pdmS = 0.0 if i == 0 else pdmS[i - 1]
            prev_mdmS = 0.0 if i == 0 else mdmS[i - 1]
            pdmS[i] = (1.0 - k) * prev_pdmS + k * pdm[i]
            mdmS[i] = (1.0 - k) * prev_mdmS + k * mdm[i]
            s = pdmS[i] + mdmS[i]
            if s != 0.0:
                pdi = pdmS[i] / s
                mdi = mdmS[i] / s
            else:
                pdi = 0.0
                mdi = 0.0
            prev_pdiS = 0.0 if i == 0 else pdiS[i - 1]
            prev_mdiS = 0.0 if i == 0 else mdiS[i - 1]
            pdiS[i] = (1.0 - k) * prev_pdiS + k * pdi
            mdiS[i] = (1.0 - k) * prev_mdiS + k * mdi
            d = abs(pdiS[i] - mdiS[i])
            s1 = pdiS[i] + mdiS[i]
            prev_iS = 0.0 if i == 0 else iS[i - 1]
            if s1 != 0.0:
                iS[i] = (1.0 - k) * prev_iS + k * (d / s1)
            else:
                iS[i] = (1.0 - k) * prev_iS
            start = i - length + 1
            if start < 0:
                start = 0
            hhv = iS[start]
            llv = iS[start]
            for j in range(start + 1, i + 1):
                if iS[j] > hhv:
                    hhv = iS[j]
                if iS[j] < llv:
                    llv = iS[j]
            d1 = hhv - llv
            if d1 != 0.0:
                vI = (iS[i] - llv) / d1
            else:
                vI = 0.0
            prev_vma = 0.0 if i == 0 else vma_[i - 1]
            vma_[i] = (1.0 - k * vI) * prev_vma + k * vI * src[i]
        return vma_

    @njit(cache=True)
    def _micro_supertrend_numba(hl2, close, mst_atr, mult):
        n = len(close)
        mst_up = np.full(n, np.nan)
        mst_dn = np.full(n, np.nan)
        mst_trend = np.full(n, np.nan)
        for i in range(n):
            if np.isnan(mst_atr[i]):
                continue
            up_raw = hl2[i] - mult * mst_atr[i]
            dn_raw = hl2[i] + mult * mst_atr[i]
            if i == 0 or np.isnan(mst_up[i - 1]):
                mst_up[i] = up_raw
                mst_dn[i] = dn_raw
                mst_trend[i] = 1.0
            else:
                prev_up = mst_up[i - 1]
                prev_dn = mst_dn[i - 1]
                prev_close = close[i - 1]
                prev_trend = mst_trend[i - 1]
                nz_prev_up = up_raw if np.isnan(prev_up) else prev_up
                nz_prev_dn = dn_raw if np.isnan(prev_dn) else prev_dn
                if prev_close > nz_prev_up:
                    mst_up[i] = max(up_raw, nz_prev_up)
                else:
                    mst_up[i] = up_raw
                if prev_close < nz_prev_dn:
                    mst_dn[i] = min(dn_raw, nz_prev_dn)
                else:
                    mst_dn[i] = dn_raw
                nz_prev_dn_trend = mst_dn[i] if np.isnan(prev_dn) else prev_dn
                nz_prev_up_trend = mst_up[i] if np.isnan(prev_up) else prev_up
                nz_prev_trend = 1.0 if np.isnan(prev_trend) else prev_trend
                if nz_prev_trend == -1.0 and close[i] > nz_prev_dn_trend:
                    mst_trend[i] = 1.0
                elif nz_prev_trend == 1.0 and close[i] < nz_prev_up_trend:
                    mst_trend[i] = -1.0
                else:
                    mst_trend[i] = nz_prev_trend
        return mst_up, mst_dn, mst_trend

    @njit(cache=True)
    def _run_backtest_numba(
        open_, high, low, close, atr, vma, mvma, sma, st_trend,
        syminfo_mintick, tp_mult, sl_mult, exit_yellow, initial_capital
    ):
        n = len(close)

        vma_green = np.zeros(n, dtype=np.bool_)
        vma_red = np.zeros(n, dtype=np.bool_)
        vma_yellow = np.zeros(n, dtype=np.bool_)
        for i in range(1, n):
            diff = vma[i] - vma[i - 1]
            if diff > 0.0:
                vma_green[i] = True
            elif diff < 0.0:
                vma_red[i] = True
            else:
                vma_yellow[i] = True

        micro_up = np.zeros(n, dtype=np.bool_)
        micro_down = np.zeros(n, dtype=np.bool_)
        for i in range(n):
            if np.isnan(st_trend[i]):
                continue
            vma_up = mvma[i] < close[i]
            vma_down = mvma[i] > close[i]
            if not np.isnan(sma[i]):
                ma_up = close[i] > sma[i]
                ma_down = close[i] < sma[i]
            else:
                ma_up = False
                ma_down = False
            micro_up[i] = vma_up and ma_up and (st_trend[i] == 1.0) and (not vma_down)
            micro_down[i] = vma_down and ma_down and (st_trend[i] == -1.0) and (not vma_up)

        buy_signal = np.zeros(n, dtype=np.bool_)
        sell_signal = np.zeros(n, dtype=np.bool_)
        for i in range(n):
            buy_signal[i] = vma_green[i] and micro_up[i] and (not vma_yellow[i])
            sell_signal[i] = vma_red[i] and micro_down[i] and (not vma_yellow[i])

        max_trades = n
        t_entry_idx = np.zeros(max_trades, dtype=np.int32)
        t_exit_idx = np.zeros(max_trades, dtype=np.int32)
        t_entry_price = np.zeros(max_trades, dtype=np.float64)
        t_exit_price = np.zeros(max_trades, dtype=np.float64)
        t_pnl = np.zeros(max_trades, dtype=np.float64)
        t_direction = np.zeros(max_trades, dtype=np.int8)
        t_reason = np.zeros(max_trades, dtype=np.int8)
        t_bars = np.zeros(max_trades, dtype=np.int32)

        equity_curve = np.zeros(n, dtype=np.float64)
        pos = 0
        entry_price = 0.0
        entry_bar = -1
        pending_long = False
        pending_short = False
        pending_close = False
        pending_close_reason = 0
        trade_idx = 0
        realized = initial_capital

        for i in range(n):
            bar_o = open_[i]
            bar_h = high[i]
            bar_l = low[i]
            bar_c = close[i]

            # Phase 1: fill pending orders at the open of bar i
            if pending_close:
                pnl = (bar_o - entry_price) if pos == 1 else (entry_price - bar_o)
                realized += pnl
                t_entry_idx[trade_idx] = entry_bar
                t_exit_idx[trade_idx] = i
                t_entry_price[trade_idx] = entry_price
                t_exit_price[trade_idx] = bar_o
                t_pnl[trade_idx] = pnl
                t_direction[trade_idx] = 1 if pos == 1 else -1
                t_reason[trade_idx] = pending_close_reason
                t_bars[trade_idx] = i - entry_bar
                trade_idx += 1
                pos = 0
                pending_close = False
                pending_close_reason = 0

            if pending_long:
                pos = 1
                entry_price = bar_o
                entry_bar = i
                pending_long = False
            elif pending_short:
                pos = -1
                entry_price = bar_o
                entry_bar = i
                pending_short = False

            # Phase 2: intrabar TP/SL check
            if pos == 1 and i > entry_bar:
                prev_atr = atr[i - 1] if not np.isnan(atr[i - 1]) else 0.0
                tp_ticks = round(tp_mult * prev_atr / syminfo_mintick)
                sl_ticks = round(sl_mult * prev_atr / syminfo_mintick)
                tp_price = entry_price + tp_ticks * syminfo_mintick
                sl_price = entry_price - sl_ticks * syminfo_mintick
                hit_tp = bar_h >= tp_price
                hit_sl = bar_l <= sl_price
                if hit_sl or hit_tp:
                    if hit_sl and hit_tp:
                        exit_px = bar_o if (bar_o <= sl_price or bar_o >= tp_price) else sl_price
                    elif hit_sl:
                        exit_px = bar_o if bar_o <= sl_price else sl_price
                    else:  # hit_tp
                        exit_px = bar_o if bar_o >= tp_price else tp_price
                    pnl = exit_px - entry_price
                    realized += pnl
                    t_entry_idx[trade_idx] = entry_bar
                    t_exit_idx[trade_idx] = i
                    t_entry_price[trade_idx] = entry_price
                    t_exit_price[trade_idx] = exit_px
                    t_pnl[trade_idx] = pnl
                    t_direction[trade_idx] = 1
                    t_reason[trade_idx] = 7
                    t_bars[trade_idx] = i - entry_bar
                    trade_idx += 1
                    pos = 0
            elif pos == -1 and i > entry_bar:
                prev_atr = atr[i - 1] if not np.isnan(atr[i - 1]) else 0.0
                tp_ticks = round(tp_mult * prev_atr / syminfo_mintick)
                sl_ticks = round(sl_mult * prev_atr / syminfo_mintick)
                tp_price = entry_price - tp_ticks * syminfo_mintick
                sl_price = entry_price + sl_ticks * syminfo_mintick
                hit_tp = bar_l <= tp_price
                hit_sl = bar_h >= sl_price
                if hit_sl or hit_tp:
                    if hit_sl and hit_tp:
                        exit_px = bar_o if (bar_o >= sl_price or bar_o <= tp_price) else sl_price
                    elif hit_sl:
                        exit_px = bar_o if bar_o >= sl_price else sl_price
                    else:  # hit_tp
                        exit_px = bar_o if bar_o <= tp_price else tp_price
                    pnl = entry_price - exit_px
                    realized += pnl
                    t_entry_idx[trade_idx] = entry_bar
                    t_exit_idx[trade_idx] = i
                    t_entry_price[trade_idx] = entry_price
                    t_exit_price[trade_idx] = exit_px
                    t_pnl[trade_idx] = pnl
                    t_direction[trade_idx] = -1
                    t_reason[trade_idx] = 8
                    t_bars[trade_idx] = i - entry_bar
                    trade_idx += 1
                    pos = 0

            # Phase 3: close-of-bar exits and signal order generation
            if pos == 1:
                if sell_signal[i]:
                    pending_close = True
                    pending_close_reason = 1
                    pending_short = True
                    pos = 0
                elif exit_yellow and vma_yellow[i]:
                    pending_close = True
                    pending_close_reason = 2
                elif vma_red[i]:
                    pending_close = True
                    pending_close_reason = 3
            elif pos == -1:
                if buy_signal[i]:
                    pending_close = True
                    pending_close_reason = 4
                    pending_long = True
                    pos = 0
                elif exit_yellow and vma_yellow[i]:
                    pending_close = True
                    pending_close_reason = 5
                elif vma_green[i]:
                    pending_close = True
                    pending_close_reason = 6

            if pos == 0 and not pending_close:
                if buy_signal[i] and not pending_long:
                    pending_long = True
                elif sell_signal[i] and not pending_short:
                    pending_short = True

            # Mark-to-market equity at the close of the bar
            mtm = realized
            if pos == 1:
                mtm += (bar_c - entry_price)
            elif pos == -1:
                mtm += (entry_price - bar_c)
            equity_curve[i] = mtm

        return (
            t_entry_idx[:trade_idx],
            t_exit_idx[:trade_idx],
            t_entry_price[:trade_idx],
            t_exit_price[:trade_idx],
            t_pnl[:trade_idx],
            t_direction[:trade_idx],
            t_reason[:trade_idx],
            t_bars[:trade_idx],
            equity_curve,
        )


# Pure-Python fallback implementations (used when Numba is not available).
# They mirror the Numba functions exactly.

def _true_range_python(high, low, close):
    n = len(high)
    tr = np.empty(n, dtype=np.float64)
    for i in range(n):
        if i == 0:
            tr[i] = high[i] - low[i]
        else:
            tr[i] = max(
                high[i] - low[i],
                abs(high[i] - close[i - 1]),
                abs(low[i] - close[i - 1]),
            )
    return tr


def _atr_rma_python(tr, length):
    n = len(tr)
    atr = np.full(n, np.nan)
    for i in range(n):
        if i < length - 1:
            atr[i] = np.nan
        elif i == length - 1:
            atr[i] = np.mean(tr[:length])
        else:
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return atr


def _sma_python(x, length):
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(n):
        if i >= length - 1:
            out[i] = np.mean(x[i - length + 1 : i + 1])
    return out


def _vidya_python(src, length):
    k = 1.0 / length
    n = len(src)
    pdm = np.zeros(n)
    mdm = np.zeros(n)
    pdmS = np.zeros(n)
    mdmS = np.zeros(n)
    pdiS = np.zeros(n)
    mdiS = np.zeros(n)
    iS = np.zeros(n)
    vma_ = np.zeros(n)
    for i in range(n):
        if i == 0:
            pdm[i] = 0.0
            mdm[i] = 0.0
        else:
            pdm[i] = max(src[i] - src[i - 1], 0.0)
            mdm[i] = max(src[i - 1] - src[i], 0.0)
        prev_pdmS = 0.0 if i == 0 else pdmS[i - 1]
        prev_mdmS = 0.0 if i == 0 else mdmS[i - 1]
        pdmS[i] = (1.0 - k) * prev_pdmS + k * pdm[i]
        mdmS[i] = (1.0 - k) * prev_mdmS + k * mdm[i]
        s = pdmS[i] + mdmS[i]
        if s != 0.0:
            pdi = pdmS[i] / s
            mdi = mdmS[i] / s
        else:
            pdi = 0.0
            mdi = 0.0
        prev_pdiS = 0.0 if i == 0 else pdiS[i - 1]
        prev_mdiS = 0.0 if i == 0 else mdiS[i - 1]
        pdiS[i] = (1.0 - k) * prev_pdiS + k * pdi
        mdiS[i] = (1.0 - k) * prev_mdiS + k * mdi
        d = abs(pdiS[i] - mdiS[i])
        s1 = pdiS[i] + mdiS[i]
        prev_iS = 0.0 if i == 0 else iS[i - 1]
        if s1 != 0.0:
            iS[i] = (1.0 - k) * prev_iS + k * (d / s1)
        else:
            iS[i] = (1.0 - k) * prev_iS
        start = max(0, i - length + 1)
        hhv = np.max(iS[start : i + 1])
        llv = np.min(iS[start : i + 1])
        d1 = hhv - llv
        if d1 != 0.0:
            vI = (iS[i] - llv) / d1
        else:
            vI = 0.0
        prev_vma = 0.0 if i == 0 else vma_[i - 1]
        vma_[i] = (1.0 - k * vI) * prev_vma + k * vI * src[i]
    return vma_


def _micro_supertrend_python(hl2, close, mst_atr, mult):
    n = len(close)
    mst_up = np.full(n, np.nan)
    mst_dn = np.full(n, np.nan)
    mst_trend = np.full(n, np.nan)
    for i in range(n):
        if _is_na(mst_atr[i]):
            continue
        up_raw = hl2[i] - mult * mst_atr[i]
        dn_raw = hl2[i] + mult * mst_atr[i]
        if i == 0 or _is_na(mst_up[i - 1]):
            mst_up[i] = up_raw
            mst_dn[i] = dn_raw
            mst_trend[i] = 1.0
        else:
            prev_up = mst_up[i - 1]
            prev_dn = mst_dn[i - 1]
            prev_close = close[i - 1]
            prev_trend = mst_trend[i - 1]
            nz_prev_up = _nz(prev_up, up_raw)
            nz_prev_dn = _nz(prev_dn, dn_raw)
            if prev_close > nz_prev_up:
                mst_up[i] = max(up_raw, nz_prev_up)
            else:
                mst_up[i] = up_raw
            if prev_close < nz_prev_dn:
                mst_dn[i] = min(dn_raw, nz_prev_dn)
            else:
                mst_dn[i] = dn_raw
            nz_prev_dn_for_trend = _nz(prev_dn, mst_dn[i])
            nz_prev_up_for_trend = _nz(prev_up, mst_up[i])
            nz_prev_trend = _nz(prev_trend, 1.0)
            if nz_prev_trend == -1.0 and close[i] > nz_prev_dn_for_trend:
                mst_trend[i] = 1.0
            elif nz_prev_trend == 1.0 and close[i] < nz_prev_up_for_trend:
                mst_trend[i] = -1.0
            else:
                mst_trend[i] = nz_prev_trend
    return mst_up, mst_dn, mst_trend


def _run_backtest_python(
    open_, high, low, close, atr, vma, mvma, sma, st_trend,
    syminfo_mintick, tp_mult, sl_mult, exit_yellow, initial_capital
):
    n = len(close)

    vma_green = np.zeros(n, dtype=bool)
    vma_red = np.zeros(n, dtype=bool)
    vma_yellow = np.zeros(n, dtype=bool)
    for i in range(1, n):
        diff = vma[i] - vma[i - 1]
        if diff > 0.0:
            vma_green[i] = True
        elif diff < 0.0:
            vma_red[i] = True
        else:
            vma_yellow[i] = True

    micro_up = np.zeros(n, dtype=bool)
    micro_down = np.zeros(n, dtype=bool)
    for i in range(n):
        if _is_na(st_trend[i]):
            continue
        vma_up = mvma[i] < close[i]
        vma_down = mvma[i] > close[i]
        ma_up = close[i] > sma[i] if not _is_na(sma[i]) else False
        ma_down = close[i] < sma[i] if not _is_na(sma[i]) else False
        micro_up[i] = vma_up and ma_up and (st_trend[i] == 1.0) and not vma_down
        micro_down[i] = vma_down and ma_down and (st_trend[i] == -1.0) and not vma_up

    buy_signal = vma_green & micro_up & ~vma_yellow
    sell_signal = vma_red & micro_down & ~vma_yellow

    trades = []
    equity_curve = np.zeros(n, dtype=np.float64)
    pos = 0
    entry_price = 0.0
    entry_bar = -1
    pending_long = False
    pending_short = False
    pending_close = False
    pending_close_reason = ""
    realized = initial_capital

    for i in range(n):
        bar_o = open_[i]
        bar_h = high[i]
        bar_l = low[i]
        bar_c = close[i]

        if pending_close:
            pnl = (bar_o - entry_price) if pos == 1 else (entry_price - bar_o)
            realized += pnl
            trades.append({
                "entry_bar": entry_bar,
                "exit_bar": i,
                "entry_price": entry_price,
                "exit_price": bar_o,
                "pnl": pnl,
                "direction": 1 if pos == 1 else -1,
                "reason": pending_close_reason,
                "bars": i - entry_bar,
            })
            pos = 0
            pending_close = False
            pending_close_reason = ""

        if pending_long:
            pos = 1
            entry_price = bar_o
            entry_bar = i
            pending_long = False
        elif pending_short:
            pos = -1
            entry_price = bar_o
            entry_bar = i
            pending_short = False

        if pos == 1 and i > entry_bar:
            prev_atr = atr[i - 1] if not _is_na(atr[i - 1]) else 0.0
            tp_ticks = round(tp_mult * prev_atr / syminfo_mintick)
            sl_ticks = round(sl_mult * prev_atr / syminfo_mintick)
            tp_price = entry_price + tp_ticks * syminfo_mintick
            sl_price = entry_price - sl_ticks * syminfo_mintick
            hit_tp = bar_h >= tp_price
            hit_sl = bar_l <= sl_price
            if hit_sl or hit_tp:
                if hit_sl and hit_tp:
                    exit_px = bar_o if (bar_o <= sl_price or bar_o >= tp_price) else sl_price
                elif hit_sl:
                    exit_px = bar_o if bar_o <= sl_price else sl_price
                else:
                    exit_px = bar_o if bar_o >= tp_price else tp_price
                pnl = exit_px - entry_price
                realized += pnl
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i, "entry_price": entry_price,
                    "exit_price": exit_px, "pnl": pnl, "direction": 1, "reason": "TP/SL Long", "bars": i - entry_bar,
                })
                pos = 0
        elif pos == -1 and i > entry_bar:
            prev_atr = atr[i - 1] if not _is_na(atr[i - 1]) else 0.0
            tp_ticks = round(tp_mult * prev_atr / syminfo_mintick)
            sl_ticks = round(sl_mult * prev_atr / syminfo_mintick)
            tp_price = entry_price - tp_ticks * syminfo_mintick
            sl_price = entry_price + sl_ticks * syminfo_mintick
            hit_tp = bar_l <= tp_price
            hit_sl = bar_h >= sl_price
            if hit_sl or hit_tp:
                if hit_sl and hit_tp:
                    exit_px = bar_o if (bar_o >= sl_price or bar_o <= tp_price) else sl_price
                elif hit_sl:
                    exit_px = bar_o if bar_o >= sl_price else sl_price
                else:
                    exit_px = bar_o if bar_o <= tp_price else tp_price
                pnl = entry_price - exit_px
                realized += pnl
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i, "entry_price": entry_price,
                    "exit_price": exit_px, "pnl": pnl, "direction": -1, "reason": "TP/SL Short", "bars": i - entry_bar,
                })
                pos = 0

        if pos == 1:
            if sell_signal[i]:
                pending_close = True
                pending_close_reason = "Close Long → Short Signal"
                pending_short = True
                pos = 0
            elif exit_yellow and vma_yellow[i]:
                pending_close = True
                pending_close_reason = "Exit Long - Yellow Signal"
            elif vma_red[i]:
                pending_close = True
                pending_close_reason = "Exit Long – VMA Red"
        elif pos == -1:
            if buy_signal[i]:
                pending_close = True
                pending_close_reason = "Close Short → Long Signal"
                pending_long = True
                pos = 0
            elif exit_yellow and vma_yellow[i]:
                pending_close = True
                pending_close_reason = "Exit Short - Yellow Signal"
            elif vma_green[i]:
                pending_close = True
                pending_close_reason = "Exit Short – VMA Green"

        if pos == 0 and not pending_close:
            if buy_signal[i] and not pending_long:
                pending_long = True
            elif sell_signal[i] and not pending_short:
                pending_short = True

        mtm = realized
        if pos == 1:
            mtm += (bar_c - entry_price)
        elif pos == -1:
            mtm += (entry_price - bar_c)
        equity_curve[i] = mtm

    df_trades = pd.DataFrame(trades)
    if df_trades.empty:
        df_trades = pd.DataFrame(columns=["entry_bar", "exit_bar", "entry_price", "exit_price", "pnl", "direction", "reason", "bars"])

    return df_trades, equity_curve


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
_REASON_INT_TO_STR = {
    1: "Close Long -> Short Signal",
    2: "Exit Long - Yellow Signal",
    3: "Exit Long - VMA Red",
    4: "Close Short -> Long Signal",
    5: "Exit Short - Yellow Signal",
    6: "Exit Short - VMA Green",
    7: "TP/SL Long",
    8: "TP/SL Short",
}


class _WarmupConfig:
    """Tiny config used only to warm the precompute_indicators cache."""
    atr_length = [14]
    micro_atr_length = [10]
    sma_length = [18]
    vidya_length = [7]
    micro_vidya_length = [4]
    supertrend_multiplier = [1.1]


_WARMUP_CONFIG = _WarmupConfig()


def _format_trades(
    arrays_or_df: Any,
    dt_arr: np.ndarray,
    numba: bool,
) -> pd.DataFrame:
    """Format the raw Numba/Python trade output into the original columns."""
    if numba:
        entry_idx, exit_idx, entry_price, exit_price, pnl, direction, reason, bars, equity_curve = arrays_or_df
        trades = pd.DataFrame({
            "Trade #": np.arange(1, len(entry_idx) + 1),
            "Entry DateTime": dt_arr[entry_idx],
            "Entry Price": entry_price,
            "Exit DateTime": dt_arr[exit_idx],
            "Exit Price": exit_price,
            "Direction": np.where(direction == 1, "Long", "Short"),
            "P&L": pnl,
            "Bars in Trade": bars,
            "Exit Reason": np.array([_REASON_INT_TO_STR.get(r, "") for r in reason]),
        })
    else:
        trades = arrays_or_df.reset_index(drop=True)
        trades["Trade #"] = trades.index + 1
        trades = trades[[
            "Trade #", "entry_bar", "exit_bar", "entry_price", "exit_price", "pnl", "direction", "reason", "bars"
        ]]
        trades = trades.rename(columns={
            "entry_bar": "Entry Bar", "exit_bar": "Exit Bar", "entry_price": "Entry Price",
            "exit_price": "Exit Price", "pnl": "P&L", "direction": "Direction", "reason": "Exit Reason", "bars": "Bars in Trade"
        })
        trades["Entry DateTime"] = dt_arr[trades["Entry Bar"].values]
        trades["Exit DateTime"] = dt_arr[trades["Exit Bar"].values]
        trades["Direction"] = np.where(trades["Direction"].values == 1, "Long", "Short")
        trades = trades[[
            "Trade #", "Entry DateTime", "Entry Price", "Exit DateTime", "Exit Price",
            "Direction", "P&L", "Bars in Trade", "Exit Reason"
        ]]
    return trades


def _backtest_from_arrays(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    dt_arr: np.ndarray,
    atr: np.ndarray,
    vma: np.ndarray,
    mvma: np.ndarray,
    sma: np.ndarray,
    st_trend: np.ndarray,
    params: Dict[str, Any],
    initial_capital: float,
    syminfo_mintick: float,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Run the execution engine on precomputed indicator arrays."""
    if HAS_NUMBA:
        arrays = _run_backtest_numba(
            open_, high, low, close, atr, vma, mvma, sma, st_trend,
            syminfo_mintick,
            float(params["tp_atr_multiple"]),
            float(params["sl_atr_multiple"]),
            bool(params["exit_on_yellow"]),
            float(initial_capital),
        )
        trades = _format_trades(arrays, dt_arr, numba=True)
        equity_curve = arrays[-1]
    else:
        trades, equity_curve = _run_backtest_python(
            open_, high, low, close, atr, vma, mvma, sma, st_trend,
            syminfo_mintick,
            float(params["tp_atr_multiple"]),
            float(params["sl_atr_multiple"]),
            bool(params["exit_on_yellow"]),
            float(initial_capital),
        )
        trades = _format_trades(trades, dt_arr, numba=False)
    return trades, equity_curve


def _compute_indicators(
    df: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute all parameterized indicators for a single parameter set."""
    close = df["Close"].values.astype(float)
    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    hl2 = (high + low) / 2.0

    if HAS_NUMBA:
        tr = _true_range_numba(high, low, close)
        atr = _atr_rma_numba(tr, int(params["atr_length"]))
        mst_atr = _sma_python(tr, int(params["micro_atr_length"]))
        sma = _sma_python(close, int(params["sma_length"]))
        vma = _vidya_numba(close, int(params["vidya_length"]))
        mvma = _vidya_numba(close, int(params["micro_vidya_length"]))
        st_up, st_dn, st_trend = _micro_supertrend_numba(
            hl2, close, mst_atr, float(params["supertrend_multiplier"])
        )
    else:
        tr = _true_range_python(high, low, close)
        atr = _atr_rma_python(tr, int(params["atr_length"]))
        mst_atr = _sma_python(tr, int(params["micro_atr_length"]))
        sma = _sma_python(close, int(params["sma_length"]))
        vma = _vidya_python(close, int(params["vidya_length"]))
        mvma = _vidya_python(close, int(params["micro_vidya_length"]))
        st_up, st_dn, st_trend = _micro_supertrend_python(
            hl2, close, mst_atr, float(params["supertrend_multiplier"])
        )

    return atr, vma, mvma, sma, st_trend


def _select_indicators(
    precomputed: Dict[str, Any],
    params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select the correct precomputed indicator arrays for a parameter set.

    Supertrend is not precomputed for every (micro_atr, multiplier) combination
    because that grid creates ~110 full-length arrays and exhausts RAM on the
    lower-timeframe CSVs. Instead we cache only the micro-ATR SMAs and compute
    the supertrend trend array on-demand for each trial (one array at a time).
    """
    atr = precomputed["atr"][int(params["atr_length"])]
    vma = precomputed["vma"][int(params["vidya_length"])]
    mvma = precomputed["mvma"][int(params["micro_vidya_length"])]
    sma = precomputed["sma"][int(params["sma_length"])]
    mst = precomputed["mst_atr"][int(params["micro_atr_length"])]
    mult = float(params["supertrend_multiplier"])
    if HAS_NUMBA:
        _st_up, _st_dn, st_trend = _micro_supertrend_numba(
            precomputed["hl2"], precomputed["close"], mst, mult
        )
    else:
        _st_up, _st_dn, st_trend = _micro_supertrend_python(
            precomputed["hl2"], precomputed["close"], mst, mult
        )
    return atr, vma, mvma, sma, st_trend


def precompute_indicators(
    df: pd.DataFrame,
    config: Any,
) -> Dict[str, Any]:
    """
    Precompute all indicator arrays for the parameter grids in ``config``.

    This allows each optimization trial to skip the indicator math and only run
    the bar-by-bar execution engine.
    """
    close = df["Close"].values.astype(float)
    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    hl2 = (high + low) / 2.0
    dt_arr = df["Datetime"].values

    if HAS_NUMBA:
        tr = _true_range_numba(high, low, close)
        atr_grid = {int(L): _atr_rma_numba(tr, int(L)) for L in config.atr_length}
        mst_atr_grid = {int(L): _sma_python(tr, int(L)) for L in config.micro_atr_length}
        sma_grid = {int(L): _sma_python(close, int(L)) for L in config.sma_length}
        vma_grid = {int(L): _vidya_numba(close, int(L)) for L in config.vidya_length}
        mvma_grid = {int(L): _vidya_numba(close, int(L)) for L in config.micro_vidya_length}
    else:
        tr = _true_range_python(high, low, close)
        atr_grid = {int(L): _atr_rma_python(tr, int(L)) for L in config.atr_length}
        mst_atr_grid = {int(L): _sma_python(tr, int(L)) for L in config.micro_atr_length}
        sma_grid = {int(L): _sma_python(close, int(L)) for L in config.sma_length}
        vma_grid = {int(L): _vidya_python(close, int(L)) for L in config.vidya_length}
        mvma_grid = {int(L): _vidya_python(close, int(L)) for L in config.micro_vidya_length}

    return {
        "open": df["Open"].values.astype(float),
        "high": high,
        "low": low,
        "close": close,
        "hl2": hl2,
        "dt_arr": dt_arr,
        "atr": atr_grid,
        "mst_atr": mst_atr_grid,
        "sma": sma_grid,
        "vma": vma_grid,
        "mvma": mvma_grid,
    }


def _slice_precomputed(
    precomputed: Dict[str, Any],
    start: int,
    end: int,
) -> Dict[str, Any]:
    """Return a view of the precomputed indicator arrays over [start, end)."""
    return {
        "open": precomputed["open"][start:end],
        "high": precomputed["high"][start:end],
        "low": precomputed["low"][start:end],
        "close": precomputed["close"][start:end],
        "hl2": precomputed["hl2"][start:end],
        "dt_arr": precomputed["dt_arr"][start:end],
        "atr": {k: v[start:end] for k, v in precomputed["atr"].items()},
        "mst_atr": {k: v[start:end] for k, v in precomputed["mst_atr"].items()},
        "sma": {k: v[start:end] for k, v in precomputed["sma"].items()},
        "vma": {k: v[start:end] for k, v in precomputed["vma"].items()},
        "mvma": {k: v[start:end] for k, v in precomputed["mvma"].items()},
    }


def calculate_indicators(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Compute all parameterized indicators with Pine parity."""
    atr, vma, mvma, sma, st_trend = _compute_indicators(df, params)
    out = df.copy()
    out["ATR"] = atr
    out["VMA"] = vma
    out["Micro_VMA"] = mvma
    out["SMA"] = sma
    out["ST_Trend"] = st_trend
    return out


def run_pine_backtest(
    df: pd.DataFrame,
    params: Dict[str, Any],
    initial_capital: float = 1_000_000.0,
    syminfo_mintick: float = 0.05,
    precomputed: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Run the exact Pine execution model on ``df`` with the supplied parameters.

    If ``precomputed`` is provided, the indicator arrays are reused instead of
    being recomputed, which is much faster for optimization.
    """
    if precomputed is None:
        atr, vma, mvma, sma, st_trend = _compute_indicators(df, params)
        open_ = df["Open"].values.astype(float)
        high = df["High"].values.astype(float)
        low = df["Low"].values.astype(float)
        close = df["Close"].values.astype(float)
        dt_arr = df["Datetime"].values
    else:
        atr, vma, mvma, sma, st_trend = _select_indicators(precomputed, params)
        open_ = precomputed["open"]
        high = precomputed["high"]
        low = precomputed["low"]
        close = precomputed["close"]
        dt_arr = precomputed["dt_arr"]

    return _backtest_from_arrays(
        open_, high, low, close, dt_arr,
        atr, vma, mvma, sma, st_trend,
        params, initial_capital, syminfo_mintick,
    )


def load_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a Sensex spot CSV, filter from 2023-05-10 onwards, and return sorted DataFrame."""
    df = pd.read_csv(csv_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df[df["Datetime"] >= "2023-05-10 00:00:00"].reset_index(drop=True)
    df = df.sort_values("Datetime").reset_index(drop=True)
    return df


def warm_numba(df: pd.DataFrame) -> None:
    """Trigger a small Numba compile/run to avoid cold-start penalties."""
    if not HAS_NUMBA:
        return
    tiny = df.head(300).copy()
    # Precompute once so both indicator and engine code are compiled.
    pre = precompute_indicators(tiny, _WARMUP_CONFIG)
    params = {
        "vidya_length": 7,
        "micro_vidya_length": 4,
        "atr_length": 14,
        "micro_atr_length": 10,
        "supertrend_multiplier": 1.1,
        "sma_length": 18,
        "tp_atr_multiple": 1.5,
        "sl_atr_multiple": 1.5,
        "exit_on_yellow": True,
    }
    try:
        run_pine_backtest(tiny, params, precomputed=pre)
    except Exception:
        pass
