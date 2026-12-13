"""Trade simulator.

Entry: at the OPEN of the first 1M candle whose label is >= signal_ts (the
firing entry-TF candle's close == the next candle's open time). Exits are
checked on the FINEST available data (1M) regardless of the signal timeframe.
SL/TP sequence within one 1M candle is resolved CONSERVATIVELY: STOP FIRST
when both would be hit. Also supports time-based exit (deadline = signal_ts +
max_holding_min; exit at the OPEN of the first 1M candle after the deadline,
i.e. the deadline falls inside the previous candle) and EOD exit (last 1M
candle of the day, exit at its close). Long and short are symmetric.
"""
import numpy as np
import pandas as pd

try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]


_BARS_CACHE = {}


def bars_arrays(bars):
    """(labels_i8, o, h, l, c, day_ids) extracted once per bars DataFrame —
    the astype/category extraction is expensive and reused for thousands of
    configs."""
    key = id(bars)
    if key not in _BARS_CACHE:
        _BARS_CACHE[key] = (
            bars["Datetime"].values.astype("datetime64[ns]").astype(np.int64),
            bars["Open"].to_numpy(np.float64), bars["High"].to_numpy(np.float64),
            bars["Low"].to_numpy(np.float64), bars["Close"].to_numpy(np.float64),
            bars["Datetime"].dt.date.astype(str).astype("category")
            .cat.codes.to_numpy(np.int64))
    return _BARS_CACHE[key]


EXIT_NAMES = ("TP", "SL", "TIME", "EOD", "END")


@njit(cache=True)
def _replay(labels_i8, opens, highs, lows, closes, day_ids,
            sig_labels_i8, sig_side,  # side: 1 long, -1 short
            entry_idx_hint,
            sl_pct, tp_pct, max_hold_ns, exit_eod,
            mfe_arr, mae_arr, tmfe_arr, tmae_arr):
    """Replay all signals over 1M bars. Returns (exit_reason, exit_idx,
    exit_price, ret_pct) per signal via out-params; entry at next bar open.
    ret_pct is signed price move % (before costs)."""
    n = len(sig_labels_i8)
    out_reason = np.empty(n, np.int8)
    out_idx = np.empty(n, np.int64)
    out_price = np.empty(n, np.float64)
    out_ret = np.empty(n, np.float64)
    nb = len(labels_i8)
    for s in range(n):
        st = sig_labels_i8[s]
        side = sig_side[s]
        # entry: first bar with label >= st
        j = entry_idx_hint[s]
        while j < nb and labels_i8[j] < st:
            j += 1
        if j >= nb:
            out_reason[s] = 4; out_idx[s] = j; out_price[s] = np.nan
            out_ret[s] = np.nan
            continue
        entry = opens[j]
        if side == 1:
            sl_p = entry * (1.0 - sl_pct / 100.0)
            tp_p = entry * (1.0 + tp_pct / 100.0)
        else:
            sl_p = entry * (1.0 + sl_pct / 100.0)
            tp_p = entry * (1.0 - tp_pct / 100.0)
        deadline = st + max_hold_ns
        mfe = 0.0; mae = 0.0; tmfe = -1; tmae = -1
        exit_reason = -1; exit_k = -1; exit_px = np.nan
        last_of_day = j
        k = j
        while k < nb:
            if day_ids[k] != day_ids[j]:
                break
            last_of_day = k
            h = highs[k]; l = lows[k]
            if side == 1:
                fav = (h - entry) / entry * 100.0
                adv = (l - entry) / entry * 100.0
            else:
                fav = (entry - l) / entry * 100.0
                adv = (entry - h) / entry * 100.0
            if fav > mfe:
                mfe = fav; tmfe = k - j
            if adv < mae:
                mae = adv; tmae = k - j
            # time exit: first candle OPEN after deadline (its high/low occur
            # after the deadline, so this must be checked BEFORE SL/TP)
            if labels_i8[k] >= deadline:
                exit_reason = 2; exit_k = k; exit_px = opens[k]
                break
            # conservative: stop first when both SL and TP inside one bar
            if side == 1:
                hit_sl = l <= sl_p; hit_tp = h >= tp_p
            else:
                hit_sl = h >= sl_p; hit_tp = l <= tp_p
            if hit_sl and hit_tp:
                exit_reason = 1; exit_k = k; exit_px = sl_p
                break
            if hit_sl:
                exit_reason = 1; exit_k = k; exit_px = sl_p
                break
            if hit_tp:
                exit_reason = 0; exit_k = k; exit_px = tp_p
                break
            k += 1
        if exit_reason < 0:
            if exit_eod:
                exit_reason = 3; exit_k = last_of_day
                exit_px = closes[last_of_day]
            else:
                exit_reason = 4; exit_k = last_of_day
                exit_px = closes[last_of_day]
        mfe_arr[s] = mfe; mae_arr[s] = mae
        tmfe_arr[s] = tmfe; tmae_arr[s] = tmae
        out_reason[s] = exit_reason; out_idx[s] = exit_k; out_price[s] = exit_px
        if side == 1:
            out_ret[s] = (exit_px - entry) / entry * 100.0
        else:
            out_ret[s] = (entry - exit_px) / entry * 100.0
    return out_reason, out_idx, out_price, out_ret


def simulate_trades(signals, bars1m, sl_pct, tp_pct, max_holding_min,
                    exit_eod=True, entry_idx_hint=None):
    """signals: DataFrame with signal_ts (datetime64), side ('BUY'/'SELL').
    bars1m: DataFrame sorted by Datetime with Open/High/Low/Close.
    Returns trade DataFrame (entry/exit times & prices, pnl %, MFE/MAE %,
    exit reason) with signed pnl_pct positive = profitable."""
    n = len(signals)
    labels, o, h, l, c, day_ids = bars_arrays(bars1m)
    st = signals["signal_ts"].values.astype("datetime64[ns]").astype(np.int64)
    side = np.where(signals["side"].to_numpy() == "BUY", 1, -1).astype(np.int64)
    if entry_idx_hint is None:
        entry_idx_hint = np.searchsorted(labels, st, side="left")
    mfe = np.zeros(n); mae = np.zeros(n)
    tmfe = np.full(n, -1.0); tmae = np.full(n, -1.0)
    reason, eidx, epx, ret = _replay(
        labels, o, h, l, c, day_ids, st, side, entry_idx_hint,
        float(sl_pct), float(tp_pct),
        int(max_holding_min) * 60 * 10**9, bool(exit_eod),
        mfe, mae, tmfe, tmae)
    entry_i = np.searchsorted(labels, st, side="left")
    valid = ~np.isnan(ret)
    sig = signals.reset_index(drop=True)
    tr = pd.DataFrame({
        "signal_ts": sig["signal_ts"],
        "side": sig["side"],
        "entry_time": bars1m["Datetime"].values[np.clip(entry_i, 0, len(labels) - 1)],
        "entry_price": o[np.clip(entry_i, 0, len(labels) - 1)],
        "exit_time": bars1m["Datetime"].values[np.clip(eidx, 0, len(labels) - 1)],
        "exit_price": epx,
        "exit_reason": [EXIT_NAMES[r] if r >= 0 else "SKIP" for r in reason],
        "pnl_pct": ret,
        "mfe_pct": mfe,
        "mae_pct": mae,
        "bars_to_mfe": tmfe.astype(int),
        "bars_to_mae": tmae.astype(int),
    })
    return tr[valid].reset_index(drop=True)
