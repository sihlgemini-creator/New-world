"""Per-signal forward-movement analysis on the finest (1M) data.

For every signal: forward returns at fixed horizons (first 1M candle with
label >= signal_ts + h), the EOD close return, running MFE/MAE % with
time-to-MFE/MAE (in minutes), and threshold-hit statistics (did price move
+/-x% within the horizon set). Directional accuracy per horizon = fraction of
signals whose sign matches the traded side.
"""
import numpy as np
import pandas as pd

from .trade_simulator import _replay, bars_arrays


def forward_movement(signals, bars1m, horizons_min, thresholds_pct,
                     max_horizon_min=None):
    n = len(signals)
    labels, o, h, l, c, day_ids = bars_arrays(bars1m)
    st = signals["signal_ts"].values.astype("datetime64[ns]").astype(np.int64)
    side = np.where(signals["side"].to_numpy() == "BUY", 1, -1).astype(np.int64)
    entry_i = np.searchsorted(labels, st, side="left")

    if max_horizon_min is None:
        max_horizon_min = max(horizons_min) if horizons_min else 120
    # reuse the replay core with no SL/TP and time exit at max horizon
    mfe = np.empty(n); mae = np.empty(n); tmfe = np.empty(n); tmae = np.empty(n)
    reason, eidx, epx, ret = _replay(
        labels, o, h, l, c, day_ids, st, side, entry_i.copy(),
        1e9, 1e9, int(max_horizon_min) * 60 * 10**9, True,
        mfe, mae, tmfe, tmae)

    out = {
        "signal_ts": signals["signal_ts"].values,
        "side": signals["side"].values,
        "entry_price": o[np.clip(entry_i, 0, len(labels) - 1)],
        "mfe_pct": mfe, "mae_pct": mae,
        "time_to_mfe_min": tmfe, "time_to_mae_min": tmae,
        "eod_ret_pct": ret,
    }
    for hh in horizons_min:
        tgt = st + hh * 60 * 10**9
        hi = np.searchsorted(labels, tgt, side="left")
        hi = np.clip(hi, 0, len(labels) - 1)
        px = c[hi]
        same_day = day_ids[hi] == day_ids[np.clip(entry_i, 0, len(labels) - 1)]
        fwd = np.where(side == 1,
                       (px - out["entry_price"]) / out["entry_price"] * 100.0,
                       (out["entry_price"] - px) / out["entry_price"] * 100.0)
        out[f"fwd_{hh}m_pct"] = np.where(same_day, fwd, np.nan)
    for th in thresholds_pct:
        out[f"hit_plus_{th}pct"] = mfe >= th
        out[f"hit_minus_{th}pct"] = mae <= -th
    return pd.DataFrame(out)


def directional_accuracy(fm_df, horizons_min):
    """Fraction of signals with positive forward return per horizon (+ EOD)."""
    rows = []
    for col in [f"fwd_{h}m_pct" for h in horizons_min] + ["eod_ret_pct"]:
        v = fm_df[col].dropna()
        rows.append({
            "horizon": col,
            "n": len(v),
            "directional_accuracy": float((v > 0).mean()) if len(v) else np.nan,
            "mean_fwd_ret_pct": float(v.mean()) if len(v) else np.nan,
            "median_fwd_ret_pct": float(v.median()) if len(v) else np.nan,
        })
    return pd.DataFrame(rows)
