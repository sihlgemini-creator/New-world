"""V2 signal archetypes with explicit variants (docs/11 §18).

Each variant maps indicator output arrays on TF candles to (long, short)
boolean arrays evaluated at CANDLE CLOSE. Quantile thresholds from TRAIN
candles only. Variants are enumerable arch_ids, e.g.:
  cross, band, hist0, rev_q10, rev_q25, cont, slope_k2, slope_k3, slope_k5,
  persist_k2, persist_k3, vol_dir_k2, vol_dir_k4, regime_k2, regime_k4
"""
import numpy as np

VOL_LIKE = {"ATR", "NATR", "TRANGE", "STDDEV", "VAR", "atr", "natr", "trange",
            "true_range", "stdev", "var", "hvol", "pvol", "rvi", "cvi",
            "massi", "thermo", "ui", "chop"}
REGIME_LIKE = {"HT_TRENDMODE"}
BOUNDED = {"RSI", "STOCH", "STOCHF", "STOCHRSI", "WILLR", "MFI", "rsi",
           "stoch", "stochrsi", "willr", "mfi", "stc"}


def _cu(x, lv):
    p = np.roll(x, 1); p[0] = np.nan
    return (p <= lv) & (x > lv)


def _cd(x, lv):
    p = np.roll(x, 1); p[0] = np.nan
    return (p >= lv) & (x < lv)


def _q(x, q, tm):
    v = x[tm & ~np.isnan(x)]
    return float(np.quantile(v, q)) if len(v) >= 50 else np.nan


def _consec(x, k):
    """True where x has been True for k consecutive candles (inclusive)."""
    n = len(x)
    out = np.zeros(n, bool)
    run = 0
    for i in range(n):
        run = run + 1 if x[i] else 0
        if run >= k:
            out[i] = True
    return out


def archetypes_for(name, category, n_out):
    cat = (category or "").lower()
    if name in REGIME_LIKE:
        return ["regime_k2", "regime_k4"]
    if name in VOL_LIKE or "volatility" in cat:
        return ["vol_dir_k2", "vol_dir_k4"]
    if "overlap" in cat or name == "HT_TRENDLINE":
        if n_out >= 3:
            return ["band", "cross", "persist_k2"]
        return ["cross", "slope_k2", "slope_k3", "slope_k5", "persist_k2"]
    if n_out >= 3:
        return ["band", "hist0", "slope_k3"]
    if n_out == 2:
        if name in BOUNDED or "stoch" in name.lower():
            return ["cross", "rev_q25", "rev_q10", "cont"]
        return ["cross", "hist0", "slope_k3"]
    if name in BOUNDED:
        return ["rev_q25", "rev_q10", "cont", "slope_k3"]
    return ["hist0", "rev_q25", "rev_q10", "slope_k3"]


def build(outs, close, train_mask, arch):
    z = np.zeros(len(close), bool)
    if arch == "band":
        up, lo = outs[0], outs[-1]
        return _cu(close, up), _cd(close, lo)
    if arch == "cross":
        fast, slow = (outs[0], outs[1]) if len(outs) >= 2 else (close, outs[0])
        return _cu(fast, slow), _cd(fast, slow)
    if arch == "hist0":
        x = outs[2] if len(outs) >= 3 else outs[0]
        return _cu(x, 0.0), _cd(x, 0.0)
    if arch.startswith("rev_q"):
        x = outs[0]
        q = int(arch[5:]) / 100.0
        lo, hi = _q(x, q, train_mask), _q(x, 1 - q, train_mask)
        if np.isnan(lo) or np.isnan(hi):
            return z, z.copy()
        return _cu(x, lo), _cd(x, hi)
    if arch == "cont":
        x = outs[0]
        mid = _q(x, 0.5, train_mask)
        if np.isnan(mid):
            return z, z.copy()
        return _cu(x, mid), _cd(x, mid)
    if arch.startswith("slope_k"):
        k = int(arch[7:])
        x = outs[0]
        p = np.full_like(x, np.nan); p[k:] = x[:-k]
        return x > p, x < p
    if arch.startswith("persist_k"):
        # multi-bar persistence (§18): direction of 1-bar change held k bars
        k = int(arch[9:])
        x = outs[0]
        p = np.full_like(x, np.nan); p[1:] = x[:-1]
        return _consec(x > p, k), _consec(x < p, k)
    if arch.startswith("vol_dir_k"):
        k = int(arch[9:])
        x = outs[0]
        p = np.full_like(x, np.nan); p[k:] = x[:-k]
        rising = x > p
        pc = np.full_like(close, np.nan); pc[1:] = close[:-1]
        return rising & (close > pc), rising & (close < pc)
    if arch.startswith("regime_k"):
        k = int(arch[8:])
        x = outs[0]
        pc = np.full_like(close, np.nan); pc[k:] = close[:-k]
        ret = close - pc
        return (x > 0.5) & (ret > 0), (x > 0.5) & (ret < 0)
    raise ValueError(f"unknown archetype {arch}")
