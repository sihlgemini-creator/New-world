"""
Signal archetypes — economically defensible signal constructions applied
uniformly across the indicator universe.

Each archetype maps indicator output array(s) on TF candles to
(long_signal, short_signal) boolean arrays evaluated at CANDLE CLOSE.
No future data is ever used; quantile thresholds are computed on the
TRAIN segment of the signal series only.

Archetype catalogue (screening set):
  cross       price crosses MA / fast crosses slow (multi-output)
  hist0       histogram/oscillator crosses zero (3rd output or single)
  rev         reversal: cross up through lower quantile (long) /
              cross down through upper quantile (short)
  cont        continuation: cross up through median (long) / down (short)
  slope       value rising over k bars (long) / falling (short)
  vol_dir     volatility rising + candle direction (for ATR-like outputs)
  regime_dir  trend-mode on + prior-k-bar return sign (HT_TRENDMODE-like)
"""
import numpy as np

VOL_LIKE = {"ATR", "NATR", "TRANGE", "STDDEV", "VAR", "atr", "natr", "trange",
            "true_range", "stdev", "var", "hvol", "pvol", "rvi", "cvi",
            "massi", "thermo", "ui", "chop"}
REGIME_LIKE = {"HT_TRENDMODE"}
BOUNDED_0100 = {"RSI", "STOCH", "STOCHF", "STOCHRSI", "WILLR", "MFI", "rsi",
                "stoch", "stochrsi", "willr", "mfi", "stc"}


def _cross_up(x, level):
    prev = np.roll(x, 1); prev[0] = np.nan
    return (prev <= level) & (x > level)


def _cross_dn(x, level):
    prev = np.roll(x, 1); prev[0] = np.nan
    return (prev >= level) & (x < level)


def _q(x, q, train_mask):
    v = x[train_mask & ~np.isnan(x)]
    if len(v) < 50:
        return np.nan
    return float(np.quantile(v, q))


def archetypes_for(rec: dict, n_out: int = None):
    """Decide which archetypes apply to this indicator."""
    name, cat = rec["name"], (rec.get("category") or "").lower()
    if n_out is None:
        n_out = rec.get("n_outputs") or 1
    if name in REGIME_LIKE:
        return ["regime_dir"]
    if name in VOL_LIKE or "volatility" in cat:
        return ["vol_dir"]
    if "overlap" in cat or name in ("HT_TRENDLINE",) or rec.get("is_ma"):
        if n_out >= 3:
            return ["band", "cross"]
        return ["cross", "slope"]
    if n_out >= 3:
        return ["band", "hist0", "slope"]
    if n_out == 2:
        if name in BOUNDED_0100 or "stoch" in name.lower():
            return ["cross", "rev", "cont"]
        return ["cross", "hist0", "slope"]
    # default: momentum/statistic single-output
    if name in BOUNDED_0100:
        return ["rev", "cont", "slope"]
    return ["hist0", "rev", "slope"]


def build_signals(rec, outs, close, train_mask_candles, archetype,
                  level_lo=0.25, level_hi=0.75, slope_k=3):
    """Return (long_sig, short_sig) bool arrays over TF candles."""
    nan = np.full(len(close), np.nan)
    if archetype == "band":
        # 3-output bands (upper, middle, lower): breakout beyond band
        up, mid, lo = outs[0], outs[1] if len(outs) > 1 else outs[0], outs[-1]
        return _cross_up(close, up), _cross_dn(close, lo)
    if archetype == "cross":
        if len(outs) >= 2:
            fast, slow = outs[0], outs[1]
        else:
            fast, slow = close, outs[0]
        return _cross_up(fast, slow), _cross_dn(fast, slow)
    if archetype == "hist0":
        x = outs[2] if len(outs) >= 3 else outs[0]
        return _cross_up(x, 0.0), _cross_dn(x, 0.0)
    if archetype == "rev":
        x = outs[0]
        lo = _q(x, level_lo, train_mask_candles)
        hi = _q(x, level_hi, train_mask_candles)
        if np.isnan(lo) or np.isnan(hi):
            z = np.zeros(len(close), bool)
            return z, z.copy()
        return _cross_up(x, lo), _cross_dn(x, hi)
    if archetype == "cont":
        x = outs[0]
        mid = _q(x, 0.5, train_mask_candles)
        if np.isnan(mid):
            z = np.zeros(len(close), bool)
            return z, z.copy()
        return _cross_up(x, mid), _cross_dn(x, mid)
    if archetype == "slope":
        x = outs[0]
        prev = np.full_like(x, np.nan); prev[slope_k:] = x[:-slope_k]
        return x > prev, x < prev
    if archetype == "vol_dir":
        x = outs[0]
        prev = np.full_like(x, np.nan); prev[slope_k:] = x[:-slope_k]
        rising = x > prev
        # candle direction proxy from TF close
        pc = np.full_like(close, np.nan); pc[1:] = close[:-1]
        up = close > pc
        dn = close < pc
        return rising & up, rising & dn
    if archetype == "regime_dir":
        x = outs[0]
        trend_on = x > 0.5
        pc = np.full_like(close, np.nan); pc[slope_k:] = close[:-slope_k]
        ret = close - pc
        return trend_on & (ret > 0), trend_on & (ret < 0)
    raise ValueError(f"unknown archetype {archetype}")
