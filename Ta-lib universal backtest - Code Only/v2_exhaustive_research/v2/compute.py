"""V2 indicator computation — fresh implementation, in-memory per-worker cache.

Differences from V1:
- MAVP uses CORRECT semantics: minperiod <= maxperiod (enforced by registry),
  and a genuinely adaptive causal periods driver: per-candle period derived
  from the trailing percentile rank of ATR% (high vol -> shorter period).
- No disk cache (drive-constrained); combination stages reuse sparse streams.
"""
import inspect
import warnings

import numpy as np
import pandas as pd
import talib
from talib import abstract

warnings.filterwarnings("ignore")

# pandas_ta / pandas_ta_classic are imported LAZILY inside compute() so that
# TA-Lib-only worker processes never pay their multi-second import cost
# (Windows spawn re-imports per worker; most indicators are Level 1).
_ta4 = None
_classic_loaded = False

from .data import load_tf

INPUT_MAP = {"open": "open", "high": "high", "low": "low", "close": "close",
             "volume": "volume", "series": "close", "real": "close",
             "open_": "open"}

# TA-Lib params that must be float (abstract layer rejects ints)
FLOAT_PARAMS = {"nbdevup", "nbdevdn", "nbdev", "fastlimit", "slowlimit",
                "acceleration", "maximum", "accelerationlong",
                "accelerationshort"}

_CACHE = {}
_CACHE_MAX = 48   # hard RAM bound: TF arrays are up to ~4 MB each; evict
                  # aggressively (resource-controlled run requirement)


def clear_cache():
    _CACHE.clear()


def _to_arrays(res):
    if res is None:
        raise ValueError("indicator returned None")
    outs = []
    for it in (list(res) if isinstance(res, (tuple, list)) else [res]):
        if isinstance(it, pd.DataFrame):
            outs.extend(it[c].to_numpy(dtype=float) for c in it.columns)
        elif isinstance(it, pd.Series):
            outs.append(it.to_numpy(dtype=float))
        else:
            outs.append(np.asarray(it, dtype=float))
    norm = []
    for o in outs:
        if o.ndim == 2 and 1 in o.shape:
            o = o.ravel()
        if o.ndim == 2 and o.shape[0] <= 6 and o.shape[1] > 6:
            norm.extend(o[i] for i in range(o.shape[0]))
        else:
            norm.append(o)
    return norm


def _norm_outs(outs):
    norm = []
    for o in outs:
        o = np.asarray(o, dtype=float)
        if o.ndim == 2:
            if 1 in o.shape:
                o = o.ravel()
            elif o.shape[0] <= 6 and o.shape[1] > 6:
                norm.extend(o[i] for i in range(o.shape[0]))
                continue
            elif o.shape[1] <= 6:
                norm.extend(o[:, i] for i in range(o.shape[1]))
                continue
        norm.append(o)
    return norm


_DRIVER_CACHE = {}


def mavp_periods_driver(tf, minp, maxp):
    """Causal adaptive period driver: high trailing-volatility rank -> shorter
    MA period. Rank computed over trailing 250 candles, min_periods=50.
    Cached per (tf, minp, maxp): rolling-rank is expensive."""
    key = (tf, minp, maxp)
    if key in _DRIVER_CACHE:
        return _DRIVER_CACHE[key]
    tdf = load_tf(tf)
    h, l, c = (tdf[k].to_numpy(np.float64) for k in ("high", "low", "close"))
    atr = talib.ATR(h, l, c, timeperiod=14)
    atrp = pd.Series(atr / c)
    rank = atrp.rolling(250, min_periods=50).apply(
        lambda w: (w[:-1] < w[-1]).mean(), raw=True).fillna(0.5).to_numpy()
    per = np.clip(np.round(maxp - (maxp - minp) * rank).astype(float),
                  minp, maxp)
    if len(_DRIVER_CACHE) > 64:
        _DRIVER_CACHE.clear()
    _DRIVER_CACHE[key] = per
    return per


def compute(name, rec, params, tf):
    """Return list of output arrays aligned to TF candles."""
    key = (name, tuple(sorted(params.items())), tf)
    if key in _CACHE:
        return _CACHE[key]
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    lvl = rec["level"]
    needs_vol = rec.get("needs_volume", False)
    tdf = load_tf(tf, needs_volume=needs_vol)

    # Custom Handlers for Volume & Orderflow Universe
    if name == "VWAP":
        h, l, c, v = (tdf[k].to_numpy(np.float64) for k in ("high", "low", "close", "volume"))
        tp = (h + l + c) / 3.0
        anchor = params.get("anchor", "session")
        stdev_mult = float(params.get("stdev", 2.0))
        n = len(c)
        vwap = np.zeros(n, np.float64)
        stdev = np.zeros(n, np.float64)
        if anchor == "session":
            dates = pd.to_datetime(tdf["datetime"]).dt.date.to_numpy()
            cur_date = None
            cum_tp_v = cum_v = cum_sq = 0.0
            for i in range(n):
                if dates[i] != cur_date:
                    cur_date = dates[i]
                    cum_tp_v = cum_v = cum_sq = 0.0
                cum_tp_v += tp[i] * v[i]
                cum_v += v[i]
                v_i = max(cum_v, 1e-6)
                vwap[i] = cum_tp_v / v_i
                cum_sq += v[i] * (tp[i] - vwap[i])**2
                stdev[i] = np.sqrt(cum_sq / v_i)
        else:
            period = int(params.get("period", 10))
            pv = pd.Series(tp * v)
            vv = pd.Series(v)
            vwap = (pv.rolling(period, min_periods=1).sum() / vv.rolling(period, min_periods=1).sum().clip(lower=1e-6)).to_numpy()
            diff_sq = vv * (pd.Series(tp) - pd.Series(vwap))**2
            stdev = np.sqrt(diff_sq.rolling(period, min_periods=1).sum() / vv.rolling(period, min_periods=1).sum().clip(lower=1e-6)).to_numpy()
        upper = vwap + stdev_mult * stdev
        lower = vwap - stdev_mult * stdev
        outs = _norm_outs([vwap, upper, lower])
        _CACHE[key] = outs
        return outs

    if name == "CMF":
        h, l, c, v = (tdf[k].to_numpy(np.float64) for k in ("high", "low", "close", "volume"))
        period = int(params.get("timeperiod", 20))
        hl_diff = np.maximum(h - l, 1e-6)
        mfm = ((c - l) - (h - c)) / hl_diff
        mfv = pd.Series(mfm * v)
        vv = pd.Series(v)
        cmf = (mfv.rolling(period, min_periods=1).sum() / vv.rolling(period, min_periods=1).sum().clip(lower=1e-6)).to_numpy()
        outs = _norm_outs([cmf])
        _CACHE[key] = outs
        return outs

    if name == "OBV":
        c, v = (tdf[k].to_numpy(np.float64) for k in ("close", "volume"))
        ema_p = int(params.get("ema_period", 21))
        obv = talib.OBV(c, v)
        obv_ema = talib.EMA(obv, timeperiod=ema_p)
        outs = _norm_outs([obv, obv_ema])
        _CACHE[key] = outs
        return outs

    if name == "VW_MACD":
        c, v = (tdf[k].to_numpy(np.float64) for k in ("close", "volume"))
        fast_p = int(params.get("fastperiod", 12))
        slow_p = int(params.get("slowperiod", 26))
        sig_p = int(params.get("signalperiod", 9))
        cv = pd.Series(c * v)
        vv = pd.Series(v)
        vw_fast = (cv.ewm(span=fast_p, adjust=False).mean() / vv.ewm(span=fast_p, adjust=False).mean().clip(lower=1e-6)).to_numpy()
        vw_slow = (cv.ewm(span=slow_p, adjust=False).mean() / vv.ewm(span=slow_p, adjust=False).mean().clip(lower=1e-6)).to_numpy()
        vw_macd = vw_fast - vw_slow
        vw_sig = pd.Series(vw_macd).ewm(span=sig_p, adjust=False).mean().to_numpy()
        vw_hist = vw_macd - vw_sig
        outs = _norm_outs([vw_macd, vw_sig, vw_hist])
        _CACHE[key] = outs
        return outs

    if name == "VWMA":
        c, v = (tdf[k].to_numpy(np.float64) for k in ("close", "volume"))
        period = int(params.get("timeperiod", 20))
        cv = pd.Series(c * v)
        vv = pd.Series(v)
        vwma = (cv.rolling(period, min_periods=1).sum() / vv.rolling(period, min_periods=1).sum().clip(lower=1e-6)).to_numpy()
        sma = talib.SMA(c, timeperiod=period)
        outs = _norm_outs([vwma, sma])
        _CACHE[key] = outs
        return outs

    if name == "VROC":
        v = tdf["volume"].to_numpy(np.float64)
        p = int(params.get("timeperiod", 14))
        sp = int(params.get("slowperiod", 40))
        v_prev = np.full_like(v, np.nan)
        v_prev[p:] = v[:-p]
        vroc = np.where(np.isnan(v_prev) | (v_prev == 0), 0.0, ((v - v_prev) / np.maximum(v_prev, 1e-6)) * 100.0)
        vsma_fast = pd.Series(v).rolling(p, min_periods=1).mean()
        vsma_slow = pd.Series(v).rolling(sp, min_periods=1).mean().clip(lower=1e-6)
        vol_osc = ((vsma_fast - vsma_slow) / vsma_slow * 100.0).to_numpy()
        outs = _norm_outs([vroc, vol_osc])
        _CACHE[key] = outs
        return outs

    if name == "EOM_FI":
        h, l, c, v = (tdf[k].to_numpy(np.float64) for k in ("high", "low", "close", "volume"))
        eom_p = int(params.get("eom_period", 14))
        fi_p = int(params.get("fi_period", 13))
        mid = (h + l) / 2.0
        mid_prev = np.full_like(mid, np.nan)
        mid_prev[1:] = mid[:-1]
        dist = mid - mid_prev
        box = (v / 10000.0) / np.maximum(h - l, 1e-6)
        eom_1 = dist / np.maximum(box, 1e-6)
        eom = pd.Series(eom_1).rolling(eom_p, min_periods=1).mean().fillna(0.0).to_numpy()
        c_prev = np.full_like(c, np.nan)
        c_prev[1:] = c[:-1]
        fi_1 = (c - c_prev) * v
        fi = pd.Series(fi_1).ewm(span=fi_p, adjust=False).mean().fillna(0.0).to_numpy()
        outs = _norm_outs([eom, fi])
        _CACHE[key] = outs
        return outs

    if name == "PVT_KVO":
        h, l, c, v = (tdf[k].to_numpy(np.float64) for k in ("high", "low", "close", "volume"))
        c_prev = np.full_like(c, np.nan)
        c_prev[1:] = c[:-1]
        pct_change = np.where(np.isnan(c_prev) | (c_prev == 0), 0.0, (c - c_prev) / c_prev)
        pvt = np.cumsum(pct_change * v)
        
        tp = (h + l + c) / 3.0
        tp_prev = np.full_like(tp, np.nan)
        tp_prev[1:] = tp[:-1]
        trend = np.where(tp > tp_prev, 1.0, -1.0)
        vf = v * np.abs(2.0 * ((h - l) / np.maximum(tp, 1e-6)) - 1.0) * trend * 100.0
        fast_p = int(params.get("fastperiod", 34))
        slow_p = int(params.get("slowperiod", 55))
        kvo = (pd.Series(vf).ewm(span=fast_p, adjust=False).mean() - pd.Series(vf).ewm(span=slow_p, adjust=False).mean()).to_numpy()
        outs = _norm_outs([pvt, kvo])
        _CACHE[key] = outs
        return outs

    if lvl == 1:
        fn = abstract.Function(name)
        if params:
            fn.parameters = {k: (float(v) if k in FLOAT_PARAMS else v)
                             for k, v in params.items()}
        info = fn.info
        inputs = []
        for v in info.get("input_names", {}).values():
            for n in (v if isinstance(v, list) else [v]):
                nl = n.lower()
                if nl == "periods":      # MAVP: adaptive causal driver (§27)
                    inputs.append(mavp_periods_driver(
                        tf, params.get("minperiod", 2),
                        params.get("maxperiod", 30)))
                else:
                    inputs.append(tdf[nl].to_numpy(dtype=float))
        res = fn(*inputs)
        outs = list(res) if isinstance(res, tuple) else [res]
        outs = [np.asarray(o, dtype=float) for o in outs]
        if len(outs) == 1 and outs[0].ndim == 2 and outs[0].shape[0] <= 6:
            outs = [outs[0][i] for i in range(outs[0].shape[0])]
    elif lvl in (2, 4):
        global _ta4
        if _ta4 is None:
            import pandas_ta as ta4
            _ta4 = ta4
        fn = getattr(_ta4, name)
        sig = inspect.signature(fn)
        kwargs = {}
        for p in sig.parameters:
            pl = p.lower()
            if pl in INPUT_MAP:
                kwargs[p] = tdf[INPUT_MAP[pl]]
            elif p == "trend":
                kwargs[p] = tdf["close"] > tdf["close"].shift(1)
            elif p in params:
                kwargs[p] = params[p]
        try:
            outs = _to_arrays(fn(**kwargs))
        except Exception as e:
            if ("DatetimeIndex" in str(e) or "index" in str(e).lower()
                    or "returned None" in str(e)):
                tdi = tdf.set_index("datetime")
                kw2 = {k: (tdi[v.name] if isinstance(v, pd.Series)
                           and v.name in tdi.columns else v)
                       for k, v in kwargs.items()}
                outs = _to_arrays(fn(**kw2))
            else:
                raise
        try:
            if outs is None or (len(outs) == 1 and outs[0] is None):
                raise ValueError("indicator returned None")
        except TypeError:
            raise ValueError("indicator returned None")
    else:
        global _classic_loaded
        if not _classic_loaded:
            import pandas_ta_classic  # noqa: F401  registers df.ta accessor
            _classic_loaded = True
        tdf2 = tdf.set_index("datetime") if "datetime" in tdf.columns else tdf
        tdf2 = tdf2[["open", "high", "low", "close", "volume"]]
        outs = _to_arrays(getattr(tdf2.ta, name)(**params))
    outs = _norm_outs(outs)
    _CACHE[key] = outs
    return outs
