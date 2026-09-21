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
    tdf = load_tf(tf)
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
                # tsignals needs an explicit trend series: close-to-close
                # direction, causal (docs/11 §5 indicator-specific inputs)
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
        # some indicators (vwap) warn-and-return-None instead of raising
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
