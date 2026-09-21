"""
Indicator computation dispatch + disk cache.

Computes any registered indicator (Level 1 ta-lib / Level 2+4 pandas-ta /
Level 3 pandas-ta-classic) on any timeframe frame, with explicit parameters.
Results cached in feature_store/ keyed by content hash so combination stages
reuse Stage-1 computations.

NOTE on accessor conflict: pandas_ta and pandas_ta_classic both register the
`df.ta` accessor. Import order here guarantees the CLASSIC accessor is active;
pandas-ta (0.4.71) indicators are called as module-level functions instead.
"""
import hashlib
import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import talib
from talib import abstract

warnings.filterwarnings("ignore")

import pandas_ta as ta4            # module-level function calls (Level 2/4)
import pandas_ta_classic           # noqa: F401  registers df.ta = classic (Level 3)

from .common import load_tf  # noqa  (when used as package)
try:
    from .common import load_tf
except ImportError:                 # direct script execution
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine.common import load_tf

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "feature_store"
FEAT.mkdir(exist_ok=True)
DISK_CACHE = False  # disk cache disabled: full-length arrays are too large for
                    # this drive; combination stages reuse sparse signal streams

INPUT_MAP = {"open": "open", "high": "high", "low": "low", "close": "close",
             "volume": "volume", "series": "close", "real": "close",
             "open_": "open"}


def _cache_key(level, name, params, tf):
    s = json.dumps({"l": level, "n": name, "p": params, "tf": tf},
                   sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def compute_indicator(rec: dict, params: dict, tf: int):
    """Return (outputs: list[np.ndarray], tf_df) aligned to TF candles.
    Uses cache when available."""
    key = _cache_key(rec["level"], rec["name"], params, tf)
    cpath = FEAT / f"{key}.npz"
    tf_df = load_tf(tf)
    if DISK_CACHE and cpath.exists():
        z = np.load(cpath)
        return _norm_outs([z[k] for k in sorted(z.files, key=lambda x: int(x[3:]))]), tf_df

    df = tf_df.copy()
    lvl, name = rec["level"], rec["name"]
    if lvl == 1:
        fn = abstract.Function(name)
        if params:
            fn.parameters = {k: v for k, v in params.items()}
        info = fn.info
        inputs = []
        for v in info.get("input_names", {}).values():
            for n in (v if isinstance(v, list) else [v]):
                nlow = n.lower()
                if nlow == "periods":
                    inputs.append(np.full(len(df), 14.0))
                else:
                    inputs.append(df[nlow].to_numpy(dtype=float))
        res = fn(*inputs)
        outs = list(res) if isinstance(res, tuple) else [res]
        outs = [np.asarray(o, dtype=float) for o in outs]
        # normalize: talib may return a single 2D array for multi-output funcs
        if len(outs) == 1 and outs[0].ndim == 2 and outs[0].shape[0] <= 6:
            outs = [outs[0][i] for i in range(outs[0].shape[0])]
    elif lvl in (2, 4):
        fn = getattr(ta4, name)
        sig = inspect.signature(fn)
        kwargs = {}
        for p in sig.parameters:
            pl = p.lower()
            if pl in INPUT_MAP:
                kwargs[p] = df[INPUT_MAP[pl]]
            elif p in params:
                kwargs[p] = params[p]
        res = fn(**kwargs)
        outs = _to_arrays(res)
    else:  # level 3 classic via accessor
        tdf = df.set_index("datetime") if "datetime" in df.columns else df
        tdf = tdf[["open", "high", "low", "close", "volume"]]
        res = getattr(tdf.ta, name)(**params)
        outs = _to_arrays(res)
    outs = _norm_outs(outs)
    if DISK_CACHE:
        np.savez_compressed(cpath, **{f"out{i}": o for i, o in enumerate(outs)})
    return outs, tf_df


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


def _to_arrays(res):
    if res is None:
        raise ValueError("indicator returned None")
    outs = []
    items = list(res) if isinstance(res, (tuple, list)) else [res]
    for it in items:
        if isinstance(it, pd.DataFrame):
            outs.extend(it[c].to_numpy(dtype=float) for c in it.columns)
        elif isinstance(it, pd.Series):
            outs.append(it.to_numpy(dtype=float))
        else:
            outs.append(np.asarray(it, dtype=float))
    # squeeze degenerate 2D shapes like (1,N) or (N,1); split packed (k,N)
    norm = []
    for o in outs:
        if o.ndim == 2 and 1 in o.shape:
            o = o.ravel()
        if o.ndim == 2 and o.shape[0] <= 6 and o.shape[1] > 6:
            norm.extend(o[i] for i in range(o.shape[0]))
        else:
            norm.append(o)
    return norm


def load_registry(active_only=True):
    reg = json.load(open(ROOT / "indicator_registry" / "master_registry.json"))
    fns = reg["functions"]
    if active_only:
        fns = [r for r in fns if r["status"] == "active"]
    return fns


def param_configs(rec: dict, cap: int = 8):
    """Controlled config list from registry param grids (<=cap combos,
    evenly sampled across the joint grid; defaults always included)."""
    grids = rec.get("param_grid") or {}
    if not grids:
        return [{}]
    keys = list(grids.keys())
    lists = [grids[k] if isinstance(grids[k], list) else [grids[k]] for k in keys]
    from itertools import product
    combos = [dict(zip(keys, vs)) for vs in product(*lists)]
    # enforce fast<slow sanity
    def sane(c):
        f = c.get("fastperiod", c.get("fast", c.get("fast_length")))
        s = c.get("slowperiod", c.get("slow", c.get("slow_length")))
        if f is not None and s is not None:
            try:
                return float(f) < float(s)
            except Exception:
                return True
        return True
    combos = [c for c in combos if sane(c)]
    defaults = rec.get("params") or {}
    if defaults and defaults not in combos:
        combos.insert(0, {k: v for k, v in defaults.items()})
    if len(combos) <= cap:
        return combos
    idx = np.linspace(0, len(combos) - 1, cap).round().astype(int)
    picked, seen = [], set()
    for i in idx:
        t = json.dumps(combos[i], sort_keys=True, default=str)
        if t not in seen:
            picked.append(combos[i]); seen.add(t)
    return picked
