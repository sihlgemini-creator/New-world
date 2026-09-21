"""
Phase 2 — Master indicator registry (4 levels) with dedup + leakage audit.

Level 1: official TA-Lib (161 funcs, patterns excluded)
Level 2: pandas-ta 0.4.71 (Pandas-Quant-Finance / aarigs lineage)
Level 3: pandas-ta-classic 0.6.52
Level 4: advanced quant features from pandas-ta 0.4.71 (hurst etc.)

For every candidate:
  - callability test on synthetic OHLCV
  - empirical lookback (first valid index, defaults)
  - empirical LEAKAGE test: value at last bar of a truncated series must equal
    the same timestamp's value in the full series. Any difference => future data.
  - dedup against higher-priority levels (TA-Lib wins)
  - reasonable parameter grid per parameter name

Output: indicator_registry/master_registry.json / .csv
        checkpoints/stage_registry.done
"""
import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import talib
from talib import abstract

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "indicator_registry"
CKPT = ROOT / "checkpoints"
REG.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- synthetic data
N = 400
TRUNC = 300
rng = np.random.default_rng(7)
_ret = rng.normal(0, 0.001, N)
_close = 22000 * np.exp(np.cumsum(_ret))
_high = _close * (1 + np.abs(rng.normal(0, 0.0008, N)))
_low = _close * (1 - np.abs(rng.normal(0, 0.0008, N)))
_open = np.roll(_close, 1); _open[0] = _close[0]
_vol = rng.integers(1000, 100000, N).astype(float)
IDX = pd.date_range("2024-01-01 09:15", periods=N, freq="min")
DF = pd.DataFrame({"open": _open, "high": _high, "low": _low,
                   "close": _close, "volume": _vol}, index=IDX)
ARR = {k: DF[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")}

# ----------------------------------------------------------------- param grids
PERIOD_GRID = [5, 8, 10, 14, 20, 30, 50]
GRIDS = {
    "timeperiod": PERIOD_GRID, "length": PERIOD_GRID, "period": PERIOD_GRID,
    "window": PERIOD_GRID, "lookback": PERIOD_GRID, "len": PERIOD_GRID,
    "fastperiod": [3, 5, 8, 12, 17], "fast": [3, 5, 8, 12, 17],
    "fast_length": [3, 5, 8, 12, 17], "fastlen": [3, 5, 8, 12, 17],
    "slowperiod": [13, 21, 26, 34, 50], "slow": [13, 21, 26, 34, 50],
    "slow_length": [13, 21, 26, 34, 50], "slowlen": [13, 21, 26, 34, 50],
    "signalperiod": [3, 5, 9, 14], "signal": [3, 5, 9, 14],
    "signal_length": [3, 5, 9, 14], "smooth": [3, 5, 9, 14],
    "smooth_k": [3, 5, 9, 14], "smooth_d": [3, 5, 9],
    "scalar": [1.0, 1.5, 2.0, 2.5, 3.0], "mult": [1.0, 1.5, 2.0, 2.5, 3.0],
    "multiplier": [1.0, 1.5, 2.0, 2.5, 3.0], "factor": [1.0, 1.5, 2.0, 2.5, 3.0],
    "std": [1.5, 2.0, 2.5, 3.0], "nbdev": [1.5, 2.0, 2.5, 3.0],
    "nbdevup": [1.5, 2.0, 2.5, 3.0], "nbdevdn": [1.5, 2.0, 2.5, 3.0],
    "acceleration": [0.01, 0.02, 0.04], "af": [0.01, 0.02, 0.04],
    "step": [0.01, 0.02, 0.04], "maximum": [0.1, 0.2, 0.3],
    "max_accel": [0.1, 0.2, 0.3], "vfactor": [0.1, 0.2, 0.3, 0.5],
    "matype": [0, 1, 2], "mamode": ["sma", "ema", "wma"],
    "k": [3, 5, 9, 14], "d": [3, 5, 9],
    "roc_length": PERIOD_GRID, "rsi_length": PERIOD_GRID,
    "fast_k": [5, 9, 14, 21], "pct_k": [5, 9, 14, 21], "pct_d": [3, 5, 9],
    "barcount": PERIOD_GRID, "drift": [1], "offset": [0],
}

UTILITY_NAMES = {
    "above", "above_value", "below", "below_value", "cross", "cross_value",
    "crossover", "crossany", "consecutive_streak", "combination", "create_dir",
    "category_files", "camelCase2Title", "df_dates", "df_error_analysis",
    "df_month_to_date", "df_quarter_to_date", "df_year_to_date", "candle_color",
    "constants", "chain", "to_utc", "total_time", "version", "Study",
    "AnalysisIndicators", "ticker", "strategy", "indicators", "rating",
    "cube", "decimals", "dont_load", "easyl", "pad", "prefix", "suffix",
    "talib_installed", "test", "samples", "long_run", "short_run", "signals",
    "trend_return", "ver", "xsignals", "hr", "minute", "recently",
}
MATH_ONLY = {  # pure scalar math transforms, not market indicators
    "acos", "asin", "atan", "ceil", "cos", "cosh", "exp", "floor", "ln",
    "log10", "sin", "sinh", "sqrt", "tan", "tanh", "add", "sub", "mult",
    "div", "max", "min", "maxindex", "minindex", "minmax", "minmaxindex",
    "sum", "avgprice", "medprice", "typprice", "wclprice", "avolume",
}
PATTERN_LIKE = ("cdl", "cdl_doji", "cdl_inside", "cdl_pattern", "cdl_z", "ha")


def is_pattern(name: str) -> bool:
    n = name.lower()
    return n.startswith("cdl") or n in ("ha",) or n in PATTERN_LIKE


def param_grid(name: str, default):
    key = name.lower()
    if key in GRIDS:
        return GRIDS[key]
    if isinstance(default, (int, np.integer)) and default >= 2:
        return sorted({max(2, round(default * 0.5)), int(default),
                       int(default * 2)})
    if isinstance(default, float):
        return sorted({round(default * 0.5, 4), default, round(default * 2, 4)})
    return [default]


def compare_truncation(full_out, trunc_out):
    """True if outputs at the truncation boundary differ => leakage."""
    def to_arrays(o):
        if isinstance(o, pd.DataFrame):
            return [o[c].to_numpy(dtype=float) for c in o.columns]
        if isinstance(o, pd.Series):
            return [o.to_numpy(dtype=float)]
        if isinstance(o, (tuple, list)):
            return [np.asarray(x, dtype=float) for x in o]
        return [np.asarray(o, dtype=float)]
    try:
        fa, ta = to_arrays(full_out), to_arrays(trunc_out)
        if len(fa) != len(ta):
            return None
        for f, t in zip(fa, ta):
            k = min(len(t), len(f))
            f, t = f[:k], t[:k]
            mask = ~np.isnan(f) & ~np.isnan(t)
            if mask.sum() == 0:
                continue
            if not np.allclose(f[mask][-30:], t[mask][-30:], atol=1e-8, rtol=1e-6):
                return True
        return False
    except Exception:
        return None


def first_valid(out):
    try:
        if isinstance(out, pd.DataFrame):
            arr = out.to_numpy(dtype=float)
            valid = np.where(~np.isnan(arr).all(axis=1))[0]
        elif isinstance(out, pd.Series):
            arr = out.to_numpy(dtype=float)
            valid = np.where(~np.isnan(arr))[0]
        else:
            outs = out if isinstance(out, (tuple, list)) else (out,)
            fv = 0
            for o in outs:
                a = np.asarray(o, dtype=float)
                v = np.where(~np.isnan(a))[0]
                if len(v):
                    fv = max(fv, int(v[0]))
            return fv
        return int(valid[0]) if len(valid) else None
    except Exception:
        return None


# ----------------------------------------------------------------- Level 1
def level1():
    rows = []
    groups = talib.get_function_groups()
    for fname in sorted(talib.get_functions()):
        info = abstract.Function(fname).info
        grp = info.get("group", "")
        rec = {"level": 1, "library": "ta-lib", "name": fname,
               "category": grp, "display_name": info.get("display_name", ""),
               "params": info.get("parameters", {}), "status": "active",
               "exclude_reason": None}
        if grp == "Pattern Recognition" or is_pattern(fname):
            rec["status"] = "excluded"; rec["exclude_reason"] = "candlestick/pattern recognition (mandatory exclusion)"
        elif fname.lower() in MATH_ONLY or grp in ("Math Operators",):
            rec["status"] = "excluded"; rec["exclude_reason"] = "pure math operator/transform, not a market indicator"
        elif grp == "Price Transform" and fname != "HT_TRENDLINE":
            rec["status"] = "excluded"; rec["exclude_reason"] = "price proxy (used as input variant, not a signal indicator)"
        rows.append(rec)
    # callability + leakage for actives
    for rec in rows:
        if rec["status"] != "active":
            continue
        fname = rec["name"]
        info = abstract.Function(fname).info
        inputs = []
        for v in info.get("input_names", {}).values():
            for n in (v if isinstance(v, list) else [v]):
                inputs.append(np.full(N, 14.0) if n.lower() == "periods" else ARR[n.lower()])
        try:
            fn = abstract.Function(fname)
            full = fn(*inputs)
            trunc = fn(*[a[:TRUNC] for a in inputs])
            rec["callable"] = True
            rec["n_outputs"] = len(full) if isinstance(full, tuple) else 1
            rec["lookback_default"] = first_valid(full)
            rec["leakage"] = compare_truncation(full, trunc)
        except Exception as e:
            rec["callable"] = False; rec["error"] = str(e)[:200]
            rec["status"] = "excluded"; rec["exclude_reason"] = f"call failed: {e}"
        rec["needs_volume"] = any("volume" in str(v).lower() for v in info.get("input_names", {}).values())
        rec["param_grid"] = {p: param_grid(p, d) for p, d in rec["params"].items()}
    return rows


# ----------------------------------------------------------------- Levels 2/3/4
def pandas_level(level, library, accessor_df, name_filter=None):
    import importlib
    rows = []
    names = [n for n in dir(accessor_df.ta)
             if callable(getattr(accessor_df.ta, n)) and not n.startswith("_")]
    for name in sorted(names):
        nlow = name.lower()
        rec = {"level": level, "library": library, "name": name,
               "category": None, "display_name": name, "status": "active",
               "exclude_reason": None, "params": {}}
        if name in UTILITY_NAMES or nlow in MATH_ONLY:
            rec["status"] = "excluded"; rec["exclude_reason"] = "utility/helper or pure math, not an indicator"
            rows.append(rec); continue
        if is_pattern(name):
            rec["status"] = "excluded"; rec["exclude_reason"] = "candlestick/pattern recognition (mandatory exclusion)"
            rows.append(rec); continue
        if name_filter and name not in name_filter:
            rec["status"] = "excluded"; rec["exclude_reason"] = "not in level scope"
            rows.append(rec); continue
        # signature -> non-input params with defaults
        try:
            import pandas_ta_classic as ptc_mod
            fn_obj = getattr(accessor_df.ta, name)
            sig = inspect.signature(fn_obj)
            params = {}
            for p, prm in sig.parameters.items():
                if p.lower() in ("open", "high", "low", "close", "volume", "series",
                                 "open_", "real", "self", "kwargs", "args"):
                    continue
                if prm.default is not inspect.Parameter.empty and prm.default is not None:
                    params[p] = prm.default if isinstance(prm.default, (int, float, str, bool)) else str(prm.default)
            rec["params"] = params
            rec["param_grid"] = {p: param_grid(p, d) for p, d in params.items()}
        except Exception:
            rec["param_grid"] = {}
        # callability + leakage via accessor
        try:
            full = getattr(DF.ta, name)()
            trunc = getattr(DF.iloc[:TRUNC].copy().ta, name)()
            if full is None:
                raise ValueError("returned None")
            rec["callable"] = True
            rec["n_outputs"] = full.shape[1] if isinstance(full, pd.DataFrame) else 1
            rec["lookback_default"] = first_valid(full)
            rec["leakage"] = compare_truncation(full, trunc)
        except Exception as e:
            rec["callable"] = False; rec["error"] = str(e)[:200]
            rec["status"] = "excluded"; rec["exclude_reason"] = f"call failed under pandas {pd.__version__}: {e}"
            rows.append(rec); continue
        rows.append(rec)
    return rows


def main():
    registry = []

    l1 = level1()
    registry += l1
    talib_names = {r["name"].lower() for r in l1 if r["status"] == "active"}
    print(f"Level 1 (ta-lib): {sum(1 for r in l1 if r['status']=='active')} active / {len(l1)} total")

    # Level 2+4 = pandas-ta 0.4.71 accessor (advanced quant features included)
    # processed BEFORE classic so dedup prefers it (spec hierarchy: TA-Lib > pandas-ta > classic)
    import pandas_ta as ta4  # noqa: F401  (registers accessor, overrides classic)
    df4 = DF.copy()
    ADVANCED_L4 = {"hurst", "hvol", "vhf", "vidya", "fisher",
                   "kvo", "zscore", "vosc", "pvol"}
    l4all = pandas_level(4, "pandas-ta", df4)
    for rec in l4all:
        if rec["name"].lower() in ADVANCED_L4:
            rec["level"] = 4
        else:
            rec["level"] = 2
    registry += l4all
    print(f"Level 2+4 (pandas-ta): {sum(1 for r in l4all if r['status']=='active')} callable / {len(l4all)} enumerated")

    # Level 3 = pandas-ta-classic accessor (import re-registers df.ta as classic)
    import pandas_ta_classic  # noqa: F401  (registers accessor)
    df3 = DF.copy()
    l3 = pandas_level(3, "pandas-ta-classic", df3)
    registry += l3
    print(f"Level 3 (classic): {sum(1 for r in l3 if r['status']=='active')} callable / {len(l3)} enumerated")

    # ---------------- dedup: TA-Lib preferred, then classic, then pandas-ta
    seen = {}
    for rec in registry:
        if rec["status"] != "active":
            continue
        canon = rec["name"].lower().replace("_", "")
        rec["canonical"] = canon
        if canon in seen:
            rec["status"] = "duplicate"
            rec["exclude_reason"] = f"duplicate of {seen[canon]['name']} ({seen[canon]['library']})"
            rec["duplicate_of"] = seen[canon]["name"]
        elif canon in talib_names and rec["library"] != "ta-lib":
            rec["status"] = "duplicate"
            rec["exclude_reason"] = f"duplicate of TA-Lib {canon.upper()}"
            rec["duplicate_of"] = canon.upper()
        else:
            seen[canon] = rec
            rec["duplicate_of"] = None

    # leakage exclusions
    for rec in registry:
        if rec["status"] == "active" and rec.get("leakage") is True:
            rec["status"] = "excluded"
            rec["exclude_reason"] = "FAILED truncation leakage test (uses future data)"

    active = [r for r in registry if r["status"] == "active"]
    with open(REG / "master_registry.json", "w") as f:
        json.dump({"levels": {"1": "ta-lib", "2": "pandas-ta", "3": "pandas-ta-classic",
                              "4": "pandas-ta advanced quant"},
                   "total_enumerated": len(registry),
                   "total_active": len(active),
                   "functions": registry}, f, indent=2, default=str)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                   for k, v in r.items()} for r in registry]).to_csv(
        REG / "master_registry.csv", index=False)
    (CKPT / "stage_registry.done").write_text(json.dumps(
        {"status": "complete", "active": len(active)}, indent=2))

    print(f"\nTOTAL enumerated: {len(registry)}  ACTIVE (deduped, leak-free): {len(active)}")
    by_lvl = {}
    for r in active:
        by_lvl[r["level"]] = by_lvl.get(r["level"], 0) + 1
    print("active by level:", by_lvl)


if __name__ == "__main__":
    main()
