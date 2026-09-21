"""
Expanded parameter grids (docs/07 §2, docs/08 §2): full axis sweeps +
deterministic stratified joint sampling. No manual cherry-picking.
"""
import json
from itertools import product

import numpy as np

# justified period universe: dense short range + coarse long tail
PERIOD_FULL = list(range(2, 31)) + [34, 38, 42, 46, 50, 60, 70, 80, 90, 100]
FAST_FULL = [2, 3, 5, 8, 12, 17, 23]
SLOW_FULL = [9, 13, 18, 21, 26, 34, 43, 55]
SIGNAL_FULL = [3, 5, 9, 14]
DEV_FULL = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
MATYPE_FULL = [0, 1, 2]

PERIOD_NAMES = {"timeperiod", "length", "period", "window", "lookback", "len",
                "roc_length", "rsi_length", "barcount", "k", "d", "smooth",
                "smooth_k", "smooth_d", "pct_k", "pct_d", "signalperiod",
                "signal", "signal_length", "drift"}
FAST_NAMES = {"fastperiod", "fast", "fast_length", "fastlen", "fast_k"}
SLOW_NAMES = {"slowperiod", "slow", "slow_length", "slowlen"}
DEV_NAMES = {"scalar", "mult", "multiplier", "factor", "std", "nbdev",
             "nbdevup", "nbdevdn"}
MATYPE_NAMES = {"matype", "mamode"}


def full_grid_for(param: str, default):
    p = param.lower()
    if p in FAST_NAMES:
        return FAST_FULL
    if p in SLOW_NAMES:
        return SLOW_FULL
    if p in ("signalperiod", "signal", "signal_length"):
        return SIGNAL_FULL
    if p in DEV_NAMES:
        return DEV_FULL
    if p in MATYPE_NAMES:
        return ["sma", "ema", "wma"] if isinstance(default, str) else MATYPE_FULL
    if p in PERIOD_NAMES:
        return PERIOD_FULL
    if isinstance(default, bool):
        return [default]
    if isinstance(default, (int, np.integer)) and default >= 2:
        return PERIOD_FULL
    if isinstance(default, float):
        return sorted({round(default * 0.5, 4), default, round(default * 2, 4)})
    return [default]


def _sane(cfg):
    f = s = None
    for k, v in cfg.items():
        if k.lower() in FAST_NAMES:
            f = v
        if k.lower() in SLOW_NAMES:
            s = v
    if f is not None and s is not None:
        try:
            return float(f) < float(s)
        except Exception:
            return True
    return True


def expanded_configs(rec: dict, cap: int = 48, seed: int = 1234):
    """Axis sweeps (complete) + seeded stratified joint sample up to cap."""
    defaults = rec.get("params") or {}
    grids = {p: full_grid_for(p, d) for p, d in defaults.items()}
    if not grids:
        return [{}], 1, 1
    keys = list(grids.keys())
    # total possible
    total = 1
    for k in keys:
        total *= len(grids[k])
    base = {k: defaults[k] for k in keys}
    combos, seen = [], set()

    def add(c):
        if not _sane(c):
            return
        t = json.dumps(c, sort_keys=True, default=str)
        if t not in seen:
            seen.add(t); combos.append(c)

    add(dict(base))
    # axis sweeps: sweep each param fully, others at default
    for k in keys:
        for v in grids[k]:
            c = dict(base); c[k] = v
            add(c)
    n_axis = len(combos)
    # stratified deterministic joint sample for the remainder
    if len(combos) < cap and len(keys) >= 2:
        rng = np.random.default_rng(seed)
        attempts = 0
        while len(combos) < cap and attempts < cap * 40:
            attempts += 1
            c = {k: grids[k][rng.integers(len(grids[k]))] for k in keys}
            add(c)
    return combos, total, n_axis
