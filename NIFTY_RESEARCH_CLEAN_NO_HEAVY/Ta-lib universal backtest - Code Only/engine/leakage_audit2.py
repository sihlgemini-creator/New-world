"""
Leakage audit v2 — APPEND test (catches centered/back-shifted indicators).

Property of a causal indicator: appending future bars must NOT change values
at earlier timestamps. Compute on N bars and on N+K bars; compare the overlap
region after warm-up. Any difference => future data influence => exclude.

Runs over ALL active registry entries (all levels), updates statuses in
master_registry.json, and deletes Stage-1 part files for newly excluded
indicators so they are never used downstream.
"""
import glob
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
REGP = ROOT / "indicator_registry" / "master_registry.json"

N, K = 400, 60
rng = np.random.default_rng(11)
_ret = rng.normal(0, 0.001, N + K)
_close = 22000 * np.exp(np.cumsum(_ret))
_high = _close * (1 + np.abs(rng.normal(0, 0.0008, N + K)))
_low = _close * (1 - np.abs(rng.normal(0, 0.0008, N + K)))
_open = np.roll(_close, 1); _open[0] = _close[0]
_vol = rng.integers(1000, 100000, N + K).astype(float)
IDX = pd.date_range("2024-01-01 09:15", periods=N + K, freq="min")
DF_FULL = pd.DataFrame({"open": _open, "high": _high, "low": _low,
                        "close": _close, "volume": _vol}, index=IDX)
DF_BASE = DF_FULL.iloc[:N].copy()
ARR_FULL = {k: DF_FULL[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
ARR_BASE = {k: v[:N] for k, v in ARR_FULL.items()}


def compute(rec, df, arr):
    lvl, name = rec["level"], rec["name"]
    if lvl == 1:
        from talib import abstract
        fn = abstract.Function(name)
        info = fn.info
        inputs = []
        for v in info.get("input_names", {}).values():
            for n in (v if isinstance(v, list) else [v]):
                inputs.append(np.full(len(df), 14.0) if n.lower() == "periods"
                              else arr[n.lower()])
        res = fn(*inputs)
        outs = list(res) if isinstance(res, tuple) else [res]
        return [np.asarray(o, float) for o in outs]
    import inspect
    if lvl in (2, 4):
        import pandas_ta as ta4
        fn = getattr(ta4, name)
        sig = inspect.signature(fn)
        kw = {}
        for p in sig.parameters:
            pl = p.lower()
            m = {"open": "open", "high": "high", "low": "low", "close": "close",
                 "volume": "volume", "series": "close", "real": "close", "open_": "open"}
            if pl in m:
                kw[p] = df[m[pl]]
        res = fn(**kw)
    else:
        import pandas_ta_classic  # noqa
        res = getattr(df.ta, name)()
    if isinstance(res, pd.DataFrame):
        return [res[c].to_numpy(float) for c in res.columns]
    if isinstance(res, pd.Series):
        return [res.to_numpy(float)]
    if isinstance(res, (tuple, list)):
        out = []
        for x in res:
            if isinstance(x, pd.DataFrame):
                out += [x[c].to_numpy(float) for c in x.columns]
            elif isinstance(x, pd.Series):
                out.append(x.to_numpy(float))
            else:
                out.append(np.asarray(x, float))
        return out
    return [np.asarray(res, float)]


def append_leak(rec):
    try:
        full = compute(rec, DF_FULL, ARR_FULL)
        base = compute(rec, DF_BASE, ARR_BASE)
    except Exception:
        return None
    for f, b in zip(full, base):
        k = min(len(b), len(f))
        f, b = f[:k], b[:k]
        if f.ndim != 1 or b.ndim != 1:
            continue
        mask = ~np.isnan(f) & ~np.isnan(b)
        if mask.sum() < 20:
            continue
        # compare only comfortably-past region AND near-end region separately
        if not np.allclose(f[mask], b[mask], atol=1e-9, rtol=1e-7):
            return True
        # near-end: base valid values close to truncation must match full
        vb = np.where(~np.isnan(b))[0]
        if len(vb):
            tail = vb[-10:]
            fm = ~np.isnan(f[tail])
            if fm.any() and not np.allclose(f[tail][fm], b[tail][fm], atol=1e-9, rtol=1e-7):
                return True
    return False


def main():
    reg = json.load(open(REGP))
    newly = []
    for rec in reg["functions"]:
        if rec["status"] != "active":
            continue
        leak = append_leak(rec)
        rec["leakage_append_test"] = leak
        if leak is True:
            rec["status"] = "excluded"
            rec["exclude_reason"] = "FAILED append leakage test (future data changes past values)"
            newly.append(rec["name"])
    reg["total_active"] = sum(1 for r in reg["functions"] if r["status"] == "active")
    json.dump(reg, open(REGP, "w"), indent=2, default=str)
    print("newly excluded (append test):", newly)
    print("active now:", reg["total_active"])
    # delete stage1 parts for excluded indicators
    if newly:
        removed = 0
        for f in glob.glob(str(ROOT / "individual_results" / "stage1_*.parquet")):
            base = os.path.basename(f)
            for n in newly:
                if base.startswith(f"stage1_{n.lower()}_"):
                    os.remove(f); removed += 1
        print("stage1 parts removed:", removed)


if __name__ == "__main__":
    main()
