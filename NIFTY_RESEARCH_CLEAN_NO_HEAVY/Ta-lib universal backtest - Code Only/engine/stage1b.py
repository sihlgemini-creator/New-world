"""
Stage 1b — expanded-grid individual research over the full active universe.

Differences vs stage1.py:
- parameter configs from engine.grids.expanded_configs (full axis sweeps +
  deterministic stratified joint sample, cap 48)
- sparse entry streams saved to signal_store/{key}.npz for reuse by
  combination stages (entry_idx, entry_dir, sl_pts per tf/archetype)
- coverage fields logged: total_possible_configs, axis_configs

Resumable per (indicator, config). Multiprocessing.
Usage: python -m engine.stage1b --start 0 --end 60 --workers 12
"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import (ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
                           load_1m, load_tf, tf_entry_map)
from engine.compute import compute_indicator, load_registry
from engine.grids import expanded_configs
from engine.metrics import metrics, screen_score
from engine.signals import archetypes_for, build_signals
from engine.sim import simulate_intraday

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "individual_results"
SIG = ROOT / "signal_store"
OUT.mkdir(exist_ok=True)
SIG.mkdir(exist_ok=True)

TIMEFRAMES = list(range(1, 21))
SL_FLOOR, SL_CAP, ATR_MULT = 8.0, 150.0, 1.5
SAVE_MIN_TRADES = 50   # sparse streams saved when a config trades >= 50 (train)

_atr_cache = {}


def _atr_points(tf):
    import talib
    if tf not in _atr_cache:
        df = load_tf(tf)
        _atr_cache[tf] = talib.ATR(df["high"].to_numpy(float),
                                   df["low"].to_numpy(float),
                                   df["close"].to_numpy(float), timeperiod=14)
    return _atr_cache[tf]


def sig_key(rec, params, tf, arch):
    s = json.dumps({"l": rec["level"], "n": rec["name"], "p": params,
                    "tf": tf, "a": arch}, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def part_path(rec, params):
    key = hashlib.sha1(json.dumps({"n": rec["name"], "l": rec["level"],
                                   "p": params}, sort_keys=True, default=str
                                  ).encode()).hexdigest()[:12]
    return OUT / f"s1b_{rec.get('canonical', rec['name'])}_{key}.parquet"


def run_config(task):
    rec, params = task
    stem = part_path(rec, params).stem
    rows = []
    d1m = load_1m()
    o, h, l, c = d1m["o"], d1m["h"], d1m["l"], d1m["c"]
    minute, day_id, bar_split = d1m["minute"], d1m["day_id"], d1m["split_of_bar"]
    sig_arrays = {}
    for tf in TIMEFRAMES:
        try:
            outs, tf_df = compute_indicator(rec, params, tf)
        except Exception as e:
            rows.append({"name": rec["name"], "level": rec["level"],
                         "library": rec["library"],
                         "params": json.dumps(params, default=str),
                         "tf": tf, "archetype": None, "error": str(e)[:150],
                         "trades": 0})
            continue
        close_tf = tf_df["close"].to_numpy(float)
        entry_bars = tf_entry_map(tf)
        valid = entry_bars >= 0
        train_mask_c = np.zeros(len(tf_df), bool)
        train_mask_c[valid] = bar_split[entry_bars[valid]] == 0
        atr = _atr_points(tf)
        for arch in archetypes_for(rec, n_out=len(outs)):
            try:
                ls, ss = build_signals(rec, outs, close_tf, train_mask_c, arch)
            except Exception:
                continue
            sig = np.zeros(len(tf_df), np.int8)
            sig[ls] = 1
            sig[ss] = -1
            sel = valid & (sig != 0)
            if sel.sum() < 30:
                continue
            e_idx = entry_bars[sel]
            e_dir = sig[sel]
            a = atr[sel]
            sl = np.clip(ATR_MULT * a, SL_FLOOR, SL_CAP)
            sl = np.where(np.isnan(sl), 20.0, sl)
            order = np.argsort(e_idx, kind="stable")
            e_idx, e_dir, sl = e_idx[order], e_dir[order], sl[order]
            recs = simulate_intraday(
                o, h, l, c, minute, day_id, bar_split,
                e_idx.astype(np.int64), e_dir.astype(np.int8),
                sl.astype(np.float64), sl.copy(),
                ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN, 0)
            m = metrics(recs)
            m.update({
                "name": rec["name"], "level": rec["level"],
                "library": rec["library"], "category": rec.get("category"),
                "canonical": rec.get("canonical"),
                "params": json.dumps(params, default=str),
                "tf": tf, "archetype": arch,
                "needs_volume": bool(rec.get("needs_volume")),
                "sig_key": sig_key(rec, params, tf, arch),
                "score": screen_score(m),
            })
            rows.append(m)
            # NOTE: sparse entry streams are NOT stored here (disk budget).
            # Streams for advancing cells are regenerated on demand by the
            # Stage-2 preparation step from recomputed indicator outputs.
    if not rows:
        rows = [{"name": rec["name"], "level": rec["level"],
                 "library": rec["library"], "params": json.dumps(params, default=str),
                 "tf": -1, "archetype": None, "trades": 0, "part_stem": stem,
                 "note": "no valid configs"}]
    for r in rows:
        r["part_stem"] = stem
    return rows


def warmup_numba():
    d1m = load_1m()
    ei = np.array([10, 50, 100], dtype=np.int64)
    ed = np.array([1, -1, 1], dtype=np.int8)
    sl = np.array([20.0, 20.0, 20.0])
    simulate_intraday(d1m["o"], d1m["h"], d1m["l"], d1m["c"], d1m["minute"],
                      d1m["day_id"], d1m["split_of_bar"], ei, ed, sl, sl.copy(),
                      ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    registry = load_registry(active_only=True)[args.start:args.end]
    tasks, coverage = [], []
    for rec in registry:
        combos, total, n_axis = expanded_configs(rec, cap=48)
        coverage.append({"name": rec["name"], "library": rec["library"],
                         "total_possible": total, "axis_configs": n_axis,
                         "evaluated": len(combos)})
        for params in combos:
            if not part_path(rec, params).exists():
                tasks.append((rec, params))
    cov_path = ROOT / "reports" / "stage1_coverage.csv"
    pd.DataFrame(coverage).to_csv(cov_path, index=False)
    print(f"Stage1b: {len(registry)} indicators, {len(tasks)} pending configs "
          f"(coverage -> {cov_path.name})")
    if not tasks:
        return
    warmup_numba()
    t0 = time.time()
    done = 0
    with Pool(args.workers) as pool:
        for rows in pool.imap_unordered(run_config, tasks, chunksize=1):
            stem = rows[0]["part_stem"]
            pd.DataFrame(rows).to_parquet(OUT / f"{stem}.parquet", index=False)
            done += 1
            if done % 25 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} ({el:.0f}s, eta "
                      f"{el/done*(len(tasks)-done):.0f}s)", flush=True)
    print(f"Stage1b chunk done: {done} configs in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
