"""
Stage 1 — individual indicator screening across the full active registry.

For every active indicator x param config (<=8) x timeframe (1..20m) x
signal archetype (<=3): generate long/short signals on TRAIN only, simulate
on 1m data with screening exits (SL=TP=1.5xATR14(signal TF), floored/capped),
square-off before 15:20, one position at a time.

Resumable: one parquet part per (indicator, param config). Existing parts are
skipped. Multiprocessing across tasks.

Usage: python -m engine.stage1 --start 0 --end 60 --workers 10
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import (ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
                           load_1m, load_tf, tf_close_to_1m_index)
from engine.compute import compute_indicator, load_registry, param_configs
from engine.metrics import metrics, screen_score
from engine.signals import archetypes_for, build_signals
from engine.sim import simulate_intraday

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "individual_results"
OUT.mkdir(exist_ok=True)

TIMEFRAMES = list(range(1, 21))
SL_FLOOR, SL_CAP, ATR_MULT = 8.0, 150.0, 1.5

_atr_cache = {}


def _atr_points(tf):
    import talib
    if tf not in _atr_cache:
        df = load_tf(tf)
        _atr_cache[tf] = talib.ATR(df["high"].to_numpy(float),
                                   df["low"].to_numpy(float),
                                   df["close"].to_numpy(float),
                                   timeperiod=14)
    return _atr_cache[tf]


def run_config(task):
    """One task = (registry record, one param config) across ALL timeframes
    and archetypes. Returns list of result rows."""
    rec, params = task
    rows = []
    d1m = load_1m()
    o, h, l, c = d1m["o"], d1m["h"], d1m["l"], d1m["c"]
    minute, day_id, bar_split = d1m["minute"], d1m["day_id"], d1m["split_of_bar"]
    archs = archetypes_for(rec)
    close_tf = None
    for tf in TIMEFRAMES:
        try:
            outs, tf_df = compute_indicator(rec, params, tf)
        except Exception as e:
            rows.append({"name": rec["name"], "level": rec["level"],
                         "library": rec["library"], "params": json.dumps(params, default=str),
                         "tf": tf, "archetype": None, "error": str(e)[:150],
                         "trades": 0})
            continue
        close_tf = tf_df["close"].to_numpy(float)
        entry_bars = tf_close_to_1m_index(tf_df, tf, d1m)
        valid = entry_bars >= 0
        train_mask_c = np.zeros(len(tf_df), bool)
        train_mask_c[valid] = bar_split[entry_bars[valid]] == 0
        atr = _atr_points(tf)
        archs = archetypes_for(rec, n_out=len(outs))
        for arch in archs:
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
                "score": screen_score(m),
            })
            rows.append(m)
    return rows


def part_path(rec, params):
    import hashlib
    key = hashlib.sha1(json.dumps({"n": rec["name"], "l": rec["level"],
                                   "p": params}, sort_keys=True, default=str
                                  ).encode()).hexdigest()[:12]
    return OUT / f"stage1_{rec.get('canonical', rec['name'])}_{key}.parquet"


def warmup_numba():
    d1m = load_1m()
    n = 500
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
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    registry = load_registry(active_only=True)
    registry = registry[args.start:args.end]
    tasks = []
    for rec in registry:
        for params in param_configs(rec, cap=8):
            if not part_path(rec, params).exists():
                tasks.append((rec, params))
    print(f"Stage1: {len(registry)} indicators, {len(tasks)} pending configs")
    if not tasks:
        return
    warmup_numba()
    t0 = time.time()
    done = 0
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for rows, task in zip(pool.imap(run_config, tasks, chunksize=1), tasks):
                rec, params = task
                if rows:
                    pd.DataFrame(rows).to_parquet(part_path(rec, params), index=False)
                else:
                    part_path(rec, params).write_bytes(b"")  # mark done-empty
                done += 1
                if done % 20 == 0:
                    el = time.time() - t0
                    print(f"  {done}/{len(tasks)} configs "
                          f"({el:.0f}s, eta {el/done*(len(tasks)-done):.0f}s)",
                          flush=True)
    else:
        for rec, params in tasks:
            rows = run_config((rec, params))
            if rows:
                pd.DataFrame(rows).to_parquet(part_path(rec, params), index=False)
            else:
                part_path(rec, params).write_bytes(b"")
            done += 1
            if done % 20 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} configs "
                      f"({el:.0f}s, eta {el/done*(len(tasks)-done):.0f}s)", flush=True)
    print(f"Stage1 chunk complete: {done} configs in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
