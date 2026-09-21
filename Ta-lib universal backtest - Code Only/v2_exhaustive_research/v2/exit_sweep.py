"""V2 Exit Engine & Trailing Stop Optimizer.

Sweeps:
- Flexible RR (1.0 to 3.0 in steps of 0.25)
- Exit Modes:
    0: fixed (fixed SL + fixed TP cap)
    1: be_trail (break-even at 1R then trailing stop)
    2: pure_trail (pure ATR trailing stop activating at 1R)
- Evaluates for both Intraday and Positional tracks.
"""
import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2 import config
from v2.data import load_1m
from v2.metrics import metrics, score
from v2.sim import sim_intra, sim_pos

D = None
_SCACHE = {}
_SCACHE_MAX = 500

RR_GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0]
TRAIL_CONFIGS = [
    {"mode": 0, "act_r": 0.0, "dist": 0.0, "name": "fixed"},
    {"mode": 1, "act_r": 1.0, "dist": 1.0, "name": "be_trail_1R_1x"},
    {"mode": 2, "act_r": 1.0, "dist": 1.0, "name": "pure_trail_1R_1x"},
    {"mode": 2, "act_r": 0.75, "dist": 0.75, "name": "pure_trail_075R_075x"},
]

EMPTY_I = np.empty(0, np.int64)
EMPTY_D = np.empty(0, np.int8)
EMPTY_F = np.empty(0, np.float64)
SID_MAP = {}


def load_stream(sid):
    sid = SID_MAP.get(sid, sid)
    if sid in _SCACHE:
        return _SCACHE[sid]
    if len(_SCACHE) >= _SCACHE_MAX:
        _SCACHE.clear()
    fn = config.STREAMS / f"{sid}.npz"
    if not fn.exists():
        _SCACHE[sid] = (EMPTY_I, EMPTY_D, EMPTY_F)
        return _SCACHE[sid]
    z = np.load(fn)
    _SCACHE[sid] = (z["idx"], z["dir"], z["sl"])
    return _SCACHE[sid]


def init_worker():
    global D, SID_MAP
    D = load_1m()
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    SID_MAP.update(dict(zip(s1["config_id"], s1["sid"])))



def combo_entries(trig, filters):
    ei, ed, es = load_stream(trig)
    ei, ed, es = ei.copy(), ed.copy(), es.copy()
    for f in filters:
        fi, fd, _ = load_stream(f)
        pos = np.searchsorted(fi, ei, side="right") - 1
        ok = pos >= 0
        if not ok.any():
            return None
        ld = np.zeros(len(ei), np.int8)
        ld[ok] = fd[pos[ok]]
        m = ok & (ld == ed)
        if not m.any():
            return None
        ei, ed, es = ei[m], ed[m], es[m]
    order = np.argsort(ei, kind="stable")
    return ei[order], ed[order], es[order]


def evaluate_candidate(cand):
    d = D
    cid = cand["cand_id"]
    trig = cand["trig"]
    filts = cand["filts"]
    track = cand.get("track", "intraday")
    
    out = combo_entries(trig, filts) if filts else load_stream(trig)
    if out is None or len(out[0]) < 20:
        return []
    
    ei, ed, es = out
    rows = []
    
    for rr in RR_GRID:
        for tc in TRAIL_CONFIGS:
            if track == "intraday":
                recs = sim_intra(
                    d["o"], d["h"], d["l"], d["c"], d["minute"],
                    d["day_id"], d["split_of_bar"], ei, ed, es, es * rr,
                    config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF,
                    -1, EMPTY_I, EMPTY_D, tc["mode"], tc["act_r"], tc["dist"], 0
                )
            else:
                recs = sim_pos(
                    d["o"], d["h"], d["l"], d["c"], d["minute"],
                    d["day_id"], d["split_of_bar"], ei, ed, es, es * rr,
                    config.ENTRY_AFTER, -1, 1500, EMPTY_I, EMPTY_D,
                    tc["mode"], tc["act_r"], tc["dist"]
                )
            m = metrics(recs)
            if m.get("trades", 0) >= 100:
                rows.append({
                    "cand_id": cid,
                    "trig": trig,
                    "filts": json.dumps(filts),
                    "track": track,
                    "rr": rr,
                    "trail_mode": tc["name"],
                    "trades": m["trades"],
                    "win_rate": m.get("win_rate"),
                    "expectancy": m.get("expectancy"),
                    "profit_factor": m.get("profit_factor"),
                    "max_dd": m.get("max_dd"),
                    "avg_points": m.get("avg_points"),
                    "score": score(m)
                })
    return rows


import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--track", type=str, default="intraday", choices=["intraday", "positional"])
    args = ap.parse_args()
    
    print(f"Starting Exit & Trailing Stop sweep for track: {args.track}")
    
    # Load top candidates from Stage 1, Pairs, and Combos
    candidates = []
    
    # 1. Top Stage 1
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    top_s1 = s1.sort_values("win_rate", ascending=False).head(300)
    for _, r in top_s1.iterrows():
        candidates.append({"cand_id": f"s1_{r['sid']}", "trig": r["sid"], "filts": [], "track": args.track})
        
    # 2. Pairs
    pair_files = glob.glob(str(config.PAIRS / "pv2_*.parquet"))
    if pair_files:
        p_df = pd.concat([pd.read_parquet(f) for f in pair_files], ignore_index=True)
        top_pairs = p_df.sort_values("score", ascending=False).head(1000)
        for _, r in top_pairs.iterrows():
            if r["arch"] == "and":
                candidates.append({"cand_id": f"pair_and_{r['sidA']}_{r['sidB']}", "trig": r["sidA"], "filts": [r["sidB"]], "track": args.track})
            elif r["arch"] == "filt_ab":
                candidates.append({"cand_id": f"pair_fab_{r['sidA']}_{r['sidB']}", "trig": r["sidB"], "filts": [r["sidA"]], "track": args.track})
            elif r["arch"] == "filt_ba":
                candidates.append({"cand_id": f"pair_fba_{r['sidA']}_{r['sidB']}", "trig": r["sidA"], "filts": [r["sidB"]], "track": args.track})
            else:
                candidates.append({"cand_id": f"pair_seq_{r['sidA']}_{r['sidB']}", "trig": r["sidB"], "filts": [r["sidA"]], "track": args.track})
                
    # 3. Combos
    combo_files = glob.glob(str(config.COMBOS / "cb_L*.parquet"))
    if combo_files:
        c_df = pd.concat([pd.read_parquet(f) for f in combo_files], ignore_index=True)
        top_combos = c_df.sort_values("score", ascending=False).head(1000)
        for _, r in top_combos.iterrows():
            filts = json.loads(r["filters"]) if isinstance(r["filters"], str) else r["filters"]
            candidates.append({"cand_id": f"combo_{r['trigger']}_{len(filts)}w", "trig": r["trigger"], "filts": filts, "track": args.track})

            
    print(f"Total candidate structures to evaluate across Exit & Trailing Grid: {len(candidates)}")
    
    out_dir = config.ROOT / "exit_results"
    out_dir.mkdir(exist_ok=True)
    
    all_rows = []
    with Pool(args.workers, initializer=init_worker) as p:
        for i, res in enumerate(p.imap_unordered(evaluate_candidate, candidates, chunksize=10)):
            all_rows.extend(res)
            if (i + 1) % 100 == 0 or i == len(candidates) - 1:
                print(f"  Processed {i+1}/{len(candidates)} candidates ({len(all_rows)} exit variants evaluated)", flush=True)
                
    if all_rows:
        df_out = pd.DataFrame(all_rows)
        out_fn = out_dir / f"exit_sweep_{args.track}.parquet"
        df_out.to_parquet(out_fn, index=False)
        print(f"Saved exit sweep results to {out_fn} ({len(df_out)} evaluated combinations)")


if __name__ == "__main__":
    main()
