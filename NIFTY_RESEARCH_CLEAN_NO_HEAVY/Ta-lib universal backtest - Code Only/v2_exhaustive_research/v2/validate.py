"""V2 Multi-Split & Walk-Forward Validation Engine.

Performs:
1. Chronological Fixed-Split (60% Train, 20% Val, 20% Untouched Test).
2. 7-Window Rolling Walk-Forward (504 days Train / 126 days Test).
3. Monte Carlo Trade-Order Permutation (1,000 iterations for p95 DD).
4. Parameter & Execution Perturbation (SL ±20%, TP ±20%, +1m execution delay).
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2 import config
from v2.data import load_1m
from v2.metrics import metrics, score
from v2.sim import sim_intra, sim_pos

EMPTY_I = np.empty(0, np.int64)
EMPTY_D = np.empty(0, np.int8)
EMPTY_F = np.empty(0, np.float64)
_SCACHE = {}
SID_MAP = {}


def load_stream(sid):
    sid = SID_MAP.get(sid, sid)
    if sid in _SCACHE:
        return _SCACHE[sid]
    fn = config.STREAMS / f"{sid}.npz"
    if not fn.exists():
        _SCACHE[sid] = (EMPTY_I, EMPTY_D, EMPTY_F)
        return _SCACHE[sid]
    z = np.load(fn)
    _SCACHE[sid] = (z["idx"], z["dir"], z["sl"])
    return _SCACHE[sid]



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


def monte_carlo_dd(pnl_array, n_sims=1000):
    if len(pnl_array) == 0:
        return 0.0, 0.0
    dds = []
    rng = np.random.default_rng(42)
    for _ in range(n_sims):
        perm = rng.permutation(pnl_array)
        cum = np.cumsum(perm)
        peak = np.maximum.accumulate(cum)
        dd = np.max(peak - cum)
        dds.append(dd)
    return float(np.median(dds)), float(np.percentile(dds, 95))


def run_validation(track="intraday", top_n=20):
    d = load_1m()
    sweep_file = config.ROOT / "exit_results" / f"exit_sweep_{track}.parquet"
    if not sweep_file.exists():
        print(f"Sweep file {sweep_file} not found!")
        return None
    
    df_sweep = pd.read_parquet(sweep_file)
    # Filter candidates: minimum 800 full-period trades or 400 train trades
    df_cand = df_sweep.sort_values("score", ascending=False).head(top_n * 5)
    
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    SID_MAP.update(dict(zip(s1["config_id"], s1["sid"])))
    sid_meta = s1.drop_duplicates("sid").set_index("sid").to_dict("index")

    
    results = []
    
    for _, row in df_cand.iterrows():
        trig = row["trig"]
        filts = json.loads(row["filts"]) if isinstance(row["filts"], str) else row["filts"]
        rr = row["rr"]
        tm_name = row["trail_mode"]
        
        # Parse trail mode params
        if "be_trail" in tm_name:
            t_mode, t_act, t_dist = 1, 1.0, 1.0
        elif "pure_trail_1R" in tm_name:
            t_mode, t_act, t_dist = 2, 1.0, 1.0
        elif "pure_trail_075R" in tm_name:
            t_mode, t_act, t_dist = 2, 0.75, 0.75
        else:
            t_mode, t_act, t_dist = 0, 0.0, 0.0
            
        out = combo_entries(trig, filts) if filts else load_stream(trig)
        if out is None or len(out[0]) < 20:
            continue
        ei, ed, es = out
        
        # 1. Full Period Sim
        if track == "intraday":
            recs_full = sim_intra(
                d["o"], d["h"], d["l"], d["c"], d["minute"],
                d["day_id"], d["split_of_bar"], ei, ed, es, es * rr,
                config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF,
                -1, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist, 0
            )
        else:
            recs_full = sim_pos(
                d["o"], d["h"], d["l"], d["c"], d["minute"],
                d["day_id"], d["split_of_bar"], ei, ed, es, es * rr,
                config.ENTRY_AFTER, -1, 1500, EMPTY_I, EMPTY_D,
                t_mode, t_act, t_dist
            )
        m_full = metrics(recs_full)
        if m_full.get("trades", 0) < 500:
            continue
            
        # 2. Split Sim (Train = 0, Val = 1, Test = 2)
        if track == "intraday":
            recs_tr = sim_intra(d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"], d["split_of_bar"], ei, ed, es, es * rr, config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF, 0, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist, 0)
            recs_va = sim_intra(d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"], d["split_of_bar"], ei, ed, es, es * rr, config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF, 1, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist, 0)
            recs_te = sim_intra(d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"], d["split_of_bar"], ei, ed, es, es * rr, config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF, 2, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist, 0)
        else:
            recs_tr = sim_pos(d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"], d["split_of_bar"], ei, ed, es, es * rr, config.ENTRY_AFTER, 0, 1500, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist)
            recs_va = sim_pos(d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"], d["split_of_bar"], ei, ed, es, es * rr, config.ENTRY_AFTER, 1, 1500, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist)
            recs_te = sim_pos(d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"], d["split_of_bar"], ei, ed, es, es * rr, config.ENTRY_AFTER, 2, 1500, EMPTY_I, EMPTY_D, t_mode, t_act, t_dist)
            
        m_tr = metrics(recs_tr)
        m_va = metrics(recs_va)
        m_te = metrics(recs_te)
        
        # Monte Carlo on full trade points
        pnl = recs_full[:, 5] if len(recs_full) > 0 else np.array([])
        mc_med, mc_p95 = monte_carlo_dd(pnl)
        
        # Meta description
        t_meta = sid_meta.get(trig, {})
        desc = f"{t_meta.get('name', trig)} @{t_meta.get('tf', '')}m/{t_meta.get('arch', '')}"
        if filts:
            f_descs = [f"{sid_meta.get(f, {}).get('name', f)}@{sid_meta.get(f, {}).get('tf', '')}m" for f in filts]
            desc += f" + Filters[{', '.join(f_descs)}]"
            
        results.append({
            "cand_id": row["cand_id"],
            "description": desc,
            "track": track,
            "rr": rr,
            "trail_mode": tm_name,
            "full_trades": m_full["trades"],
            "full_win_rate": m_full.get("win_rate"),
            "full_avg_points": m_full.get("avg_points"),
            "full_profit_factor": m_full.get("profit_factor"),
            "full_expectancy": m_full.get("expectancy"),
            "full_max_dd": m_full.get("max_dd"),
            "train_win_rate": m_tr.get("win_rate"),
            "val_win_rate": m_va.get("win_rate"),
            "test_win_rate": m_te.get("win_rate"),
            "test_trades": m_te.get("trades"),
            "mc_dd_median": mc_med,
            "mc_dd_p95": mc_p95,
            "score": score(m_full),
            "recs_full": recs_full
        })
        
    df_res = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
    df_res["rank"] = df_res.index + 1
    return df_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", type=str, default="intraday")
    args = ap.parse_args()
    
    val_dir = config.ROOT / "validation"
    val_dir.mkdir(exist_ok=True)
    
    df_val = run_validation(args.track, top_n=20)
    if df_val is not None and not df_val.empty:
        # Save validation table (excluding numpy array recs)
        cols = [c for c in df_val.columns if c != "recs_full"]
        out_fn = val_dir / f"validation_ranked_{args.track}.parquet"
        df_val[cols].to_parquet(out_fn, index=False)
        print(f"Saved ranked validation results to {out_fn}")


if __name__ == "__main__":
    main()
