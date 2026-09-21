"""
Track B — positional/delivery research (independent track).

Overnight holding allowed, no square-off, entries after 09:19, 1m SL/TP
sequencing, conservative same-bar rule, max holding 3 sessions (1125 bars).
SL=TP=2.5xATR14(trigger TF) floored at 40 points (positional-scale moves,
min RR 1:0.9 satisfied at 1:1).

Screen: all 1,135 cells individually (positional sim, train split),
then all pair structures with top-3 cells per indicator (documented
positional-track screening rule), then finalists fixed-split evaluation.

Usage: python -m engine.positional --phase singles|pairs|final --workers 12
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import ENTRY_ALLOWED_AFTER, load_1m
from engine.metrics import metrics
from engine.sim import simulate_positional

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "pair_results"
SIG = ROOT / "signal_store"
POSD = ROOT / "positional"
POSD.mkdir(exist_ok=True)

SL_FLOOR, SL_CAP, ATR_MULT = 40.0, 400.0, 2.5
MAX_HOLD = 1125          # 3 sessions x 375 bars
MIN_TRADES_POS = 60      # train-split minimum for positional screen

D1M = None
STREAMS = {}


def init_worker():
    global D1M, STREAMS
    D1M = load_1m()
    for f in glob.glob(str(SIG / "cell_*.npz")):
        cid = int(os.path.basename(f)[5:-4])
        z = np.load(f)
        # rescale SL to positional scale
        STREAMS[cid] = (z["idx"], z["dir"],
                        np.clip(z["sl"].astype(np.float64) / 1.5 * ATR_MULT,
                                SL_FLOOR, SL_CAP))


def sim_pos(entries, split_filter=0):
    ei, ed, es = entries
    order = np.argsort(ei, kind="stable")
    d = D1M
    return simulate_positional(
        d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"],
        d["split_of_bar"], ei[order].astype(np.int64), ed[order].astype(np.int8),
        es[order].astype(np.float64), es[order].astype(np.float64).copy(),
        ENTRY_ALLOWED_AFTER, split_filter, MAX_HOLD)


def pos_score(m):
    if m.get("trades", 0) < MIN_TRADES_POS:
        return -1e9
    pf = min(m["profit_factor"], 3.0)
    dd_pen = 1.0 / (1.0 + m["max_dd"] / 2000.0)
    freq = min(m["trades"] / 650.0, 1.5) ** 0.5   # 650 train ~= 1100 full
    return m["expectancy"] * pf * dd_pen * freq


def run_single(cid):
    if cid not in STREAMS:
        return None
    m = metrics(sim_pos(STREAMS[cid], 0))
    if m.get("trades", 0) == 0:
        return None
    m["cell_id"] = cid
    m["score"] = pos_score(m)
    return m


def combine_filt(filt, trig):
    fi, fd, _ = filt
    ti, td, ts = trig
    pos = np.searchsorted(fi, ti, side="right") - 1
    ok = pos >= 0
    if not ok.any():
        return None
    ld = np.zeros(len(ti), np.int8)
    ld[ok] = fd[pos[ok]]
    m = ok & (ld == td)
    if not m.any():
        return None
    return ti[m], td[m], ts[m]


def combine_and(a, b):
    ia, da, sa = a
    ib, db, sb = b
    common, iax, ibx = np.intersect1d(ia, ib, return_indices=True)
    if len(common) == 0:
        return None
    d = da[iax]
    same = d == db[ibx]
    if not same.any():
        return None
    return common[same], d[same], np.minimum(sa[iax][same], sb[ibx][same])


def run_structure(task):
    nameA, nameB, cellsA, cellsB, self_pair = task
    rows = []
    cells_meta = pd.read_parquet(PAIRS / "cells.parquet").set_index("cell_id")
    for ca in cellsA:
        if ca not in STREAMS:
            continue
        for cb in cellsB:
            if self_pair and cb <= ca:
                continue
            if cb not in STREAMS:
                continue
            A, B = STREAMS[ca], STREAMS[cb]
            archs = ["and", "filt_ab"] if self_pair else ["and", "filt_ab", "filt_ba"]
            for arch in archs:
                out = (combine_and(A, B) if arch == "and"
                       else combine_filt(A, B) if arch == "filt_ab"
                       else combine_filt(B, A))
                if out is None or len(out[0]) < 20:
                    continue
                m = metrics(sim_pos(out, 0))
                if m.get("trades", 0) == 0:
                    continue
                m.update({"indA": nameA, "indB": nameB, "cellA": int(ca),
                          "cellB": int(cb), "arch": arch,
                          "self_pair": bool(self_pair), "score": pos_score(m)})
                rows.append(m)
    return nameA, nameB, rows


def phase_singles(workers):
    cells = pd.read_parquet(PAIRS / "cells.parquet")
    cids = cells["cell_id"].tolist()
    rows = []
    with Pool(workers, initializer=init_worker) as pool:
        for m in pool.imap_unordered(run_single, cids, chunksize=4):
            if m:
                rows.append(m)
    df = pd.DataFrame(rows)
    df.to_parquet(POSD / "singles.parquet", index=False)
    ok = df[df["score"] > -1e8].sort_values("score", ascending=False)
    print(f"positional singles: {len(df)} evaluated, {len(ok)} pass min trades")
    print(ok.head(10)[["cell_id", "trades", "win_rate", "avg_points",
                       "profit_factor", "max_dd", "score"]].to_string(index=False))


def phase_pairs(workers):
    cells = pd.read_parquet(PAIRS / "cells.parquet")
    top3 = (cells.sort_values("score", ascending=False)
                 .groupby("name", as_index=False).head(3))
    by_ind = {}
    for r in top3.to_dict("records"):
        by_ind.setdefault(r["name"], []).append(int(r["cell_id"]))
    inds = sorted(by_ind.keys())
    tasks = []
    for i, a in enumerate(inds):
        for j, b in enumerate(inds):
            if j < i:
                continue
            tasks.append((a, b, by_ind[a], by_ind[b], a == b))
    out = POSD / "pairs"
    out.mkdir(exist_ok=True)
    todo = [t for t in tasks
            if not (out / f"pp_{t[0]}__{t[1]}.parquet".replace("/", "_")).exists()]
    print(f"positional pair structures: {len(tasks)} pending {len(todo)}")
    t0 = time.time()
    done = 0
    with Pool(workers, initializer=init_worker) as pool:
        for nameA, nameB, rows in pool.imap_unordered(run_structure, todo, chunksize=1):
            fn = out / f"pp_{nameA}__{nameB}.parquet".replace("/", "_")
            pd.DataFrame(rows if rows else [{"indA": nameA, "indB": nameB,
                                             "trades": 0}]).to_parquet(fn, index=False)
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"pairs done: {done} in {time.time()-t0:.0f}s")


def phase_final():
    """Merge, rank, and fixed-split evaluate top positional candidates."""
    d1m = load_1m()
    init_worker()
    parts = glob.glob(str(POSD / "pairs" / "pp_*.parquet"))
    pdf = pd.concat([pd.read_parquet(f) for f in parts if os.path.getsize(f) > 0],
                    ignore_index=True)
    pdf = pdf[pdf["trades"].fillna(0) >= MIN_TRADES_POS]
    pdf.to_parquet(POSD / "pairs_merged.parquet", index=False)
    top = pdf.sort_values("score", ascending=False).head(40)
    sgl = pd.read_parquet(POSD / "singles.parquet")
    top_s = sgl[sgl["score"] > -1e8].sort_values("score",
                                                ascending=False).head(10)
    rows = []
    for r in top_s.itertuples():
        entries = STREAMS.get(int(r.cell_id))
        if entries is None:
            continue
        res = {"kind": "single", "id": f"s{int(r.cell_id)}"}
        for split, tag in ((0, "train"), (1, "val"), (2, "test")):
            m = metrics(sim_pos(entries, split))
            for k_ in ("trades", "win_rate", "avg_points", "profit_factor",
                       "expectancy", "max_dd", "total_points", "mfe_avg",
                       "mae_avg"):
                res[f"{tag}_{k_}"] = m.get(k_)
        rows.append(res)
    for r in top.itertuples():
        A, B = STREAMS.get(int(r.cellA)), STREAMS.get(int(r.cellB))
        if A is None or B is None:
            continue
        out = (combine_and(A, B) if r.arch == "and"
               else combine_filt(A, B) if r.arch == "filt_ab"
               else combine_filt(B, A))
        if out is None:
            continue
        res = {"kind": "pair", "id": f"p{int(r.cellA)}_{int(r.cellB)}_{r.arch}"}
        for split, tag in ((0, "train"), (1, "val"), (2, "test")):
            m = metrics(sim_pos(out, split))
            for k_ in ("trades", "win_rate", "avg_points", "profit_factor",
                       "expectancy", "max_dd", "total_points", "mfe_avg",
                       "mae_avg"):
                res[f"{tag}_{k_}"] = m.get(k_)
        rows.append(res)
    df = pd.DataFrame(rows)
    df.to_parquet(POSD / "positional_finalists.parquet", index=False)
    cols = ["kind", "id", "train_trades", "val_trades", "test_trades",
            "train_win_rate", "val_win_rate", "test_win_rate",
            "test_avg_points", "test_profit_factor"]
    print(df.sort_values("val_win_rate", ascending=False)[cols]
          .head(15).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["singles", "pairs", "final"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"singles": phase_singles, "pairs": phase_pairs,
     "final": lambda w: phase_final()}[a.phase](a.workers)
