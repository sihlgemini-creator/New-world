"""
Stage RR — file-12 restart screening.

Re-screens the validated cell universe (1,135 cells = indicator x params x tf
x archetype with cached 1m signal streams) across exit architectures:

  fixed       : RR grid 1.0..3.0 (TP = rr * ATR-based SL)
  be_trail    : break-even + point/ATR trailing (activation x distance grid)
  trail       : pure trailing after activation
  reversal    : self indicator-reversal exit, SL backstop, TP cap grid

Phase A: intraday, train split only (split_filter=0), all cells x configs.
Phase B: cross-indicator / cross-TF reversal exits for the top entry cells
         (entry stream from cell A, exit stream from cell B) — intraday.
Phase C: positional track, max_hold = 1500 bars (4 trading days), all cells
         x configs, plus top pair structures re-combined.

Every evaluation logged to rr_results/ (resumable part files).
Usage:
  python -m engine.stage_rr --phase A --workers 12
  python -m engine.stage_rr --phase B --workers 12
  python -m engine.stage_rr --phase C --workers 12
  python -m engine.stage_rr --merge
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
from engine.common import (ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
                           load_1m)
from engine.metrics import metrics
from engine.sim import simulate_intraday_ex, simulate_positional_ex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rr_results"
SIG = ROOT / "signal_store"
MAX_HOLD_4D = 1500  # 4 trading days x 375 1m bars

RR_GRID = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
TRAIL_ACTS = [0.5, 1.0]
TRAIL_DISTS = [0.4, 0.7, 1.0]
REV_CAPS = [2.0, 3.0, 10.0]

POS_RR_GRID = [1.0, 1.5, 2.0, 3.0]
POS_TRAIL_ACTS = [0.5, 1.0]
POS_TRAIL_DISTS = [0.5, 1.0]
POS_REV_CAPS = [3.0, 10.0]

STREAMS = {}
D1M = None
CELLS = None


def init_worker():
    global STREAMS, D1M, CELLS
    D1M = load_1m()
    CELLS = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
    for f in glob.glob(str(SIG / "cell_*.npz")):
        cid = int(os.path.basename(f)[5:-4])
        z = np.load(f)
        STREAMS[cid] = (z["idx"], z["dir"], z["sl"])


def score_rr(m, min_trades=100, freq_ref=480.0):
    """Frequency-first screen score (file-12: 800+ trades full period is the
    hard gate; train 480 ~= full 800)."""
    if m.get("trades", 0) < min_trades:
        return -1e9
    exp = m["expectancy"]
    pf = min(m["profit_factor"], 3.0)
    dd_pen = 1.0 / (1.0 + m["max_dd"] / 1500.0)
    freq = min(m["trades"] / freq_ref, 1.5) ** 0.5
    return exp * pf * dd_pen * freq


def sim_intra(idx, dr, sl, rr, mode, act, dist, split, exit_stream=None):
    d = D1M
    tp = sl * rr
    if exit_stream is not None:
        xi, xd = exit_stream[0], exit_stream[1]
    else:
        xi = np.empty(0, np.int64); xd = np.empty(0, np.int8)
    tm = {"be_trail": 1, "trail": 2}.get(mode, 0)
    return simulate_intraday_ex(d["o"], d["h"], d["l"], d["c"], d["minute"],
                                d["day_id"], d["split_of_bar"],
                                idx, dr, sl, tp,
                                ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF,
                                SQUAREOFF_MIN, split, xi, xd, tm, act, dist)


def sim_pos(idx, dr, sl, rr, mode, act, dist, split, exit_stream=None):
    d = D1M
    tp = sl * rr
    if exit_stream is not None:
        xi, xd = exit_stream[0], exit_stream[1]
    else:
        xi = np.empty(0, np.int64); xd = np.empty(0, np.int8)
    tm = {"be_trail": 1, "trail": 2}.get(mode, 0)
    return simulate_positional_ex(d["o"], d["h"], d["l"], d["c"], d["minute"],
                                  d["day_id"], d["split_of_bar"],
                                  idx, dr, sl, tp,
                                  ENTRY_ALLOWED_AFTER, split, MAX_HOLD_4D,
                                  xi, xd, tm, act, dist)


def intraday_configs():
    cfgs = []
    for rr in RR_GRID:
        cfgs.append(("fixed", rr, 0.0, 0.0))
    for act in TRAIL_ACTS:
        for dist in TRAIL_DISTS:
            cfgs.append(("be_trail", 3.0, act, dist))
            cfgs.append(("trail", 3.0, act, dist))
    for cap in REV_CAPS:
        cfgs.append(("reversal", cap, 0.0, 0.0))
    return cfgs


def positional_configs():
    cfgs = []
    for rr in POS_RR_GRID:
        cfgs.append(("fixed", rr, 0.0, 0.0))
    for act in POS_TRAIL_ACTS:
        for dist in POS_TRAIL_DISTS:
            cfgs.append(("be_trail", 3.0, act, dist))
            cfgs.append(("trail", 3.0, act, dist))
    for cap in POS_REV_CAPS:
        cfgs.append(("reversal", cap, 0.0, 0.0))
    return cfgs


KEEP_MET = ["trades", "win_rate", "avg_points", "median_points",
            "total_points", "profit_factor", "expectancy", "max_dd",
            "avg_win", "avg_loss", "avg_hold_min", "max_consec_losses",
            "forced_exit_pct", "pct_tp", "pct_sl", "sharpe_trade",
            "long_win_rate", "short_win_rate"]


def run_cell_phaseA(cid):
    if cid not in STREAMS:
        return []
    idx, dr, sl = STREAMS[cid]
    rows = []
    for mode, rr, act, dist in intraday_configs():
        exit_stream = (idx, dr, sl) if mode == "reversal" else None
        rec = sim_intra(idx, dr, sl, rr, mode, act, dist, 0, exit_stream)
        m = metrics(rec)
        row = {"cell_id": cid, "mode": mode, "rr": rr, "trail_act": act,
               "trail_dist": dist, "exit_cell": -1}
        for k in KEEP_MET:
            row[k] = m.get(k, 0.0)
        row["score"] = score_rr(m)
        rows.append(row)
    return rows


def run_pair_phaseB(task):
    """task = (entry_cell, exit_cell). RR caps grid; SL from entry cell."""
    ecid, xcid = task
    if ecid not in STREAMS or xcid not in STREAMS:
        return []
    idx, dr, sl = STREAMS[ecid]
    xs = STREAMS[xcid]
    rows = []
    for cap in REV_CAPS:
        rec = sim_intra(idx, dr, sl, cap, "reversal", 0.0, 0.0, 0, xs)
        m = metrics(rec)
        row = {"cell_id": ecid, "mode": "x_reversal", "rr": cap,
               "trail_act": 0.0, "trail_dist": 0.0, "exit_cell": xcid}
        for k in KEEP_MET:
            row[k] = m.get(k, 0.0)
        row["score"] = score_rr(m)
        rows.append(row)
    return rows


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


def combine_filt(filt, trig):
    fi, fd, fs = filt
    ti, td, ts = trig
    if len(fi) == 0 or len(ti) == 0:
        return None
    pos = np.searchsorted(fi, ti, side="right") - 1
    ok = pos >= 0
    if not ok.any():
        return None
    last_dir = np.zeros(len(ti), np.int8)
    last_dir[ok] = fd[pos[ok]]
    m = ok & (last_dir == td)
    if not m.any():
        return None
    return ti[m], td[m], ts[m]


def run_cell_phaseC(cid):
    if cid not in STREAMS:
        return []
    idx, dr, sl = STREAMS[cid]
    rows = []
    for mode, rr, act, dist in positional_configs():
        exit_stream = (idx, dr, sl) if mode == "reversal" else None
        rec = sim_pos(idx, dr, sl, rr, mode, act, dist, 0, exit_stream)
        m = metrics(rec)
        row = {"cell_id": cid, "mode": mode, "rr": rr, "trail_act": act,
               "trail_dist": dist, "exit_cell": -1}
        for k in KEEP_MET:
            row[k] = m.get(k, 0.0)
        row["score"] = score_rr(m, min_trades=100, freq_ref=480.0)
        rows.append(row)
    return rows


def run_pair_phaseC(task):
    """task = (ca, cb, arch). Recombine streams, positional configs."""
    ca, cb, arch = task
    if ca not in STREAMS or cb not in STREAMS:
        return []
    A, B = STREAMS[ca], STREAMS[cb]
    if arch == "and":
        out = combine_and(A, B)
    elif arch == "filt_ab":
        out = combine_filt(A, B)
    else:
        out = combine_filt(B, A)
    if out is None:
        return []
    idx, dr, sl = out
    rows = []
    for mode, rr, act, dist in positional_configs():
        exit_stream = (idx, dr, sl) if mode == "reversal" else None
        rec = sim_pos(idx, dr, sl, rr, mode, act, dist, 0, exit_stream)
        m = metrics(rec)
        row = {"cell_id": ca, "cell_b": cb, "arch": arch, "mode": mode,
               "rr": rr, "trail_act": act, "trail_dist": dist, "exit_cell": -1}
        for k in KEEP_MET:
            row[k] = m.get(k, 0.0)
        row["score"] = score_rr(m, min_trades=100, freq_ref=480.0)
        rows.append(row)
    return rows


def phaseA(workers):
    OUT.mkdir(exist_ok=True)
    done = {int(os.path.basename(f)[4:-8]) for f in glob.glob(str(OUT / "rrA_*.parquet"))}
    cells = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
    todo = [c for c in cells["cell_id"].tolist() if c not in done]
    print(f"phase A: {len(todo)} cells todo ({len(done)} done)")
    if not todo:
        return
    t0 = time.time()
    with Pool(workers, initializer=init_worker) as p:
        for i, rows in enumerate(p.imap_unordered(run_cell_phaseA, todo, chunksize=4)):
            if rows:
                pd.DataFrame(rows).to_parquet(OUT / f"rrA_{rows[0]['cell_id']}.parquet")
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(todo)} cells, {time.time()-t0:.0f}s")


def phaseB(workers, top_entries=120, top_exits_per_tf=8):
    OUT.mkdir(exist_ok=True)
    done = set()
    for f in glob.glob(str(OUT / "rrB_*.parquet")):
        done.add(os.path.basename(f)[4:-8])
    # entry shortlist from phase A merged results
    a = merge_glob("rrA_*.parquet")
    a = a[a["trades"] >= 300].sort_values("score", ascending=False)
    entries = a["cell_id"].drop_duplicates().head(top_entries).tolist()
    # exit candidates: most frequent streams per tf (signal density = responsiveness)
    cells = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
    freq = cells[["cell_id", "tf", "trades"]].copy()
    exits = (freq.sort_values("trades", ascending=False)
             .groupby("tf").head(top_exits_per_tf)["cell_id"].tolist())
    tasks = [(e, x) for e in entries for x in exits
             if f"{e}_{x}" not in done]
    print(f"phase B: {len(tasks)} entry-exit pairs todo ({len(done)} done)")
    if not tasks:
        return
    t0 = time.time()
    with Pool(workers, initializer=init_worker) as p:
        for i, rows in enumerate(p.imap_unordered(run_pair_phaseB, tasks, chunksize=16)):
            if rows:
                r0 = rows[0]
                pd.DataFrame(rows).to_parquet(OUT / f"rrB_{r0['cell_id']}_{r0['exit_cell']}.parquet")
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(tasks)} pairs, {time.time()-t0:.0f}s")


def phaseC(workers, top_pairs=250):
    OUT.mkdir(exist_ok=True)
    done = {int(os.path.basename(f)[4:-8]) for f in glob.glob(str(OUT / "rrC_*.parquet"))}
    cells = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
    todo = [c for c in cells["cell_id"].tolist() if c not in done]
    print(f"phase C singles: {len(todo)} cells todo ({len(done)} done)")
    t0 = time.time()
    if todo:
        with Pool(workers, initializer=init_worker) as p:
            for i, rows in enumerate(p.imap_unordered(run_cell_phaseC, todo, chunksize=4)):
                if rows:
                    pd.DataFrame(rows).to_parquet(OUT / f"rrC_{rows[0]['cell_id']}.parquet")
                if (i + 1) % 100 == 0:
                    print(f"  {i+1}/{len(todo)} cells, {time.time()-t0:.0f}s")
    # top positional pair structures
    pp = pd.read_parquet(ROOT / "positional" / "pairs_merged.parquet")
    pp = pp.sort_values("score", ascending=False).head(top_pairs)
    donep = set(os.path.basename(f)[5:-8] for f in glob.glob(str(OUT / "rrCp_*.parquet")))
    tasks = []
    for _, r in pp.iterrows():
        key = f"{int(r['cellA'])}_{int(r['cellB'])}_{r['arch']}"
        if key not in donep:
            tasks.append((int(r["cellA"]), int(r["cellB"]), r["arch"]))
    print(f"phase C pairs: {len(tasks)} todo")
    if tasks:
        with Pool(workers, initializer=init_worker) as p:
            for i, rows in enumerate(p.imap_unordered(run_pair_phaseC, tasks, chunksize=8)):
                if rows:
                    r0 = rows[0]
                    pd.DataFrame(rows).to_parquet(
                        OUT / f"rrCp_{r0['cell_id']}_{r0['cell_b']}_{r0['arch']}.parquet")
                if (i + 1) % 50 == 0:
                    print(f"  {i+1}/{len(tasks)} pairs, {time.time()-t0:.0f}s")


def merge_glob(pattern):
    files = [f for f in glob.glob(str(OUT / pattern)) if "merged" not in f]
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def merge_all():
    for tag, pat in (("rrA_merged", "rrA_*.parquet"),
                     ("rrB_merged", "rrB_*.parquet"),
                     ("rrC_merged", "rrC_*.parquet"),
                     ("rrCp_merged", "rrCp_*.parquet")):
        df = merge_glob(pat)
        if len(df):
            df.to_parquet(OUT / f"{tag}.parquet")
            print(tag, len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["A", "B", "C"])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.merge:
        merge_all()
    elif args.phase == "A":
        phaseA(args.workers)
    elif args.phase == "B":
        phaseB(args.workers)
    elif args.phase == "C":
        phaseC(args.workers)
