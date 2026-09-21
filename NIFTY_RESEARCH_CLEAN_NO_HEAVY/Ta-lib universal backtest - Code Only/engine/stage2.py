"""
Stage 2 — exhaustive pair research over ALL indicator pair structures.

Structures: C(N,2) + N self-pairs over the active universe (N=190).
Per structure: representative cells (<=6 each) -> <=36 cell pairs;
architectures:
  AND         both fire at the same 1m boundary, same direction
  FILT_AB     A = regime filter (last A signal direction), B = trigger
  FILT_BA     B = filter, A = trigger   (skipped for self-pairs)
SL/TP: trigger's ATR-based points (AND: finer-TF member is the trigger).

Every evaluation is logged (pair_results/pair_*.parquet), resumable.
Ranking uses the frequency-aware screen score.

Usage: python -m engine.stage2 --batch 0 --batches 20 --workers 12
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
from engine.metrics import metrics, screen_score
from engine.sim import simulate_intraday

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "pair_results"
SIG = ROOT / "signal_store"

STREAMS = {}   # cell_id -> (idx, dir, sl)
D1M = None
CELLS = None


def init_worker():
    global STREAMS, D1M, CELLS
    D1M = load_1m()
    CELLS = pd.read_parquet(PAIRS / "cells.parquet")
    for f in glob.glob(str(SIG / "cell_*.npz")):
        cid = int(os.path.basename(f)[5:-4])
        z = np.load(f)
        STREAMS[cid] = (z["idx"], z["dir"], z["sl"])


def combine_and(a, b):
    ia, da, sa = a
    ib, db, sb = b
    # same 1m bar, same direction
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


def run_structure(task):
    """task = (indA, indB, cellsA, cellsB, self_pair)"""
    nameA, nameB, cellsA, cellsB, self_pair = task
    d = D1M
    rows = []
    for ca in cellsA:
        if ca not in STREAMS:
            continue
        for cb in cellsB:
            if self_pair and cb <= ca:
                continue
            if cb not in STREAMS:
                continue
            A, B = STREAMS[ca], STREAMS[cb]
            tfA = CELLS.loc[ca, "tf"]; tfB = CELLS.loc[cb, "tf"]
            combos = [("and", None)]
            if not self_pair:
                combos += [("filt_ab", None), ("filt_ba", None)]
            else:
                combos += [("filt_ab", None)]
            for arch, _ in combos:
                if arch == "and":
                    trig = A if tfA <= tfB else B   # finer TF = trigger
                    out = combine_and(A, B)
                    if out is not None:
                        e_idx, e_dir, _ = out
                        e_sl = trig[2][np.searchsorted(trig[0], e_idx)]
                        e_sl = np.minimum(e_sl, out[2])
                elif arch == "filt_ab":
                    out = combine_filt(A, B)
                    if out is not None:
                        e_idx, e_dir, e_sl = out
                else:
                    out = combine_filt(B, A)
                    if out is not None:
                        e_idx, e_dir, e_sl = out
                if out is None or len(e_idx) < 30:
                    continue
                order = np.argsort(e_idx, kind="stable")
                recs = simulate_intraday(
                    d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"],
                    d["split_of_bar"], e_idx[order].astype(np.int64),
                    e_dir[order].astype(np.int8),
                    e_sl[order].astype(np.float64), e_sl[order].astype(np.float64).copy(),
                    ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN, 0)
                m = metrics(recs)
                if m.get("trades", 0) == 0:
                    continue
                m.update({"indA": nameA, "indB": nameB, "cellA": int(ca),
                          "cellB": int(cb), "arch": arch,
                          "self_pair": bool(self_pair),
                          "score": screen_score(m)})
                rows.append(m)
    return nameA, nameB, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--batches", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    cells = pd.read_parquet(PAIRS / "cells.parquet")
    by_ind = {}
    for r in cells.itertuples():
        by_ind.setdefault(r.name, []).append(int(r.cell_id))
    inds = sorted(by_ind.keys())
    structures = []
    for i, a in enumerate(inds):
        for j, b in enumerate(inds):
            if j < i:
                continue
            structures.append((a, b, by_ind[a], by_ind[b], a == b))
    # deterministic batch split
    my = [s for k, s in enumerate(structures) if k % args.batches == args.batch]
    todo = [s for s in my
            if not (PAIRS / f"pair_{s[0]}__{s[1]}.parquet".replace("/", "_")).exists()]
    print(f"structures total={len(structures)} batch={len(my)} pending={len(todo)}")
    if not todo:
        return
    t0 = time.time()
    done = 0
    with Pool(args.workers, initializer=init_worker) as pool:
        for nameA, nameB, rows in pool.imap_unordered(run_structure, todo, chunksize=1):
            fn = PAIRS / f"pair_{nameA}__{nameB}.parquet".replace("/", "_")
            pd.DataFrame(rows if rows else [{"indA": nameA, "indB": nameB,
                                             "trades": 0}]).to_parquet(fn, index=False)
            done += 1
            if done % 200 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(todo)} ({el:.0f}s, eta "
                      f"{el/done*(len(todo)-done):.0f}s)", flush=True)
    print(f"batch done: {done} structures in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
