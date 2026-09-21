"""V2 Stage 2 — full structural pair research with joint cell coverage.

- Universe: ALL unordered indicator pairs (incl. same-indicator pairs) over
  indicators with >=1 persisted stream.
- Per structure: BOTH sides contribute up to PAIR_CELLS_PER_SIDE cells chosen
  by STRATIFIED coverage sampling (evenly spaced over (tf, arch, params)
  order) — never score-ranked (docs/11 §11). Joint = every cell-A x cell-B.
- Architectures: and / filt_ab / filt_ba / seq_ab (+ seq_ba non-self).
  seq_ab: A event same direction within last SEQ_WIN 1m bars before B event.
- Train-split sim, fixed RR 1:1, no trailing. Full eval log, resumable chunks.

Usage: python -m v2.pairs --workers 6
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
from v2 import config
from v2.data import load_1m
from v2.metrics import metrics, score
from v2.sim import sim_intra

EMPTY_I = np.empty(0, np.int64)
EMPTY_D = np.empty(0, np.int8)
EMPTY_F = np.empty(0, np.float64)
SEQ_WIN = 10          # sequential confirmation window (1m bars), pre-registered
CELLS = None
D = None
_SCACHE = {}
_SCACHE_MAX = 400   # ~400 streams x <=0.5 MB raw = bounded worker RAM


def load_stream(sid):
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



def stratified_cells(df, k):
    """Evenly spaced cells over (tf, arch, params) order — coverage, not score."""
    df = df.sort_values(["tf", "arch", "params"]).reset_index(drop=True)
    if len(df) <= k:
        return df
    idx = np.linspace(0, len(df) - 1, k).round().astype(int)
    return df.iloc[sorted(set(idx))]


def init_worker():
    global CELLS, D, BY_IND, CELLS_IND
    D = load_1m()
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    cells = s1.reset_index(drop=True)
    CELLS = cells
    BY_IND = {}
    for nm, g in cells.groupby("name"):
        BY_IND[nm] = stratified_cells(g, config.PAIR_CELLS_PER_SIDE)
    CELLS_IND = sorted(BY_IND)


def c_and(A, B):
    ia, da, sa = A; ib, db, sb = B
    common, ax, bx = np.intersect1d(ia, ib, return_indices=True)
    if len(common) == 0:
        return None
    d = da[ax]; m = d == db[bx]
    if not m.any():
        return None
    return common[m], d[m], np.minimum(sa[ax][m], sb[bx][m])


def c_filt(F, T):
    fi, fd, fs = F; ti, td, ts = T
    if len(fi) == 0 or len(ti) == 0:
        return None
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


def c_seq(A, T, win=SEQ_WIN):
    """Sequential: trigger T fires; require A event same direction within the
    last `win` 1m bars (strictly before T's entry bar)."""
    ai, ad, _ = A; ti, td, ts = T
    if len(ai) == 0 or len(ti) == 0:
        return None
    pos = np.searchsorted(ai, ti, side="left") - 1
    ok = pos >= 0
    if not ok.any():
        return None
    p = np.clip(pos, 0, len(ai) - 1)
    m = ok & (ad[p] == td) & ((ti - ai[p]) <= win) & (ai[p] < ti)
    if not m.any():
        return None
    return ti[m], td[m], ts[m]


def run_chunk(task):
    """task = (struct_idx_list,) over prebuilt structure list."""
    structs, = task
    d = D
    rows = []
    for ia, ib, self_pair in structs:
        na, nb = CELLS_IND[ia], CELLS_IND[ib]
        ca = BY_IND.get(na); cb = BY_IND.get(nb)
        if ca is None or cb is None:
            continue
        for _, ra in ca.iterrows():
            A = load_stream(ra["sid"])
            for _, rb in cb.iterrows():
                if self_pair and rb["sid"] <= ra["sid"]:
                    continue
                B = load_stream(rb["sid"])
                archs = ("and", "filt_ab", "filt_ba", "seq_ab") if not self_pair \
                    else ("and", "filt_ab", "seq_ab")
                for arch in archs:
                    if arch == "and":
                        out = c_and(A, B)
                    elif arch == "filt_ab":
                        out = c_filt(A, B)
                    elif arch == "filt_ba":
                        out = c_filt(B, A)
                    else:
                        out = c_seq(A, B)
                    if out is None or len(out[0]) < 20:
                        continue
                    ei, ed, es = out
                    recs = sim_intra(d["o"], d["h"], d["l"], d["c"],
                                     d["minute"], d["day_id"],
                                     d["split_of_bar"], ei, ed, es, es,
                                     config.ENTRY_AFTER, config.ENTRY_CUTOFF,
                                     config.SQUAREOFF, 0, EMPTY_I, EMPTY_D,
                                     0, 0.0, 0.0, 0)
                    m = metrics(recs)
                    if m.get("trades", 0) < 20:
                        continue
                    rows.append({"indA": na, "indB": nb,
                                 "self_pair": self_pair,
                                 "sidA": ra["sid"], "sidB": rb["sid"],
                                 "arch": arch, "trades": m["trades"],
                                 "win_rate": m.get("win_rate"),
                                 "expectancy": m.get("expectancy"),
                                 "profit_factor": m.get("profit_factor"),
                                 "max_dd": m.get("max_dd"),
                                 "avg_points": m.get("avg_points"),
                                 "avg_hold_min": m.get("avg_hold_min"),
                                 "score": score(m)})
    if rows:
        df = pd.DataFrame(rows)
        fn = config.PAIRS / f"pv2_{structs[0][0]}_{structs[-1][0]}_{len(structs)}.parquet"
        df.to_parquet(fn, index=False)
    return len(rows)


BY_IND = {}
CELLS_IND = []


def build_structures():
    global BY_IND, CELLS_IND
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    cells = s1.reset_index(drop=True)
    for nm, g in cells.groupby("name"):
        BY_IND[nm] = stratified_cells(g, config.PAIR_CELLS_PER_SIDE)
    names = sorted(BY_IND)
    CELLS_IND = names
    structs = []
    for i, a in enumerate(names):
        for j in range(i, len(names)):
            structs.append((i, j, i == j))
    return structs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=12,
                    help="structures per task (each task finishes in minutes)")
    args = ap.parse_args()
    structs = build_structures()
    print(f"structures: {len(structs)} over {len(CELLS_IND)} indicators")
    tasks, todo = [], []
    for s in range(0, len(structs), args.chunk):
        tasks.append((structs[s:s + args.chunk],))
    for t in tasks:
        stcs = t[0]
        fn = config.PAIRS / f"pv2_{stcs[0][0]}_{stcs[-1][0]}_{len(stcs)}.parquet"
        if not fn.exists():
            todo.append(t)
    print(f"chunks todo: {len(todo)} / {len(tasks)}")
    if not todo:
        return
    t0 = time.time()
    with Pool(args.workers, initializer=init_worker) as p:
        for i, n in enumerate(p.imap_unordered(run_chunk, todo, chunksize=1)):
            if (i + 1) % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i+1}/{len(todo)} chunks {el:.0f}s "
                      f"eta {el/(i+1)*(len(todo)-i-1):.0f}s", flush=True)


if __name__ == "__main__":
    main()
