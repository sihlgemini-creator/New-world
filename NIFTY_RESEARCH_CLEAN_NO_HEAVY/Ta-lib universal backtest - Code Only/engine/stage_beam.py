"""
Stages 3–5 — beam-search combination research (documented beam width B=300).

Representation: a combo = trigger cell stream + ordered filter cells.
A filter admits a trigger entry when the filter indicator's LAST signal
direction (strictly causal, at or before the entry bar) agrees.

Stage K takes the top-B surviving (K-1)-combos and extends each with EVERY
indicator in the active universe (top-3 cells per indicator, documented),
never a top-N indicator shortlist. Duplicate indicator names inside a combo
are skipped (multi-instance same-indicator cases were covered by Stage-2
self-pairs). Symmetric duplicates removed via canonical sorted cell tuple.

Every evaluated combo is logged with keep/reject reason.

Usage: python -m engine.stage_beam --stage 3 --workers 12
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
BEAM = 300
TOP_CELLS_EXT = 3
MIN_TRADES_ADV = 200          # documented advancement threshold (train)

STREAMS = {}
D1M = None


def init_worker():
    global STREAMS, D1M
    D1M = load_1m()
    for f in glob.glob(str(SIG / "cell_*.npz")):
        cid = int(os.path.basename(f)[5:-4])
        z = np.load(f)
        STREAMS[cid] = (z["idx"], z["dir"], z["sl"])


def apply_filter(entries, filt):
    ei, ed, es = entries
    fi, fd, _ = filt
    if len(fi) == 0 or len(ei) == 0:
        return None
    pos = np.searchsorted(fi, ei, side="right") - 1
    ok = pos >= 0
    if not ok.any():
        return None
    ld = np.zeros(len(ei), np.int8)
    ld[ok] = fd[pos[ok]]
    m = ok & (ld == ed)
    if not m.any():
        return None
    return ei[m], ed[m], es[m]


def eval_combo(trigger_id, filt_ids):
    if trigger_id not in STREAMS or any(f not in STREAMS for f in filt_ids):
        return None
    entries = STREAMS[trigger_id]
    for f in filt_ids:
        entries = apply_filter(entries, STREAMS[f])
        if entries is None or len(entries[0]) < 30:
            return None
    ei, ed, es = entries
    order = np.argsort(ei, kind="stable")
    d = D1M
    recs = simulate_intraday(
        d["o"], d["h"], d["l"], d["c"], d["minute"], d["day_id"],
        d["split_of_bar"], ei[order].astype(np.int64), ed[order].astype(np.int8),
        es[order].astype(np.float64), es[order].astype(np.float64).copy(),
        ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN, 0)
    m = metrics(recs)
    m["score"] = screen_score(m)
    return m


def run_extension(task):
    trig, filts, new_cell, new_name = task
    m = eval_combo(trig, tuple(sorted(filts | {new_cell})))
    if m is None or m.get("trades", 0) == 0:
        return {"trigger": trig, "filters": json.dumps(sorted(filts | {new_cell})),
                "added": new_name, "trades": 0,
                "reject_reason": "insufficient signal overlap"}
    m.update({"trigger": trig,
              "filters": json.dumps(sorted(filts | {new_cell})),
              "added": new_name})
    if m["trades"] < MIN_TRADES_ADV:
        m["reject_reason"] = f"trades<{MIN_TRADES_ADV}"
    return m


def stage_dir(k):
    d = ROOT / {3: "triple_results", 4: "four_way_results", 5: "five_way_results"}[k]
    d.mkdir(exist_ok=True)
    return d


def load_beam(k):
    """Return DataFrame of top-B combos from stage k-1 with trigger+filters."""
    if k == 3:
        df = pd.read_parquet(PAIRS / "stage2_merged.parquet")
        df = df[df["trades"] >= MIN_TRADES_ADV]
        # represent pair as trigger + filters:
        #   and      -> trigger = finer-tf cell, filter = other
        #   filt_ab  -> trigger = B, filter = A ; filt_ba -> opposite
        cells = pd.read_parquet(PAIRS / "cells.parquet")
        tf_of = dict(zip(cells["cell_id"], cells["tf"]))
        trig, filt = [], []
        for r in df.itertuples():
            if r.arch == "and":
                t, f = (r.cellA, r.cellB) if tf_of[r.cellA] <= tf_of[r.cellB] else (r.cellB, r.cellA)
            elif r.arch == "filt_ab":
                t, f = r.cellB, r.cellA
            else:
                t, f = r.cellA, r.cellB
            trig.append(int(t)); filt.append(json.dumps([int(f)]))
        df = df.assign(trigger=trig, filters=filt)
    else:
        df = pd.read_parquet(stage_dir(k - 1) / f"beam{k-1}.parquet")
    # canonical dedup on (trigger, filters)
    df = df.drop_duplicates(subset=["trigger", "filters"])
    df = df.sort_values("score", ascending=False).head(BEAM)
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    k = args.stage

    cells = pd.read_parquet(PAIRS / "cells.parquet")
    top_cells = (cells.sort_values("score", ascending=False)
                      .groupby("name", as_index=False).head(TOP_CELLS_EXT))
    cells_by_ind = {}
    for r in top_cells.to_dict("records"):
        cells_by_ind.setdefault(r["name"], []).append(int(r["cell_id"]))
    cell_ind = dict(zip(cells["cell_id"], cells["name"]))

    beam = load_beam(k)
    print(f"stage {k}: beam from stage {k-1}: {len(beam)} combos; "
          f"extending with {len(cells_by_ind)} indicators x {TOP_CELLS_EXT} cells")

    tasks = []
    for r in beam.itertuples():
        filts = set(json.loads(r.filters))
        inds_in = {cell_ind[r.trigger]} | {cell_ind[f] for f in filts}
        for name, cids in cells_by_ind.items():
            if name in inds_in:
                continue
            for cid in cids:
                tasks.append((int(r.trigger), filts, cid, name))
    out_path = stage_dir(k) / f"stage{k}_all.parquet"
    done_path = stage_dir(k) / f"stage{k}.done"
    print(f"stage {k}: extensions to evaluate: {len(tasks)}")
    if done_path.exists():
        print("already complete"); return
    t0 = time.time()
    rows = []
    with Pool(args.workers, initializer=init_worker) as pool:
        for i, m in enumerate(pool.imap_unordered(run_extension, tasks, chunksize=8)):
            rows.append(m)
            if (i + 1) % 20000 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(tasks)} ({el:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    surv = (df[df["trades"] >= MIN_TRADES_ADV]
            .drop_duplicates(subset=["trigger", "filters"])
            .sort_values("score", ascending=False).head(BEAM))
    surv.to_parquet(stage_dir(k) / f"beam{k}.parquet", index=False)
    done_path.write_text(json.dumps({
        "stage": k, "evaluated": len(df),
        "surviving": int((df['trades'] >= MIN_TRADES_ADV).sum()),
        "beam": len(surv), "seconds": time.time() - t0}, indent=1))
    print(f"stage {k} complete: evaluated={len(df)} beam={len(surv)} "
          f"in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
