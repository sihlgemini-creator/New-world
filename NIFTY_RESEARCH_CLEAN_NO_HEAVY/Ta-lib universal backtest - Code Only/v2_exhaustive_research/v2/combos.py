"""V2 Stages 3-5 — broad interaction-aware combination search (NO beam-300).

Model: combo = TRIGGER stream + K directional FILTERS (a filter passes when
its last signal direction at/before the trigger event matches the trigger
direction). This generalizes filt_ab to K filters and is the same auditable
model used for V1 finalists.

Method per level L in {3,4,5} (pre-registered, docs/11 §10/§13-15):
  1. parents = previous level results passing COMBO_GATE (threshold-based,
     NOT a fixed width): trades>=250, expectancy>0, PF>=1.05
  2. successive halving: per parent STRUCTURE keep top-6 instances by score
     (documented; only after the statistical gate)
  3. extend every surviving parent with EVERY indicator (all of them) x
     COMBO_EXT_CELLS stratified cells (evenly spaced in (tf,arch,params))
  4. evaluate on train split; log everything; resumable chunks

The trigger of a parent: for arch and/seq -> the finer-TF member stream;
for filt_ab -> sidB; filt_ba -> sidA. Parent filters = [other member(s)].

Usage: python -m v2.combos --level 3 --workers 6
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
D = None
SID2NAME = {}
SC = {}
SC_MAX = 400


EMPTY_F = np.empty(0, np.float64)
SID_MAP = {}


def load_stream(sid):
    sid = SID_MAP.get(sid, sid)
    if sid in SC:
        return SC[sid]
    if len(SC) >= SC_MAX:
        SC.clear()
    fn = config.STREAMS / f"{sid}.npz"
    if not fn.exists():
        SC[sid] = (EMPTY_I, EMPTY_D, EMPTY_F)
        return SC[sid]
    z = np.load(fn)
    SC[sid] = (z["idx"], z["dir"], z["sl"])
    return SC[sid]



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


def stratified_cells(df, k):
    df = df.sort_values(["tf", "arch", "params"]).reset_index(drop=True)
    if len(df) <= k:
        return df["sid"].tolist()
    idx = np.linspace(0, len(df) - 1, k).round().astype(int)
    return df.iloc[sorted(set(idx))]["sid"].tolist()


def init_worker():
    global D, SID2NAME, BYIND, SID2TF, SID_MAP
    D = load_1m()
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    cells = s1.reset_index(drop=True)
    SID_MAP.update(dict(zip(cells["config_id"], cells["sid"])))
    SID2NAME.update(dict(zip(cells["sid"], cells["name"])))
    SID2NAME.update(dict(zip(cells["config_id"], cells["name"])))
    tfmap = dict(zip(cells["sid"], cells["tf"]))
    tfmap.update(dict(zip(cells["config_id"], cells["tf"])))
    SID2TF.update(tfmap)
    BYIND = {nm: stratified_cells(g, config.COMBO_EXT_CELLS)
             for nm, g in cells.groupby("name")}


SID2TF = {}
BYIND = {}


def run_chunk(task):
    """task = list of parent dicts: {trigger, filters, structure}."""
    parents, level = task
    d = D
    rows = []
    for par in parents:
        trig = par["trigger"]
        pfilts = par["filters"]
        new_inds = par["extend_with"]   # list of indicator names
        for nm in new_inds:
            for sid in BYIND.get(nm, []):
                if sid == trig or sid in pfilts:
                    continue
                out = combo_entries(trig, pfilts + [sid])
                if out is None or len(out[0]) < 20:
                    continue
                ei, ed, es = out
                recs = sim_intra(d["o"], d["h"], d["l"], d["c"], d["minute"],
                                 d["day_id"], d["split_of_bar"], ei, ed, es,
                                 es, config.ENTRY_AFTER, config.ENTRY_CUTOFF,
                                 config.SQUAREOFF, 0, EMPTY_I, EMPTY_D,
                                 0, 0.0, 0.0, 0)
                m = metrics(recs)
                if m.get("trades", 0) < 20:
                    continue
                rows.append({"level": level, "trigger": trig,
                             "filters": json.dumps(sorted(pfilts + [sid])),
                             "trades": m["trades"],
                             "win_rate": m.get("win_rate"),
                             "expectancy": m.get("expectancy"),
                             "profit_factor": m.get("profit_factor"),
                             "max_dd": m.get("max_dd"),
                             "avg_points": m.get("avg_points"),
                             "score": score(m)})
    if rows:
        df = pd.DataFrame(rows)
        h = abs(hash(str(task[0][0]))) % 10**8
        df.to_parquet(config.COMBOS / f"cb_L{level}_{h}_{len(rows)}.parquet",
                      index=False)
    return len(rows)


def parents_for_level(level):
    """Gate + halving from previous level outputs."""
    if level == 3:
        files = glob.glob(str(config.PAIRS / "pv2_*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        g = df[(df["trades"] >= config.COMBO_GATE["min_trades"])
               & (df["expectancy"] > config.COMBO_GATE["min_expectancy"])
               & (df["profit_factor"] >= config.COMBO_GATE["min_pf"])]
        # halving: top-6 instances per structure
        g = g.sort_values("score", ascending=False)
        g = g.groupby(["indA", "indB"]).head(config.COMBO_KEEP_PER_PARENT)
        parents = []
        for r in g.itertuples():
            tfA, tfB = SID2TF.get(r.sidA, 20), SID2TF.get(r.sidB, 20)
            if r.arch == "filt_ab":
                trig, filts = r.sidB, [r.sidA]
            elif r.arch == "filt_ba":
                trig, filts = r.sidA, [r.sidB]
            else:  # and / seq_ab: finer TF triggers
                if tfA <= tfB:
                    trig, filts = r.sidA, [r.sidB]
                else:
                    trig, filts = r.sidB, [r.sidA]
            parents.append({"trigger": trig, "filters": filts,
                            "structure": f"{r.indA}+{r.indB}"})
        return parents
    prev = glob.glob(str(config.COMBOS / f"cb_L{level-1}_*.parquet"))
    if not prev:
        return []
    df = pd.concat([pd.read_parquet(f) for f in prev], ignore_index=True)
    g = df[(df["trades"] >= config.COMBO_GATE["min_trades"])
           & (df["expectancy"] > config.COMBO_GATE["min_expectancy"])
           & (df["profit_factor"] >= config.COMBO_GATE["min_pf"])]
    g = g.sort_values("score", ascending=False)
    g = g.groupby(["trigger", "filters"]).head(1)
    g = g.head(20000)  # global halving cap, pre-registered
    return [{"trigger": r.trigger, "filters": json.loads(r.filters),
             "structure": f"L{level-1}"} for r in g.itertuples()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=[3, 4, 5])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=4)
    args = ap.parse_args()
    s1 = pd.read_parquet(config.S1 / "s1_kept.parquet")
    cells = s1.reset_index(drop=True)
    names = sorted(cells["name"].unique())
    parents = parents_for_level(args.level)
    # attach the full extension list (ALL indicators)
    for p in parents:
        trig_name = s1.loc[(s1["sid"] == p["trigger"]) | (s1["config_id"] == p["trigger"]), "name"]
        used = set()
        if len(trig_name):
            used.add(trig_name.iloc[0])
        p["extend_with"] = [n for n in names if n not in used]
    print(f"level {args.level}: {len(parents)} parents after gate+halving, "
          f"extending with {len(names)} indicators")
    if not parents:
        return
    tasks = []
    for s in range(0, len(parents), args.chunk):
        tasks.append((parents[s:s + args.chunk], args.level))
    done = set()
    manifest = config.COMBOS / f"L{args.level}_tasks.json"
    done_file = config.COMBOS / f"L{args.level}_done.json"
    done_idx = set(json.load(open(done_file))) if done_file.exists() else set()
    todo = [t for i, t in enumerate(tasks) if i not in done_idx]
    print(f"chunks todo: {len(todo)} / {len(tasks)}")
    if not todo:
        return
    t0 = time.time()
    with Pool(args.workers, initializer=init_worker) as p:
        for i, n in enumerate(p.imap_unordered(
                run_chunk, todo, chunksize=1)):
            if (i + 1) % 10 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i+1}/{len(todo)} {el:.0f}s eta "
                      f"{el/(i+1)*(len(todo)-i-1):.0f}s", flush=True)
    # mark done indices
    json.dump(sorted(set(range(len(tasks)))),
              open(done_file, "w"))


if __name__ == "__main__":
    main()
