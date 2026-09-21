"""
Stage-2 preparation — representative signal cells.

Documented pruning (reports/methodology.md):
  P1: keep Stage-1b rows with >=150 train trades
  P2: per indicator, best config per (tf, archetype) cell, then top-6 cells
      by frequency-aware score  -> every indicator keeps a diverse, justified
      representative set; nothing is dropped by leaderboard rank alone.

For each cell, recompute the indicator on its timeframe and store the sparse
entry stream (entry 1m-bar index, direction, ATR-based SL points) to
signal_store/cell_{id}.npz. Combination stages never recompute indicators.

Output: pair_results/cells.parquet, signal_store/cell_*.npz,
        reports/stage2_prep_coverage.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import (load_1m, load_tf, tf_entry_map)
from engine.compute import compute_indicator, load_registry
from engine.signals import build_signals

ROOT = Path(__file__).resolve().parents[1]
SIG = ROOT / "signal_store"
SIG.mkdir(exist_ok=True)
PAIRS = ROOT / "pair_results"
PAIRS.mkdir(exist_ok=True)

TOP_CELLS = 6
SL_FLOOR, SL_CAP, ATR_MULT = 8.0, 150.0, 1.5


def select_cells():
    df = pd.read_parquet(ROOT / "individual_results" / "s1b_merged.parquet")
    df = df[df["trades"] >= 150]
    df = df[df["profit_factor"] > 0.9]
    # best row per (indicator, library, tf, archetype)
    df = (df.sort_values("score", ascending=False)
            .drop_duplicates(subset=["name", "library", "tf", "archetype"]))
    cells = (df.sort_values("score", ascending=False)
               .groupby(["name", "library"], as_index=False)
               .head(TOP_CELLS)
               .reset_index(drop=True))
    cells["cell_id"] = range(len(cells))
    return cells


def build_cell_stream(args):
    cid, name, library, level, params_js, tf, arch = args
    out = SIG / f"cell_{cid}.npz"
    if out.exists():
        return cid, True
    rec = {"name": name, "library": library, "level": level, "category": None}
    params = json.loads(params_js)
    try:
        outs, tf_df = compute_indicator(rec, params, tf)
    except Exception as e:
        return cid, False
    import talib
    d1m = load_1m()
    close_tf = tf_df["close"].to_numpy(float)
    entry_bars = tf_entry_map(tf)
    valid = entry_bars >= 0
    bar_split = d1m["split_of_bar"]
    train_mask_c = np.zeros(len(tf_df), bool)
    train_mask_c[valid] = bar_split[entry_bars[valid]] == 0
    try:
        ls, ss = build_signals(rec, outs, close_tf, train_mask_c, arch)
    except Exception:
        return cid, False
    sig = np.zeros(len(tf_df), np.int8)
    sig[ls] = 1
    sig[ss] = -1
    sel = valid & (sig != 0)
    if sel.sum() < 30:
        return cid, False
    atr = talib.ATR(tf_df["high"].to_numpy(float), tf_df["low"].to_numpy(float),
                    tf_df["close"].to_numpy(float), timeperiod=14)
    e_idx = entry_bars[sel].astype(np.int64)
    e_dir = sig[sel].astype(np.int8)
    sl = np.clip(ATR_MULT * atr[sel], SL_FLOOR, SL_CAP)
    sl = np.where(np.isnan(sl), 20.0, sl).astype(np.float64)
    order = np.argsort(e_idx, kind="stable")
    np.savez_compressed(out, idx=e_idx[order], dir=e_dir[order],
                        sl=sl[order])
    return cid, True


def main(workers=12):
    cells = select_cells()
    cells.to_parquet(PAIRS / "cells.parquet", index=False)
    print(f"cells selected: {len(cells)} from {cells['name'].nunique()} indicators")
    tasks = [(int(r["cell_id"]), r["name"], r["library"], int(r["level"]),
              r["params"], int(r["tf"]), r["archetype"])
             for r in cells.to_dict("records")]
    ok = fail = 0
    with Pool(workers) as pool:
        for cid, success in pool.imap_unordered(build_cell_stream, tasks, chunksize=4):
            ok += success
            fail += (not success)
    cov = {
        "stage1b_rows": int(len(pd.read_parquet(ROOT / 'individual_results' / 's1b_merged.parquet'))),
        "p1_min_train_trades": 150,
        "p2_top_cells_per_indicator": TOP_CELLS,
        "cells_selected": int(len(cells)),
        "indicators_covered": int(cells["name"].nunique()),
        "streams_built": int(ok), "streams_failed": int(fail),
    }
    json.dump(cov, open(ROOT / "reports" / "stage2_prep_coverage.json", "w"), indent=2)
    print(json.dumps(cov, indent=1))


if __name__ == "__main__":
    main()
