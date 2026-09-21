"""Generate pre-computed .npz stream files for Stage 2 & Stage 3 pipeline.

Computes 1m entry events (idx, dir, sl) for all unique qualified indicator/param/tf/arch combinations.
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2 import config, compute, registry, signals, streams
from v2.data import load_1m, load_tf

D = None
REG = None


def stream_id(name, params, tf, arch):
    s = json.dumps({"n": name, "p": params, "tf": tf, "a": arch},
                   sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def init_worker():
    global D, REG
    D = load_1m()
    REG = registry.build("explicit")


def process_item(item):
    """item = (name, params_str, tf, arch, sid)"""
    name, params_str, tf, arch, sid = item
    out_file = config.STREAMS / f"{sid}.npz"
    if out_file.exists():
        return 0

    try:
        rec = REG[name]
        params = json.loads(params_str) if isinstance(params_str, str) else params_str
        outs = compute.compute(name, rec, params, tf)
        tdf = load_tf(tf)
        close = tdf["close"].to_numpy(np.float64)
        tm = streams.tf_train_mask(tf, D["n_days"], D["split_of_day"])

        lo, sh = signals.build(outs, close, tm, arch)
        idx, dr, sl, dropped = streams.make_stream(tf, lo, sh)

        config.STREAMS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_file, idx=idx, dir=dr, sl=sl)
        return 1
    except Exception as e:
        print(f"Error processing {sid}: {e}")
        pass
    return 0


def main():
    print("=" * 80)
    print("PRE-GENERATING QUALIFIED SIGNAL STREAMS FOR STAGE 2 & 3")
    print("=" * 80)

    s1_path = config.S1 / "s1_kept.parquet"
    if not s1_path.exists():
        print("Error: s1_kept.parquet not found!")
        return

    df = pd.read_parquet(s1_path)
    print(f"Loaded s1_kept.parquet ({len(df)} total qualified setups)")

    items = []
    seen = set()
    for row in df[["indicator", "parameters", "timeframe", "signal_archetype"]].drop_duplicates().itertuples():
        name, params_str, tf, arch = row.indicator, row.parameters, row.timeframe, row.signal_archetype
        sid = stream_id(name, params_str, tf, arch)
        if sid not in seen:
            seen.add(sid)
            items.append((name, params_str, tf, arch, sid))

    print(f"Unique streams to generate: {len(items)}")

    # Update s1_kept.parquet with exact sha1 stream IDs
    df["sid"] = df.apply(lambda r: stream_id(r["indicator"], r["parameters"], r["timeframe"], r["signal_archetype"]), axis=1)
    df.to_parquet(s1_path, index=False)
    print(f"Updated s1_kept.parquet with sha1 stream IDs.")

    # Check how many already exist
    todo = [it for it in items if not (config.STREAMS / f"{it[4]}.npz").exists()]
    print(f"Streams remaining to calculate: {len(todo)} / {len(items)}")

    if not todo:
        print("All streams already generated!")
        return

    t0 = time.time()
    n_created = 0
    with Pool(6, initializer=init_worker) as p:
        for i, res in enumerate(p.imap_unordered(process_item, todo, chunksize=10)):
            n_created += res
            if (i + 1) % 500 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                pct = (i + 1) / len(todo) * 100
                rate = (i + 1) / el if el > 0 else 0
                eta = (len(todo) - i - 1) / rate if rate > 0 else 0
                print(f"  [{pct:5.1f}%] {i+1}/{len(todo)} streams | Created: {n_created} | Elapsed: {el:.1f}s | ETA: {eta:.1f}s", flush=True)

    print("=" * 80)
    print(f"STREAM GENERATION COMPLETED IN {time.time() - t0:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
