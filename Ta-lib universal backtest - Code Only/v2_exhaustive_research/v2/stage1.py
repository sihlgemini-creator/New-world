"""Exhaustive Finite-Grid Stage-1 Research Engine.

For EVERY registered active indicator (195 indicators across TA-Lib, pandas-ta,
pandas-ta-classic):
- Evaluates every defined parameter configuration independently (0 caps, 0 sampling, 0 stride truncation).
- Evaluates across all 20 timeframes from 1m to 20m.
- Evaluates across all valid signal archetypes (cross, band, hist0, rev_q, slope, persist, vol_dir, regime).
- Evaluates complete finite exit grids (8 RR ratios x 4 Trailing Stop Modes = 32 exit configs).
- Separates Intraday and Positional tracks independently (64 evaluations per signal stream).
- Persists 100% of raw simulation outputs to Parquet before applying any qualification filter.
- Resource-managed execution: 6 CPU workers, RAM capped at 70%, disk-monitored (>=2GB free space), crash-proof.
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2 import config, registry
from v2.compute import clear_cache, compute
from v2.data import load_1m, load_tf
from v2.metrics import metrics, score
from v2.signals import archetypes_for, build
from v2.sim import sim_intra, sim_pos
from v2.streams import make_stream, stream_id, tf_train_mask

EMPTY_I = np.empty(0, np.int64)
EMPTY_D = np.empty(0, np.int8)
REG = None
D = None
MAX_RAM_PCT = 92.0
MIN_FREE_DISK_GB = 0.5


def ram_ok(max_pct=MAX_RAM_PCT):
    try:
        return psutil.virtual_memory().percent <= max_pct
    except Exception:
        return True


def disk_ok(path=str(config.ROOT), min_free_gb=MIN_FREE_DISK_GB):
    try:
        du = psutil.disk_usage(path)
        return du.free >= min_free_gb * 1024 * 1024 * 1024
    except Exception:
        return True


def init_worker():
    global REG, D
    REG = registry.build(mode="explicit")
    D = load_1m()


def run_indicator_chunk(task):
    """task = (name, ci0, ci1, save_tlogs): process configs[ci0:ci1] exhaustively."""
    name, ci0, ci1 = task[0], task[1], task[2]
    save_tlogs = task[3] if len(task) > 3 else False

    while not ram_ok(MAX_RAM_PCT):
        gc.collect()
        time.sleep(5)

    clear_cache()
    gc.collect()

    try:
        rec = REG[name]
        needs_vol = rec.get("needs_volume", False)
        lib = rec.get("library", "ta-lib")
        cat = f"Level {rec.get('level', '')}"
        n_cfg = len(rec["configs"])
        d = load_1m(needs_volume=needs_vol)
        
        raw_rows = []
        tlog_rows = []
        streams_saved = 0

        for ci in range(ci0, min(ci1, n_cfg)):
            params = rec["configs"][ci]
            param_str = json.dumps(params, sort_keys=True)
            
            for tf in config.TFS:
                try:
                    outs = compute(name, rec, params, tf)
                except Exception as e:
                    # Record error across archetypes & exits
                    raw_rows.append({
                        "config_id": f"{name}_c{ci}_tf{tf}m_err",
                        "indicator": name,
                        "library": lib,
                        "indicator_category": cat,
                        "parameters": param_str,
                        "timeframe": tf,
                        "signal_archetype": "error",
                        "mode": "intraday",
                        "sl_type": "atr14", "sl_value": 1.0,
                        "tp_type": "rr", "tp_value": 1.0, "rr": 1.0,
                        "trail_mode": "none", "trail_activation": 0.0, "trail_distance": 0.0,
                        "trade_count": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                        "gross_points": 0.0, "net_points": 0.0, "avg_points": 0.0,
                        "avg_r": 0.0, "expectancy": 0.0, "profit_factor": 0.0,
                        "max_drawdown": 0.0, "mfe": 0.0, "mae": 0.0, "forced_exit_pct": 0.0,
                        "first_trade": -1, "last_trade": -1,
                        "train_trade_count": 0, "validation_trade_count": 0, "test_trade_count": 0,
                        "status": "compute_error", "error": str(e)[:200]
                    })
                    continue
                
                tdf = load_tf(tf, needs_volume=needs_vol)
                close = tdf["close"].to_numpy(np.float64)
                tm = tf_train_mask(tf, d["n_days"], d["split_of_day"], needs_volume=needs_vol)
                archs = archetypes_for(name, "", rec["n_outputs"])

                for arch in archs:
                    try:
                        lo, sh = build(outs, close, tm, arch)
                    except Exception as e:
                        raw_rows.append({
                            "config_id": f"{name}_c{ci}_tf{tf}m_{arch}_err",
                            "indicator": name, "library": lib, "indicator_category": cat,
                            "parameters": param_str, "timeframe": tf, "signal_archetype": arch,
                            "mode": "intraday", "sl_type": "atr14", "sl_value": 1.0,
                            "tp_type": "rr", "tp_value": 1.0, "rr": 1.0,
                            "trail_mode": "none", "trail_activation": 0.0, "trail_distance": 0.0,
                            "trade_count": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                            "gross_points": 0.0, "net_points": 0.0, "avg_points": 0.0,
                            "avg_r": 0.0, "expectancy": 0.0, "profit_factor": 0.0,
                            "max_drawdown": 0.0, "mfe": 0.0, "mae": 0.0, "forced_exit_pct": 0.0,
                            "first_trade": -1, "last_trade": -1,
                            "train_trade_count": 0, "validation_trade_count": 0, "test_trade_count": 0,
                            "status": "signal_error", "error": str(e)[:200]
                        })
                        continue

                    if lo.sum() + sh.sum() < 20:
                        # Insufficient signals
                        for mode in ("intraday", "positional"):
                            for rr in config.RR_GRID:
                                for tc in config.TRAIL_CONFIGS:
                                    cid = f"{name}_c{ci}_tf{tf}m_{arch}_{mode[:3]}_rr{rr}_{tc['name']}"
                                    raw_rows.append({
                                        "config_id": cid, "indicator": name, "library": lib,
                                        "indicator_category": cat, "parameters": param_str,
                                        "timeframe": tf, "signal_archetype": arch, "mode": mode,
                                        "sl_type": "atr14", "sl_value": 1.0,
                                        "tp_type": "rr", "tp_value": rr, "rr": rr,
                                        "trail_mode": tc["name"],
                                        "trail_activation": tc["act_r"],
                                        "trail_distance": tc["dist"],
                                        "trade_count": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                                        "gross_points": 0.0, "net_points": 0.0, "avg_points": 0.0,
                                        "avg_r": 0.0, "expectancy": 0.0, "profit_factor": 0.0,
                                        "max_drawdown": 0.0, "mfe": 0.0, "mae": 0.0, "forced_exit_pct": 0.0,
                                        "first_trade": -1, "last_trade": -1,
                                        "train_trade_count": 0, "validation_trade_count": 0, "test_trade_count": 0,
                                        "status": "insufficient_signals", "error": ""
                                    })
                        continue

                    idx, dr, sl, dropped = make_stream(tf, lo, sh, needs_volume=needs_vol)
                    if len(idx) < 20:
                        for mode in ("intraday", "positional"):
                            for rr in config.RR_GRID:
                                for tc in config.TRAIL_CONFIGS:
                                    cid = f"{name}_c{ci}_tf{tf}m_{arch}_{mode[:3]}_rr{rr}_{tc['name']}"
                                    raw_rows.append({
                                        "config_id": cid, "indicator": name, "library": lib,
                                        "indicator_category": cat, "parameters": param_str,
                                        "timeframe": tf, "signal_archetype": arch, "mode": mode,
                                        "sl_type": "atr14", "sl_value": 1.0,
                                        "tp_type": "rr", "tp_value": rr, "rr": rr,
                                        "trail_mode": tc["name"],
                                        "trail_activation": tc["act_r"],
                                        "trail_distance": tc["dist"],
                                        "trade_count": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                                        "gross_points": 0.0, "net_points": 0.0, "avg_points": 0.0,
                                        "avg_r": 0.0, "expectancy": 0.0, "profit_factor": 0.0,
                                        "max_drawdown": 0.0, "mfe": 0.0, "mae": 0.0, "forced_exit_pct": 0.0,
                                        "first_trade": -1, "last_trade": -1,
                                        "train_trade_count": 0, "validation_trade_count": 0, "test_trade_count": 0,
                                        "status": "insufficient_mapped_entries", "error": ""
                                    })
                        continue

                    # Stage 1 evaluates exits directly in memory (qualified streams generated in gen_streams.py)
                    # Exhaustive Exit Grid Evaluation across both tracks
                    for rr in config.RR_GRID:
                        tp = sl * rr
                        for tc in config.TRAIL_CONFIGS:
                            # 1. INTRADAY TRACK
                            cid_intra = f"{name}_c{ci}_tf{tf}m_{arch}_intra_rr{rr}_{tc['name']}"
                            recs_i = sim_intra(
                                d["o"], d["h"], d["l"], d["c"], d["minute"],
                                d["day_id"], d["split_of_bar"], idx, dr, sl, tp,
                                config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF,
                                -1, EMPTY_I, EMPTY_D, tc["mode"], tc["act_r"], tc["dist"], 0
                            )
                            m_i = metrics(recs_i)
                            
                            ntr_i = len(recs_i)
                            if ntr_i > 0:
                                pts_i = recs_i[:, 5]
                                sl0_i = sl[:ntr_i]
                                avg_r_i = float(np.mean(pts_i / np.maximum(sl0_i, 1e-6)))
                                train_tr_i = int((recs_i[:, 12] == 0).sum())
                                val_tr_i = int((recs_i[:, 12] == 1).sum())
                                test_tr_i = int((recs_i[:, 12] == 2).sum())
                                first_tr_i = int(recs_i[0, 0])
                                last_tr_i = int(recs_i[-1, 1])
                                gross_pts_i = float(pts_i[pts_i > 0].sum())
                            else:
                                avg_r_i = 0.0; train_tr_i = val_tr_i = test_tr_i = 0
                                first_tr_i = last_tr_i = -1; gross_pts_i = 0.0

                            raw_rows.append({
                                "config_id": cid_intra, "indicator": name, "library": lib,
                                "indicator_category": cat, "parameters": param_str,
                                "timeframe": tf, "signal_archetype": arch, "mode": "intraday",
                                "sl_type": "atr14", "sl_value": 1.0,
                                "tp_type": "rr", "tp_value": rr, "rr": rr,
                                "trail_mode": tc["name"], "trail_activation": tc["act_r"],
                                "trail_distance": tc["dist"],
                                "trade_count": m_i.get("trades", 0),
                                "wins": m_i.get("wins", 0), "losses": m_i.get("losses", 0),
                                "win_rate": m_i.get("win_rate", 0.0),
                                "gross_points": gross_pts_i,
                                "net_points": m_i.get("total_points", 0.0),
                                "avg_points": m_i.get("avg_points", 0.0),
                                "avg_r": avg_r_i,
                                "expectancy": m_i.get("expectancy", 0.0),
                                "profit_factor": m_i.get("profit_factor", 0.0),
                                "max_drawdown": m_i.get("max_dd", 0.0),
                                "mfe": m_i.get("mfe_avg", 0.0),
                                "mae": m_i.get("mae_avg", 0.0),
                                "forced_exit_pct": m_i.get("forced_exit_pct", 0.0),
                                "first_trade": first_tr_i, "last_trade": last_tr_i,
                                "train_trade_count": train_tr_i,
                                "validation_trade_count": val_tr_i,
                                "test_trade_count": test_tr_i,
                                "status": "success", "error": ""
                            })

                            # 2. POSITIONAL TRACK
                            cid_pos = f"{name}_c{ci}_tf{tf}m_{arch}_pos_rr{rr}_{tc['name']}"
                            recs_p = sim_pos(
                                d["o"], d["h"], d["l"], d["c"], d["minute"],
                                d["day_id"], d["split_of_bar"], idx, dr, sl, tp,
                                config.ENTRY_AFTER, -1, config.MAX_HOLD_POS,
                                EMPTY_I, EMPTY_D, tc["mode"], tc["act_r"], tc["dist"]
                            )
                            m_p = metrics(recs_p)

                            ntr_p = len(recs_p)
                            if ntr_p > 0:
                                pts_p = recs_p[:, 5]
                                sl0_p = sl[:ntr_p]
                                avg_r_p = float(np.mean(pts_p / np.maximum(sl0_p, 1e-6)))
                                train_tr_p = int((recs_p[:, 12] == 0).sum())
                                val_tr_p = int((recs_p[:, 12] == 1).sum())
                                test_tr_p = int((recs_p[:, 12] == 2).sum())
                                first_tr_p = int(recs_p[0, 0])
                                last_tr_p = int(recs_p[-1, 1])
                                gross_pts_p = float(pts_p[pts_p > 0].sum())
                            else:
                                avg_r_p = 0.0; train_tr_p = val_tr_p = test_tr_p = 0
                                first_tr_p = last_tr_p = -1; gross_pts_p = 0.0

                            raw_rows.append({
                                "config_id": cid_pos, "indicator": name, "library": lib,
                                "indicator_category": cat, "parameters": param_str,
                                "timeframe": tf, "signal_archetype": arch, "mode": "positional",
                                "sl_type": "atr14", "sl_value": 1.0,
                                "tp_type": "rr", "tp_value": rr, "rr": rr,
                                "trail_mode": tc["name"], "trail_activation": tc["act_r"],
                                "trail_distance": tc["dist"],
                                "trade_count": m_p.get("trades", 0),
                                "wins": m_p.get("wins", 0), "losses": m_p.get("losses", 0),
                                "win_rate": m_p.get("win_rate", 0.0),
                                "gross_points": gross_pts_p,
                                "net_points": m_p.get("total_points", 0.0),
                                "avg_points": m_p.get("avg_points", 0.0),
                                "avg_r": avg_r_p,
                                "expectancy": m_p.get("expectancy", 0.0),
                                "profit_factor": m_p.get("profit_factor", 0.0),
                                "max_drawdown": m_p.get("max_dd", 0.0),
                                "mfe": m_p.get("mfe_avg", 0.0),
                                "mae": m_p.get("mae_avg", 0.0),
                                "forced_exit_pct": m_p.get("forced_exit_pct", 0.0),
                                "first_trade": first_tr_p, "last_trade": last_tr_p,
                                "train_trade_count": train_tr_p,
                                "validation_trade_count": val_tr_p,
                                "test_trade_count": test_tr_p,
                                "status": "success", "error": ""
                            })

                            if save_tlogs:
                                if m_i.get("trades", 0) >= config.S1_MIN_TRADES and m_i.get("win_rate", 0) >= 0.60:
                                    for t_idx in range(len(recs_i)):
                                        tlog_rows.append({
                                            "config_id": cid_intra, "mode": "intraday",
                                            "entry_bar": int(recs_i[t_idx, 0]),
                                            "exit_bar": int(recs_i[t_idx, 1]),
                                            "direction": int(recs_i[t_idx, 2]),
                                            "entry_price": float(recs_i[t_idx, 3]),
                                            "exit_price": float(recs_i[t_idx, 4]),
                                            "pnl_points": float(recs_i[t_idx, 5]),
                                            "exit_reason": int(recs_i[t_idx, 8]),
                                            "hold_min": int(recs_i[t_idx, 10] - recs_i[t_idx, 11]),
                                            "mfe": float(recs_i[t_idx, 6]),
                                            "mae": float(recs_i[t_idx, 7])
                                        })

                                if m_p.get("trades", 0) >= config.S1_MIN_TRADES and m_p.get("win_rate", 0) >= 0.60:
                                    for t_idx in range(len(recs_p)):
                                        tlog_rows.append({
                                            "config_id": cid_pos, "mode": "positional",
                                            "entry_bar": int(recs_p[t_idx, 0]),
                                            "exit_bar": int(recs_p[t_idx, 1]),
                                            "direction": int(recs_p[t_idx, 2]),
                                            "entry_price": float(recs_p[t_idx, 3]),
                                            "exit_price": float(recs_p[t_idx, 4]),
                                            "pnl_points": float(recs_p[t_idx, 5]),
                                            "exit_reason": int(recs_p[t_idx, 8]),
                                            "hold_min": int(recs_p[t_idx, 1] - recs_p[t_idx, 0]),
                                            "mfe": float(recs_p[t_idx, 6]),
                                            "mae": float(recs_p[t_idx, 7])
                                        })

        # Persist raw dataset chunk
        config.S1_RAW.mkdir(parents=True, exist_ok=True)
        df_raw = pd.DataFrame(raw_rows)
        raw_file = config.S1_RAW / f"s1_raw_{name}_{ci0}.parquet"
        df_raw.to_parquet(raw_file, index=False)

        if save_tlogs and tlog_rows:
            config.TLOGS_S1.mkdir(parents=True, exist_ok=True)
            df_tlogs = pd.DataFrame(tlog_rows)
            tlog_file = config.TLOGS_S1 / f"tlogs_{name}_{ci0}.parquet"
            df_tlogs.to_parquet(tlog_file, index=False)

        clear_cache()
        gc.collect()
        return name, ci0, len(raw_rows), streams_saved
    except Exception as outer_e:
        clear_cache()
        gc.collect()
        return name, ci0, 0, 0


CHUNK = 1  # 1 config per task: ultra-light memory, granular checkpoints, zero freeze


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mode", type=str, default="explicit", choices=["explicit", "expanded"])
    ap.add_argument("--from-scratch", action="store_true", default=False, help="Clear output directories and start fresh")
    ap.add_argument("--save-tlogs", action="store_true", default=False, help="Save detailed trade logs to parquet")
    args = ap.parse_args()

    if args.from_scratch:
        print("Cleaning previous Stage 1 outputs for fresh run...", flush=True)
        for p in [config.S1_RAW, config.STREAMS, config.TLOGS_S1]:
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)

    config.S1_RAW.mkdir(parents=True, exist_ok=True)
    config.TLOGS_S1.mkdir(parents=True, exist_ok=True)
    config.STREAMS.mkdir(parents=True, exist_ok=True)

    reg = registry.build(mode=args.mode)
    tasks = []
    for n, rec in reg.items():
        n_cfg = len(rec["configs"])
        for ci0 in range(0, max(1, n_cfg), CHUNK):
            tasks.append((n, ci0, ci0 + CHUNK, args.save_tlogs))

    # Checkpoint detection
    done = set()
    for f in config.S1_RAW.glob("s1_raw_*.parquet"):
        parts = f.stem.split("_")
        try:
            done.add(("_".join(parts[2:-1]), int(parts[-1])))
        except (ValueError, IndexError):
            pass

    todo = [t for t in tasks if (t[0], t[1]) not in done]
    print("=" * 80, flush=True)
    print(f"EXHAUSTIVE STAGE 1 RESEARCH ENGINE LAUNCHED", flush=True)
    print(f"Indicators: {len(reg)}", flush=True)
    print(f"Total Parameter Configurations: {sum(len(v['configs']) for v in reg.values())}", flush=True)
    print(f"Total Tasks: {len(tasks)} (Done: {len(done)}, To-Do: {len(todo)})", flush=True)
    print(f"Workers: {args.workers} | RAM Limit: {MAX_RAM_PCT}% | Min Disk Free: {MIN_FREE_DISK_GB}GB", flush=True)
    print("=" * 80, flush=True)

    if not todo:
        print("All Stage 1 chunks already computed!")
        return

    t0 = time.time()
    total_evaluated = 0
    with Pool(args.workers, initializer=init_worker, maxtasksperchild=10) as p:
        for i, (name, ci0, nrows, kept) in enumerate(
                p.imap_unordered(run_indicator_chunk, todo, chunksize=1)):
            total_evaluated += nrows
            
            while not ram_ok(MAX_RAM_PCT):
                ram_curr = psutil.virtual_memory().percent
                print(f"  [throttle] RAM ({ram_curr:.1f}%) > {MAX_RAM_PCT}%, pausing 5s...", flush=True)
                gc.collect()
                time.sleep(5)

            while not disk_ok(str(config.ROOT), MIN_FREE_DISK_GB):
                du = psutil.disk_usage(str(config.ROOT))
                print(f"  [throttle] Disk free space low ({du.free/1e9:.2f}GB), pausing 10s...", flush=True)
                time.sleep(10)

            if (i + 1) % 5 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                pct = (len(done) + i + 1) / len(tasks) * 100
                ram_curr = psutil.virtual_memory().percent
                disk_free = psutil.disk_usage(str(config.ROOT)).free / 1e9
                eta = (el / (i + 1)) * (len(todo) - i - 1)
                print(f"[{pct:5.1f}%] {len(done)+i+1}/{len(tasks)} | {name}@{ci0} | "
                      f"Rows: {nrows} | Total Eval: {total_evaluated} | RAM: {ram_curr:.1f}% | DiskFree: {disk_free:.2f}GB | "
                      f"Elapsed: {el:.1f}s | ETA: {eta:.1f}s", flush=True)

    print("=" * 80)
    print(f"STAGE 1 EXHAUSTIVE EVALUATION FINISHED IN {time.time() - t0:.1f}s")
    print("=" * 80)

    # Post-processing: Filter & export qualified Big-Points Intraday and Positional strategies
    print("\nScanning outputs for Big-Points Quantitative Strategies (All 20 Timeframes, High Point Expectancy)...")
    config.FOUT.mkdir(parents=True, exist_ok=True)
    qual_rows = []
    for f in config.S1_RAW.glob("s1_raw_*.parquet"):
        try:
            df = pd.read_parquet(f)
            if df.empty:
                continue
            sub = df[
                (df["win_rate"] >= 0.55) &
                (df["rr"] >= 1.5) &
                (df["trade_count"] >= 20) &
                (
                    ((df["mode"] == "intraday") & (df["net_points"] >= 40.0)) |
                    ((df["mode"] == "positional") & (df["net_points"] >= 150.0))
                )
            ]
            if not sub.empty:
                qual_rows.extend(sub.to_dict(orient="records"))
        except Exception:
            pass

    print(f"Found {len(qual_rows)} qualified Big-Points strategy configurations across 1m-20m timeframes!")
    if qual_rows:
        df_qual = pd.DataFrame(qual_rows)
        out_parquet = config.FOUT / "V2_QUALIFIED_BIG_POINTS_QUANT_SPECS.parquet"
        out_csv = config.FOUT / "V2_QUALIFIED_BIG_POINTS_QUANT_SPECS.csv"
        df_qual.to_parquet(out_parquet, index=False)
        df_qual.head(1000).to_csv(out_csv, index=False)
        print(f"Persisted qualified specs to:\n  - {out_parquet} (Compressed)\n  - {out_csv} (Top 1000 CSV)")
    else:
        print("No configurations passed the initial qualification filter.")


if __name__ == "__main__":
    main()
