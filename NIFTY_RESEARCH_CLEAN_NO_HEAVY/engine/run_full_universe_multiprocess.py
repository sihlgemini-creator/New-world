"""
Multi-Process Full Universe Strategy Discovery Engine
======================================================
Evaluates NIFTY and BANK NIFTY across:
- Depths 1, 2, 3, 4, 5 without hidden structural pruning
- Timeframes 1m through 20m
- Full 5.5-Year Continuous Horizon
- 44 Atomic Features across 5 families
- Parallel execution across CPU workers
- Fixed dynamic exit signal isolation & subset Current_18 classification
"""
from __future__ import annotations

import os
import sys
import time
import itertools
from pathlib import Path
from typing import Dict, List, Tuple, Any
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from engine.full_universe_feature_store import compute_full_universe_features
from engine.numba_simulator_large_move import simulate_large_move_numba, calculate_large_move_metrics
from engine.full_universe_runner import build_zero_lookahead_map, generate_candidates_by_depth


def evaluate_single_timeframe(args: Tuple[str, int, Dict[int, List[Tuple[str, ...]]]]) -> List[Dict]:
    instrument, tf, candidates_by_depth = args
    t0 = time.time()

    if instrument.upper() == "NIFTY":
        canon_1m_path = ROOT_DIR / "data" / "canonical_2021_nifty" / "NIFTY_1M_CANONICAL.parquet"
        canon_dir = ROOT_DIR / "data" / "canonical_2021_nifty"
        canon_prefix = "NIFTY"
        friction = 4.0
        sl_grid = [60.0, 80.0, 100.0, 140.0]
        tp_grid = [120.0, 180.0, 250.0, -1.0]
        trail_trig_grid = [60.0, 80.0, 120.0]
        trail_dist_grid = [30.0, 40.0, 60.0]
    else:
        canon_1m_path = ROOT_DIR / "data" / "canonical_2021_bn" / "BANKNIFTY_1M_CANONICAL.parquet"
        canon_dir = ROOT_DIR / "data" / "canonical_2021_bn"
        canon_prefix = "BANKNIFTY"
        friction = 10.0
        sl_grid = [150.0, 200.0, 300.0, 400.0]
        tp_grid = [300.0, 500.0, 700.0, 1000.0, -1.0]
        trail_trig_grid = [150.0, 200.0, 300.0]
        trail_dist_grid = [80.0, 100.0, 150.0]

    tf_path = canon_dir / f"{canon_prefix}_{tf}M_CANONICAL.parquet"
    if not tf_path.exists() or not canon_1m_path.exists():
        return []

    df1m = pd.read_parquet(canon_1m_path)
    df_tf = pd.read_parquet(tf_path)

    n_1m = len(df1m)
    m_tf = len(df_tf)

    o1m = df1m["open"].values.astype(np.float64)
    h1m = df1m["high"].values.astype(np.float64)
    l1m = df1m["low"].values.astype(np.float64)
    c1m = df1m["close"].values.astype(np.float64)

    if "minute_of_day" in df1m.columns:
        mins1m = df1m["minute_of_day"].values.astype(np.int32)
    else:
        dt = pd.to_datetime(df1m["datetime"]) if "datetime" in df1m.columns else pd.to_datetime(df1m["timestamp"])
        mins1m = (dt.dt.hour * 60 + dt.dt.minute).values.astype(np.int32)

    if "date" in df1m.columns:
        dates1m = pd.factorize(df1m["date"])[0].astype(np.int32)
    else:
        dt = pd.to_datetime(df1m["datetime"]) if "datetime" in df1m.columns else pd.to_datetime(df1m["timestamp"])
        dates1m = pd.factorize(dt.dt.date)[0].astype(np.int32)

    atoms_l, atoms_s, feature_cat, atr_tf, dyn_l, dyn_s, reent_l, reent_s, raw_m = compute_full_universe_features(df_tf)

    idx_1m = build_zero_lookahead_map(df_tf, df1m, tf)
    valid_idx = idx_1m >= 0
    valid_1m_bars = idx_1m[valid_idx]

    current_18_atoms = [
        "OI_BuildUp", "OI_Unwinding", "OI_Abv_SMA", "OI_Spike", "Price_OI_State1", "Price_OI_State2",
        "RVol_Exp", "Vol_Spike", "Vol_Trend", "CMF_Pos",
        "VWAP_Abv", "VWAP_Cross", "VWAP_Reclaim", "VWAP_Pullback", "VWAP_Dev1_Break",
        "Vol_OI_Exp", "VWAP_Vol_Break", "Price_Vol_OI_VWAP_4D"
    ]

    all_feat_names = sorted(feature_cat.keys())
    feat_to_idx = {f: i for i, f in enumerate(all_feat_names)}
    mat_l = np.array([atoms_l[f] for f in all_feat_names])
    mat_s = np.array([atoms_s[f] for f in all_feat_names])

    param_regimes = [
        (sl_grid[1], tp_grid[1], 0, 0.0, 0.0, False, "Fixed SL/TP"),
        (sl_grid[1], tp_grid[1], 2, trail_trig_grid[0], trail_dist_grid[0], False, "Ratchet Trail"),
        (sl_grid[2], tp_grid[-1], 3, trail_trig_grid[1], trail_dist_grid[1], False, "Profit Runner"),
        (sl_grid[1], tp_grid[2], 2, trail_trig_grid[1], trail_dist_grid[1], True, "Ratchet + DynExit"),
    ]

    entries_1m = np.zeros(n_1m, dtype=np.int8)
    dyn_exits_l_1m = np.zeros(n_1m, dtype=np.int8)
    dyn_exits_s_1m = np.zeros(n_1m, dtype=np.int8)
    results = []

    for depth in [1, 2, 3, 4, 5]:
        combos = candidates_by_depth[depth]
        for combo in combos:
            idx_list = [feat_to_idx[f] for f in combo]
            if len(idx_list) == 1:
                mask_l = mat_l[idx_list[0]]
                mask_s = mat_s[idx_list[0]]
            else:
                mask_l = np.all(mat_l[idx_list], axis=0)
                mask_s = np.all(mat_s[idx_list], axis=0)

            n_sig_l = mask_l.sum()
            n_sig_s = mask_s.sum()

            if (n_sig_l + n_sig_s) < 15:
                continue

            entries_1m.fill(0)
            dyn_exits_l_1m.fill(0)
            dyn_exits_s_1m.fill(0)

            l_fire = mask_l[valid_idx]
            s_fire = mask_s[valid_idx]

            entries_1m[valid_1m_bars[l_fire]] = 1
            entries_1m[valid_1m_bars[l_fire & s_fire]] = 0
            entries_1m[valid_1m_bars[~l_fire & s_fire]] = -1

            cats_in_combo = set(feature_cat[f] for f in combo)
            if set(combo).issubset(set(current_18_atoms)):
                fam = "Current_18"
            elif cats_in_combo == {"std"}:
                fam = "Standard"
            elif cats_in_combo == {"vol"}:
                fam = "Volume"
            elif cats_in_combo == {"oi"}:
                fam = "OI"
            elif cats_in_combo == {"vwap"}:
                fam = "VWAP"
            elif cats_in_combo == {"std", "vol"}:
                fam = "Std_Vol"
            elif cats_in_combo == {"std", "oi"}:
                fam = "Std_OI"
            elif cats_in_combo == {"std", "vwap"}:
                fam = "Std_VWAP"
            elif "vol" in cats_in_combo and "oi" in cats_in_combo and "vwap" in cats_in_combo:
                fam = "Std_Vol_OI_VWAP" if "std" in cats_in_combo else "Vol_OI_VWAP"
            elif "vol" in cats_in_combo and "oi" in cats_in_combo:
                fam = "Std_Vol_OI" if "std" in cats_in_combo else "Vol_OI"
            elif "vol" in cats_in_combo and "vwap" in cats_in_combo:
                fam = "Std_Vol_VWAP" if "std" in cats_in_combo else "Vol_VWAP"
            elif "oi" in cats_in_combo and "vwap" in cats_in_combo:
                fam = "Std_OI_VWAP" if "std" in cats_in_combo else "OI_VWAP"
            else:
                fam = "Confluence"

            for sl, tp, tr_mode, tr_trig, tr_dist, use_dyn, arch_desc in param_regimes:
                if use_dyn:
                    l_ex = dyn_l[valid_idx]
                    s_ex = dyn_s[valid_idx]
                    dyn_exits_l_1m[valid_1m_bars[l_ex]] = 1
                    dyn_exits_s_1m[valid_1m_bars[s_ex]] = 1
                else:
                    dyn_exits_l_1m.fill(0)
                    dyn_exits_s_1m.fill(0)

                res = simulate_large_move_numba(
                    o1m, h1m, l1m, c1m, mins1m, dates1m,
                    entries_1m, 0, sl, tp, tr_mode, tr_trig, tr_dist,
                    dyn_exits_l_1m, dyn_exits_s_1m, 370, friction
                )

                t_net = res[7]
                if len(t_net) < 25:
                    continue

                met = calculate_large_move_metrics(
                    t_net, res[6], res[8], res[9], res[10], res[11], res[12], friction
                )

                results.append({
                    "instrument": instrument,
                    "timeframe": tf,
                    "depth": depth,
                    "family": fam,
                    "indicators": " + ".join(combo),
                    "arch_desc": arch_desc,
                    "sl": sl,
                    "tp": tp,
                    "trail_mode": tr_mode,
                    "trail_trig": tr_trig,
                    "trail_dist": tr_dist,
                    "use_dyn_exit": use_dyn,
                    "trades": met["n"],
                    "win_rate": met["win_rate"],
                    "profit_factor": met["profit_factor"],
                    "expectancy": met["expectancy"],
                    "net_pnl": met["net_pnl"],
                    "gross_pnl": met["gross_pnl"],
                    "friction_total": met["friction"],
                    "max_drawdown": met["max_drawdown"],
                    "avg_win": met["avg_win"],
                    "avg_loss": met["avg_loss"],
                    "avg_pts": met["avg_win"] * met["win_rate"] + met["avg_loss"] * (1.0 - met["win_rate"]),
                    "mean_mfe": met["mean_mfe"],
                    "mean_mae": met["mean_mae"],
                    "mfe_cap_pct": met["mfe_capture_pct"],
                    "mean_hold_mins": met["mean_hold_mins"],
                    "tier": met["tier"],
                    "sl_exits": met["sl_exits"],
                    "tp_exits": met["tp_exits"],
                    "trail_exits": met["trail_exits"],
                    "dyn_exits": met["dyn_exits"],
                })

    out_dir = ROOT_DIR / "reports_full_universe" / instrument.lower() / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_tf_res = pd.DataFrame(results)
    if not df_tf_res.empty:
        df_tf_res.to_parquet(out_dir / f"{instrument.lower()}_{tf}m_checkpoint.parquet")

    elapsed = time.time() - t0
    print(f"  [DONE] {instrument} {tf}M finished in {elapsed:.1f}s | Qualified Strategies: {len(results):,}", flush=True)
    return results


def run_parallel_discovery(instrument: str, timeframes: List[int], workers: int = 3):
    t0_all = time.time()
    print("=" * 90, flush=True)
    print(f"PARALLEL FULL UNIVERSE DISCOVERY: {instrument}", flush=True)
    print(f"Timeframes ({len(timeframes)}): {timeframes} | Workers: {workers}", flush=True)
    print("=" * 90, flush=True)

    canon_prefix = "NIFTY" if instrument.upper() == "NIFTY" else "BANKNIFTY"
    canon_dir = ROOT_DIR / ("data/canonical_2021_nifty" if instrument.upper() == "NIFTY" else "data/canonical_2021_bn")
    sample_df = pd.read_parquet(canon_dir / f"{canon_prefix}_20M_CANONICAL.parquet")
    _, _, feature_cat, _, _, _, _, _, _ = compute_full_universe_features(sample_df)

    current_18_atoms = [
        "OI_BuildUp", "OI_Unwinding", "OI_Abv_SMA", "OI_Spike", "Price_OI_State1", "Price_OI_State2",
        "RVol_Exp", "Vol_Spike", "Vol_Trend", "CMF_Pos",
        "VWAP_Abv", "VWAP_Cross", "VWAP_Reclaim", "VWAP_Pullback", "VWAP_Dev1_Break",
        "Vol_OI_Exp", "VWAP_Vol_Break", "Price_Vol_OI_VWAP_4D"
    ]
    candidates_by_depth = generate_candidates_by_depth(feature_cat, current_18_atoms)
    task_args = [(instrument, tf, candidates_by_depth) for tf in timeframes]

    with Pool(processes=workers) as pool:
        all_results_nested = pool.map(evaluate_single_timeframe, task_args)

    flat_results = [r for sublist in all_results_nested for r in sublist]
    df_all = pd.DataFrame(flat_results)

    out_dir = ROOT_DIR / "reports_full_universe" / instrument.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not df_all.empty:
        df_all = df_all.sort_values(by=["expectancy", "profit_factor", "net_pnl"], ascending=[False, False, False]).reset_index(drop=True)
        df_all.to_parquet(out_dir / f"{instrument.lower()}_master_candidates.parquet")
        df_all.head(500).to_csv(out_dir / f"{instrument.lower()}_top_500_master.csv", index=False)

    elapsed_all = time.time() - t0_all
    print(f"\nALL TIMEFRAMES COMPLETED for {instrument} in {elapsed_all/60:.1f} minutes!", flush=True)
    print(f"Total Qualified Strategies Across Universe: {len(df_all):,}", flush=True)
    return df_all


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--inst", default="NIFTY", choices=["NIFTY", "BANKNIFTY"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    tfs = list(range(1, 21))
    run_parallel_discovery(args.inst, tfs, workers=args.workers)
