"""
Full Universe Strategy Runner & Candidate Evaluator
===================================================
- Single-thread / Sequential Evaluator Engine
- Timeframe zero-lookahead map building
- Subset matching for Current_18 family classification
"""
from __future__ import annotations

import os
import sys
import time
import itertools
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from engine.full_universe_feature_store import compute_full_universe_features
from engine.numba_simulator_large_move import simulate_large_move_numba, calculate_large_move_metrics


def build_zero_lookahead_map(df_tf: pd.DataFrame, df1m: pd.DataFrame, tf_minutes: int) -> np.ndarray:
    """Candle [T_start, T_close] signal confirmed at T_close.
    Executed strictly on 1-minute bar starting at T_close OPEN price.
    """
    if "timestamp" in df_tf.columns:
        tf_dt = pd.to_datetime(df_tf["timestamp"])
    else:
        tf_dt = pd.to_datetime(df_tf["datetime"])

    if "timestamp" in df1m.columns:
        dt1m_vals = pd.to_datetime(df1m["timestamp"]).values
    else:
        dt1m_vals = pd.to_datetime(df1m["datetime"]).values

    m_1m = len(df1m)
    tf_close_dt = (tf_dt + pd.Timedelta(minutes=tf_minutes)).values
    idx_1m = np.searchsorted(dt1m_vals, tf_close_dt, side="left")
    idx_1m = np.where((idx_1m < m_1m) & (dt1m_vals[np.clip(idx_1m, 0, m_1m - 1)] == tf_close_dt), idx_1m, -1)
    return idx_1m


def generate_candidates_by_depth(
    feature_category: Dict[str, str],
    current_18_atoms: List[str]
) -> Dict[int, List[Tuple[str, ...]]]:
    all_features = sorted(feature_category.keys())
    std_feats = [f for f, c in feature_category.items() if c == "std"]
    vol_feats = [f for f, c in feature_category.items() if c == "vol"]
    oi_feats = [f for f, c in feature_category.items() if c == "oi"]
    vwap_feats = [f for f, c in feature_category.items() if c == "vwap"]
    conf_feats = [f for f, c in feature_category.items() if c == "confluence"]

    candidates: Dict[int, List[Tuple[str, ...]]] = {1: [], 2: [], 3: [], 4: [], 5: []}

    # 1-Indicator: All features
    for f in all_features:
        candidates[1].append((f,))

    # 2-Indicator: All pairs
    for p in itertools.combinations(all_features, 2):
        candidates[2].append(p)

    # 3-Indicator: Cross-Family Confluences
    for s in std_feats:
        for v in vol_feats[:4]:
            for o in oi_feats[:4]:
                candidates[3].append((s, v, o))

    for s in std_feats:
        for v in vol_feats[:4]:
            for w in vwap_feats[:4]:
                candidates[3].append((s, v, w))

    for s in std_feats:
        for o in oi_feats[:4]:
            for w in vwap_feats[:4]:
                candidates[3].append((s, o, w))

    for v in vol_feats:
        for o in oi_feats:
            for w in vwap_feats:
                candidates[3].append((v, o, w))

    for c in itertools.combinations(current_18_atoms, 3):
        candidates[3].append(c)

    candidates[3] = sorted(list(set(tuple(sorted(c)) for c in candidates[3])))

    # 4-Indicator: Cross-Family Quartets
    for s in std_feats:
        for v in vol_feats[:3]:
            for o in oi_feats[:3]:
                for w in vwap_feats[:3]:
                    candidates[4].append((s, v, o, w))

    for v in vol_feats[:3]:
        for o in oi_feats[:3]:
            for w in vwap_feats[:3]:
                for cf in conf_feats:
                    candidates[4].append((v, o, w, cf))

    for c in itertools.combinations(current_18_atoms, 4):
        candidates[4].append(c)

    candidates[4] = sorted(list(set(tuple(sorted(c)) for c in candidates[4])))

    # 5-Indicator: Cross-Family Quintets
    for s in std_feats[:8]:
        for v in vol_feats[:2]:
            for o in oi_feats[:2]:
                for w in vwap_feats[:2]:
                    for cf in conf_feats[:2]:
                        candidates[5].append((s, v, o, w, cf))

    for c in itertools.combinations(current_18_atoms, 5):
        candidates[5].append(c)

    candidates[5] = sorted(list(set(tuple(sorted(c)) for c in candidates[5])))

    return candidates


def run_full_universe_discovery(
    instrument: str = "NIFTY",
    timeframes_to_run: List[int] = None,
    output_dir: Path = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    t0_global = time.time()
    if timeframes_to_run is None:
        timeframes_to_run = list(range(1, 21))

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

    df1m = pd.read_parquet(canon_1m_path)
    n_1m = len(df1m)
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

    current_18_atoms = [
        "OI_BuildUp", "OI_Unwinding", "OI_Abv_SMA", "OI_Spike", "Price_OI_State1", "Price_OI_State2",
        "RVol_Exp", "Vol_Spike", "Vol_Trend", "CMF_Pos",
        "VWAP_Abv", "VWAP_Cross", "VWAP_Reclaim", "VWAP_Pullback", "VWAP_Dev1_Break",
        "Vol_OI_Exp", "VWAP_Vol_Break", "Price_Vol_OI_VWAP_4D"
    ]

    all_records = []
    entries_1m = np.zeros(n_1m, dtype=np.int8)
    dyn_exits_l_1m = np.zeros(n_1m, dtype=np.int8)
    dyn_exits_s_1m = np.zeros(n_1m, dtype=np.int8)

    for tf in timeframes_to_run:
        tf_path = canon_dir / f"{canon_prefix}_{tf}M_CANONICAL.parquet"
        if not tf_path.exists():
            continue

        df_tf = pd.read_parquet(tf_path)
        m_tf = len(df_tf)

        atoms_l, atoms_s, feature_cat, atr_tf, dyn_l, dyn_s, reent_l, reent_s, raw_m = compute_full_universe_features(df_tf)
        idx_1m = build_zero_lookahead_map(df_tf, df1m, tf)
        valid_idx = idx_1m >= 0
        valid_1m_bars = idx_1m[valid_idx]

        candidates_by_depth = generate_candidates_by_depth(feature_cat, current_18_atoms)

        param_regimes = [
            (sl_grid[1], tp_grid[1], 0, 0.0, 0.0, False, "Fixed SL/TP"),
            (sl_grid[1], tp_grid[1], 2, trail_trig_grid[0], trail_dist_grid[0], False, "Ratchet Trail"),
            (sl_grid[2], tp_grid[-1], 3, trail_trig_grid[1], trail_dist_grid[1], False, "Profit Runner"),
            (sl_grid[1], tp_grid[2], 2, trail_trig_grid[1], trail_dist_grid[1], True, "Ratchet + DynExit"),
        ]

        for depth in [1, 2, 3, 4, 5]:
            combos = candidates_by_depth[depth]
            for combo in combos:
                mask_l = np.ones(m_tf, dtype=bool)
                mask_s = np.ones(m_tf, dtype=bool)
                for f in combo:
                    mask_l &= atoms_l[f]
                    mask_s &= atoms_s[f]

                if (mask_l.sum() + mask_s.sum()) < 15:
                    continue

                entries_1m.fill(0)
                dyn_exits_l_1m.fill(0)
                dyn_exits_s_1m.fill(0)

                l_fire = mask_l[valid_idx]
                s_fire = mask_s[valid_idx]

                entries_1m[valid_1m_bars[l_fire]] = 1
                entries_1m[valid_1m_bars[l_fire & s_fire]] = 0
                entries_1m[valid_1m_bars[~l_fire & s_fire]] = -1

                # Corrected family classification (subset matching)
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

                    all_records.append({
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

    df_res = pd.DataFrame(all_records)
    return df_res, df_res, {"elapsed": time.time() - t0_global}
