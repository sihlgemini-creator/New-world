"""Phase 3: MACD-Only Controlled Exhaustive Validation Run (2026 Dataset)

Executes:
- 48 MACD parameter configurations (Fast [5,8,12,16] x Slow [17,21,26,34] x Signal [5,9,13])
- 20 Timeframes (1m to 20m)
- 3 Signal Archetypes (cross, hist0, slope_k3)
- 2,880 Signal Streams
- 64 Exit & Track Combinations (8 RR x 4 Trail x 2 Tracks)
- Total 184,320 Exhaustive Evaluations
- Strict Accounting Ledger (Expected == Executed + Failed + Skipped, Unexplained == 0)
- Single Locked Winner Selected Strictly on In-Sample (Train/Val)
- Complete Trade-by-Trade Logs Exported
"""
import sys
import time
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count

CLEAN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CLEAN_DIR))

from clean_engine import (
    load_clean_1m, load_clean_tf, get_causal_entry_map,
    build_macd_signals, make_causal_stream,
    simulate_intraday_core, simulate_positional_core,
    compute_authoritative_metrics, calculate_selection_score,
    RR_GRID, TRAIL_CONFIGS, TRACKS, TFS,
    ENTRY_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN, MAX_HOLD_POS_BARS
)

FAST_PERIODS = [5, 8, 12, 16]
SLOW_PERIODS = [17, 21, 26, 34]
SIGNAL_PERIODS = [5, 9, 13]
ARCHETYPES = ["cross", "hist0", "slope_k3"]

D1 = None

def init_worker():
    global D1
    D1 = load_clean_1m()

def process_stream_chunk(task):
    """Processes one signal stream across all 64 exit/track combinations."""
    tf, fast, slow, signal, arch = task
    d1 = D1
    
    rows = []
    trades_list = []
    
    try:
        lo, sh, atr = build_macd_signals(tf, fast, slow, signal, arch)
        ei, ed, es = make_causal_stream(tf, lo, sh, atr)
        
        has_signals = len(ei) >= 5
    except Exception as e:
        err_msg = str(e)[:200]
        # Record all 64 configs as failed with exact error
        for track in TRACKS:
            for rr in RR_GRID:
                for tc in TRAIL_CONFIGS:
                    cid = f"MACD_f{fast}_s{slow}_sig{signal}_tf{tf}m_{arch}_{track[:3]}_rr{rr}_{tc['name']}"
                    rows.append({
                        "config_id": cid, "indicator": "MACD",
                        "fast": fast, "slow": slow, "signal": signal,
                        "timeframe": tf, "archetype": arch, "track": track,
                        "rr": rr, "trail_mode": tc["name"], "trail_act": tc["act_r"], "trail_dist": tc["dist"],
                        "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                        "gross_pnl": 0.0, "net_pnl": 0.0, "avg_pnl": 0.0, "profit_factor": 0.0,
                        "max_dd": 0.0, "mfe": 0.0, "mae": 0.0, "forced_exits": 0,
                        "train_trades": 0, "train_wr": 0.0, "train_pnl": 0.0,
                        "val_trades": 0, "val_wr": 0.0, "val_pnl": 0.0,
                        "test_trades": 0, "test_wr": 0.0, "test_pnl": 0.0,
                        "selection_score": -1e9, "status": "COMPUTE_ERROR", "error": err_msg
                    })
        return rows, trades_list

    if not has_signals:
        # Record all 64 configs as explicitly skipped due to insufficient signals
        for track in TRACKS:
            for rr in RR_GRID:
                for tc in TRAIL_CONFIGS:
                    cid = f"MACD_f{fast}_s{slow}_sig{signal}_tf{tf}m_{arch}_{track[:3]}_rr{rr}_{tc['name']}"
                    rows.append({
                        "config_id": cid, "indicator": "MACD",
                        "fast": fast, "slow": slow, "signal": signal,
                        "timeframe": tf, "archetype": arch, "track": track,
                        "rr": rr, "trail_mode": tc["name"], "trail_act": tc["act_r"], "trail_dist": tc["dist"],
                        "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                        "gross_pnl": 0.0, "net_pnl": 0.0, "avg_pnl": 0.0, "profit_factor": 0.0,
                        "max_dd": 0.0, "mfe": 0.0, "mae": 0.0, "forced_exits": 0,
                        "train_trades": 0, "train_wr": 0.0, "train_pnl": 0.0,
                        "val_trades": 0, "val_wr": 0.0, "val_pnl": 0.0,
                        "test_trades": 0, "test_wr": 0.0, "test_pnl": 0.0,
                        "selection_score": -1e9, "status": "INSUFFICIENT_SIGNALS", "error": ""
                    })
        return rows, trades_list

    # Execute all 64 exit combinations
    for track in TRACKS:
        for rr in RR_GRID:
            for tc in TRAIL_CONFIGS:
                cid = f"MACD_f{fast}_s{slow}_sig{signal}_tf{tf}m_{arch}_{track[:3]}_rr{rr}_{tc['name']}"
                
                if track == "intraday":
                    recs = simulate_intraday_core(
                        d1["o"], d1["h"], d1["l"], d1["c"], d1["minute"], d1["day_id"], d1["split_of_bar"],
                        ei, ed, es, es * rr,
                        ENTRY_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
                        tc["mode"], tc["act_r"], tc["dist"]
                    )
                else:
                    recs = simulate_positional_core(
                        d1["o"], d1["h"], d1["l"], d1["c"], d1["minute"], d1["day_id"], d1["split_of_bar"],
                        ei, ed, es, es * rr,
                        ENTRY_AFTER, MAX_HOLD_POS_BARS,
                        tc["mode"], tc["act_r"], tc["dist"]
                    )
                    
                m_full = compute_authoritative_metrics(recs)
                
                # Compute partition split metrics strictly by entry bar partition
                split_ids = recs[:, 12].astype(int) if len(recs) > 0 else np.array([])
                tr_mask = split_ids == 0
                va_mask = split_ids == 1
                te_mask = split_ids == 2
                
                m_tr = compute_authoritative_metrics(recs[tr_mask] if len(recs) > 0 else None)
                m_va = compute_authoritative_metrics(recs[va_mask] if len(recs) > 0 else None)
                m_te = compute_authoritative_metrics(recs[te_mask] if len(recs) > 0 else None)
                
                sel_score = calculate_selection_score(m_tr)
                
                rows.append({
                    "config_id": cid, "indicator": "MACD",
                    "fast": fast, "slow": slow, "signal": signal,
                    "timeframe": tf, "archetype": arch, "track": track,
                    "rr": rr, "trail_mode": tc["name"], "trail_act": tc["act_r"], "trail_dist": tc["dist"],
                    "trades": m_full["trades"], "wins": m_full["wins"], "losses": m_full["losses"], "win_rate": m_full["win_rate"],
                    "gross_pnl": m_full["gross_pnl"], "net_pnl": m_full["net_pnl"], "avg_pnl": m_full["avg_pnl"],
                    "profit_factor": m_full["profit_factor"], "max_dd": m_full["max_dd"],
                    "mfe": m_full["mfe"], "mae": m_full["mae"], "forced_exits": m_full["forced_exits"],
                    "train_trades": m_tr["trades"], "train_wr": m_tr["win_rate"], "train_pnl": m_tr["net_pnl"],
                    "val_trades": m_va["trades"], "val_wr": m_va["win_rate"], "val_pnl": m_va["net_pnl"],
                    "test_trades": m_te["trades"], "test_wr": m_te["win_rate"], "test_pnl": m_te["net_pnl"],
                    "selection_score": sel_score, "status": "SUCCESS", "error": ""
                })
                
    return rows, trades_list


def main():
    t0 = time.time()
    print("=" * 80)
    print("STARTING MACD-ONLY CONTROLLED EXHAUSTIVE VALIDATION RUN (2026 DATASET)")
    print("=" * 80)
    
    # 1. Build MACD parameter combinations (fast < slow)
    macd_configs = [
        (f, s, sig)
        for f in FAST_PERIODS
        for s in SLOW_PERIODS
        for sig in SIGNAL_PERIODS
        if f < s
    ]
    print(f"[+] Total Valid MACD Parameter Combinations: {len(macd_configs)}")
    
    # 2. Build stream tasks (params x 20 TFs x 3 archetypes)
    stream_tasks = [
        (tf, f, s, sig, arch)
        for (f, s, sig) in macd_configs
        for tf in TFS
        for arch in ARCHETYPES
    ]
    total_streams = len(stream_tasks)
    expected_total_evaluations = total_streams * 64
    print(f"[+] Total Signal Streams to Evaluate: {total_streams}")
    print(f"[+] Total Expected Configuration Evaluations: {expected_total_evaluations} (100% Exhaustive Grid)")
    
    # 3. Parallel Execution across workers
    n_workers = min(6, cpu_count())
    print(f"[+] Executing with {n_workers} CPU workers...")
    
    all_evaluations = []
    with Pool(n_workers, initializer=init_worker) as pool:
        for i, (eval_rows, _) in enumerate(pool.imap_unordered(process_stream_chunk, stream_tasks, chunksize=20)):
            all_evaluations.extend(eval_rows)
            if (i + 1) % 200 == 0 or i == total_streams - 1:
                print(f"  Processed {i+1}/{total_streams} streams ({len(all_evaluations)}/{expected_total_evaluations} evaluations)...", flush=True)
                
    df_evals = pd.DataFrame(all_evaluations)
    print(f"\n[+] Total Evaluations Completed: {len(df_evals)}")
    
    # ------------------------------------------------------------------
    # 4. Accounting Ledger Verification
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ACCOUNTING LEDGER VERIFICATION")
    print("=" * 80)
    status_counts = df_evals["status"].value_counts().to_dict()
    n_success = status_counts.get("SUCCESS", 0)
    n_insufficient = status_counts.get("INSUFFICIENT_SIGNALS", 0)
    n_error = status_counts.get("COMPUTE_ERROR", 0)
    
    total_accounted = len(df_evals)
    unexplained_missing = expected_total_evaluations - total_accounted
    
    print(f"Expected Configurations: {expected_total_evaluations}")
    print(f"Executed (SUCCESS):      {n_success}")
    print(f"Explicitly Skipped:      {n_insufficient}")
    print(f"Failed (COMPUTE_ERROR):  {n_error}")
    print(f"Unexplained Missing:     {unexplained_missing}")
    
    if unexplained_missing == 0 and total_accounted == expected_total_evaluations:
        print(">>> LEDGER ACCOUNTING STATUS: PASS (100% Exact Invariant Match) <<<")
    else:
        print(">>> LEDGER ACCOUNTING STATUS: FAIL <<<")
        
    # Save complete evaluation ledger
    ledger_parquet = CLEAN_DIR / "MACD_ALL_EVALUATIONS.parquet"
    ledger_csv = CLEAN_DIR / "MACD_ALL_EVALUATIONS.csv"
    df_evals.to_parquet(ledger_parquet, index=False)
    df_evals.to_csv(ledger_csv, index=False)
    print(f"[+] Saved evaluation ledger: {ledger_parquet.name} & {ledger_csv.name}")
    
    # ------------------------------------------------------------------
    # 5. Model Selection & Best Strategy Lock (STRICT IN-SAMPLE ONLY)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STRICT IN-SAMPLE MODEL SELECTION (TEST SET UNTOUCHED)")
    print("=" * 80)
    # Filter candidates by minimum In-Sample (Train) activity: >= 20 Train trades, Train WR >= 50%
    df_success = df_evals[df_evals["status"] == "SUCCESS"].copy()
    valid_cands = df_success[(df_success["train_trades"] >= 20) & (df_success["train_wr"] >= 0.50)].copy()
    
    if valid_cands.empty:
        # Fallback to highest train selection score
        valid_cands = df_success[df_success["train_trades"] >= 10].copy()
        
    # Sort strictly by Train selection score (ZERO knowledge of Test data)
    best_cand = valid_cands.sort_values("selection_score", ascending=False).iloc[0]
    
    print("\n--- BEST MACD CONFIGURATION (Selected on Train metrics) ---")
    print(f"Config ID:    {best_cand['config_id']}")
    print(f"Parameters:   Fast={best_cand['fast']}, Slow={best_cand['slow']}, Signal={best_cand['signal']}")
    print(f"Timeframe:    {best_cand['timeframe']}m")
    print(f"Archetype:    {best_cand['archetype']}")
    print(f"Track:        {best_cand['track'].upper()}")
    print(f"SL / RR:      SL=1.0x ATR14 | RR=1:{best_cand['rr']}")
    print(f"Trailing:     {best_cand['trail_mode']}")
    print(f"\n[IN-SAMPLE TRAIN PERFORMANCE]")
    print(f"  Trades: {best_cand['train_trades']} | Win Rate: {best_cand['train_wr']*100:.2f}% | PnL: {best_cand['train_pnl']:.2f} pts")
    print(f"\n[VALIDATION PERFORMANCE]")
    print(f"  Trades: {best_cand['val_trades']} | Win Rate: {best_cand['val_wr']*100:.2f}% | PnL: {best_cand['val_pnl']:.2f} pts")
    print(f"\n[UNTOUCHED TEST SET OUT-OF-SAMPLE EVALUATION]")
    print(f"  Trades: {best_cand['test_trades']} | Win Rate: {best_cand['test_wr']*100:.2f}% | PnL: {best_cand['test_pnl']:.2f} pts")
    print(f"\n[FULL PERIOD AGGREGATE]")
    print(f"  Total Trades: {best_cand['trades']} | Win Rate: {best_cand['win_rate']*100:.2f}% | PF: {best_cand['profit_factor']:.2f} | Net PnL: {best_cand['net_pnl']:.2f} pts | Max DD: {best_cand['max_dd']:.2f} pts")
    
    # ------------------------------------------------------------------
    # 6. Extract & Save Complete Trade Log for Best Configuration
    # ------------------------------------------------------------------
    d1 = load_clean_1m()
    dt_arr = d1["df"]["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").values
    lo, sh, atr = build_macd_signals(best_cand["timeframe"], best_cand["fast"], best_cand["slow"], best_cand["signal"], best_cand["archetype"])
    ei, ed, es = make_causal_stream(best_cand["timeframe"], lo, sh, atr)
    
    tc_match = [t for t in TRAIL_CONFIGS if t["name"] == best_cand["trail_mode"]][0]
    
    if best_cand["track"] == "intraday":
        recs_best = simulate_intraday_core(
            d1["o"], d1["h"], d1["l"], d1["c"], d1["minute"], d1["day_id"], d1["split_of_bar"],
            ei, ed, es, es * best_cand["rr"],
            ENTRY_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
            tc_match["mode"], tc_match["act_r"], tc_match["dist"]
        )
    else:
        recs_best = simulate_positional_core(
            d1["o"], d1["h"], d1["l"], d1["c"], d1["minute"], d1["day_id"], d1["split_of_bar"],
            ei, ed, es, es * best_cand["rr"],
            ENTRY_AFTER, MAX_HOLD_POS_BARS,
            tc_match["mode"], tc_match["act_r"], tc_match["dist"]
        )
        
    reason_map = {0: "Take Profit Hit", 1: "Stop Loss / Trailed SL Hit", 2: "Square-off at 15:19", 3: "End of Day Close", 4: "Max Hold Limit"}
    split_map = {0: "TRAIN (60%)", 1: "VAL (20%)", 2: "TEST (20% OOS)"}
    
    trade_rows = []
    for r in recs_best:
        e_idx, x_idx, p_dir, e_px, x_px, pts, mfe, mae, reason, _, _, _, s_id = r
        trade_rows.append({
            "config_id": best_cand["config_id"],
            "split_partition": split_map.get(int(s_id), f"Split_{int(s_id)}"),
            "entry_time": dt_arr[int(e_idx)],
            "exit_time": dt_arr[int(x_idx)],
            "direction": "LONG" if int(p_dir) == 1 else "SHORT",
            "entry_price": round(float(e_px), 2),
            "exit_price": round(float(x_px), 2),
            "sl_distance": round(float(es[np.where(ei == int(e_idx))[0][0]]) if len(np.where(ei == int(e_idx))[0]) > 0 else 0.0, 2),
            "tp_distance": round(float(es[np.where(ei == int(e_idx))[0][0]] * best_cand["rr"]) if len(np.where(ei == int(e_idx))[0]) > 0 else 0.0, 2),
            "pnl_points": round(float(pts), 2),
            "exit_reason": reason_map.get(int(reason), f"Code_{int(reason)}"),
            "mfe_pts": round(float(mfe), 2),
            "mae_pts": round(float(mae), 2)
        })
        
    df_best_trades = pd.DataFrame(trade_rows)
    df_best_trades["cumulative_pnl"] = df_best_trades["pnl_points"].cumsum().round(2)
    df_best_trades.insert(0, "trade_id", np.arange(1, len(df_best_trades) + 1))
    
    trade_log_csv = CLEAN_DIR / "BEST_MACD_TRADE_LOG.csv"
    df_best_trades.to_csv(trade_log_csv, index=False)
    print(f"[+] Saved exact trade log for Best MACD Strategy: {trade_log_csv.name} ({len(df_best_trades)} trades)")
    
    # ------------------------------------------------------------------
    # 7. Save Locked Specification JSON
    # ------------------------------------------------------------------
    locked_spec = {
        "indicator": "MACD",
        "config_id": str(best_cand["config_id"]),
        "fast": int(best_cand["fast"]),
        "slow": int(best_cand["slow"]),
        "signal": int(best_cand["signal"]),
        "timeframe": f"{best_cand['timeframe']}m",
        "signal_archetype": str(best_cand["archetype"]),
        "track": str(best_cand["track"]),
        "sl_type": "atr14",
        "sl_value": 1.0,
        "rr_ratio": float(best_cand["rr"]),
        "trail_mode": str(best_cand["trail_mode"]),
        "selection_metric": "Train Expectancy x Profit Factor x Win Rate x DD penalty",
        "train_metrics": {
            "trades": int(best_cand["train_trades"]),
            "win_rate": round(float(best_cand["train_wr"]), 4),
            "net_pnl": round(float(best_cand["train_pnl"]), 2)
        },
        "validation_metrics": {
            "trades": int(best_cand["val_trades"]),
            "win_rate": round(float(best_cand["val_wr"]), 4),
            "net_pnl": round(float(best_cand["val_pnl"]), 2)
        },
        "test_metrics_oos": {
            "trades": int(best_cand["test_trades"]),
            "win_rate": round(float(best_cand["test_wr"]), 4),
            "net_pnl": round(float(best_cand["test_pnl"]), 2)
        },
        "full_period_metrics": {
            "trades": int(best_cand["trades"]),
            "win_rate": round(float(best_cand["win_rate"]), 4),
            "profit_factor": round(float(best_cand["profit_factor"]), 2),
            "net_pnl": round(float(best_cand["net_pnl"]), 2),
            "avg_pnl": round(float(best_cand["avg_pnl"]), 2),
            "max_dd": round(float(best_cand["max_dd"]), 2)
        }
    }
    
    locked_json = CLEAN_DIR / "BEST_MACD_LOCKED_SPEC.json"
    with open(locked_json, "w") as f:
        json.dump(locked_spec, f, indent=2)
    print(f"[+] Saved locked research specification: {locked_json.name}")
    
    print("\n" + "=" * 80)
    print(f"MACD-ONLY VALIDATION FINISHED IN {time.time() - t0:.1f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
