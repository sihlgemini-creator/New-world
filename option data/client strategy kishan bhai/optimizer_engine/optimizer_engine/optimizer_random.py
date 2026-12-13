"""Random-search optimizer with incremental checkpointing (resume support).

Random search ONLY across the full space (staged grid and Bayesian methods
are SKIPPED by user decision). Fixed seed (default 42). Each sample is one
full config; results are appended to a checkpoint CSV incrementally so an
interrupted run can resume.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluator import sample_random_configs

CONFIG_COLS = ["config_id", "htf_tf", "entry_tf", "htf_rsi_length",
               "htf_rsi_ma_length", "htf_rsi_ma_method", "entry_rsi_length",
               "entry_rsi_ma_length", "entry_rsi_ma_method",
               "sl_pct", "tp_pct", "max_holding_min", "entry_rule"]

METRIC_COLS = ["n_trades", "win_rate_pct", "avg_win_pct", "avg_loss_pct",
               "realized_rr", "planned_rr", "expectancy_pct", "profit_factor",
               "gross_pnl_pct", "net_pnl_pct", "max_drawdown_pct",
               "longest_losing_streak", "sharpe_daily", "sortino_daily",
               "calmar_daily", "trades_per_month", "avg_mfe_pct", "avg_mae_pct"]


def run_random_search(evaluator, opt_cfg, results_dir, n_samples=None,
                      seed=None, start=None, end=None, log=print):
    n_samples = int(n_samples or opt_cfg["n_samples"])
    seed = int(seed if seed is not None else opt_cfg["seed"])
    ckpt_path = Path(results_dir) / Path(opt_cfg.get("checkpoint_path", "checkpoint.csv")).name
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if ckpt_path.exists():
        done_ids = set(pd.read_csv(ckpt_path, usecols=["config_id"])["config_id"])
        log(f"resume: {len(done_ids)} configs already in {ckpt_path.name}")

    # Deterministic seeded list; resume skips already-evaluated ids WITHOUT
    # drawing fresh samples (same seed -> same configs, verified by test).
    all_configs = sample_random_configs(opt_cfg, n_samples, seed)
    configs = [c for c in all_configs if c["config_id"] not in done_ids]
    log(f"random search: {len(configs)} new configs (seed={seed}, total target {n_samples})")

    rows = []
    every = int(opt_cfg.get("checkpoint_every", 10))
    mode = "a" if ckpt_path.exists() else "w"
    header = not ckpt_path.exists()
    for i, cfg in enumerate(configs, 1):
        try:
            met, _, _ = evaluator.evaluate(cfg, start, end)
        except Exception as e:  # keep going; record the failure
            met = {"error": str(e)}
        row = {c: cfg.get(c) for c in CONFIG_COLS}
        for c in METRIC_COLS:
            row[c] = met.get(c, np.nan)
        if "error" in met:
            row["error"] = met["error"]
        rows.append(row)
        if i % every == 0 or i == len(configs):
            pd.DataFrame(rows).to_csv(ckpt_path, mode=mode, header=header, index=False)
            mode, header = "a", False
            rows = []
        if i % 100 == 0 or i == len(configs):
            log(f"  [{i}/{len(configs)}] evaluated")
    df = pd.read_csv(ckpt_path)
    log(f"checkpoint holds {len(df)} configs")
    return df
