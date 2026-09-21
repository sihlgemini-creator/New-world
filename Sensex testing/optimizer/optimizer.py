"""
Optuna-based parameter optimization engine for the Virat Bharat strategy.

Design notes
------------
* Each timeframe is optimized independently.
* Indicator calculations are cached per (vb_per, vb_mult) inside each worker.
* Timeframes run in parallel (one process per timeframe); the Optuna study inside
  each process is single-threaded to avoid nested parallelism issues.
* A chunk-based pruning strategy is used so obviously poor parameters are
  terminated before the full training backtest is finished.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from optimizer.metrics import compute_metrics
from optimizer.vb_strategy import compute_vb_signals, load_csv, run_backtest_with_signals


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
TIMEFRAMES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]

QTY_PCT_GRID = [5, 10, 15, 20, 25]
SL_PCT_GRID = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00]
TP_PCT_GRID = [1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00, 7.00, 8.00, 10.00, 12.00, 15.00]


@dataclass
class OptConfig:
    data_dir: Path = Path("sensex spot")
    output_dir: Path = Path("optimizer/output")
    n_trials: int = 600
    initial_capital: float = 100_000.0
    commission: float = 0.02
    long_only: bool = True
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    random_seed: int = 42
    wfo_folds: int = 3
    wfo_train_frac: float = 0.70
    mc_sims: int = 1000
    top_n: int = 20
    n_jobs_timeframes: int | None = None  # None -> os.cpu_count()
    chunk_prune: int = 2  # report intermediate score on this many chunks
    save_studies: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# WORKER STATE
# ─────────────────────────────────────────────────────────────────────────────
_worker_df: pd.DataFrame | None = None
_worker_tf: int | None = None
_signal_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}


def _init_worker(timeframe: int, config: OptConfig) -> None:
    """Load data once per process and warm the numba functions."""
    global _worker_df, _worker_tf, _signal_cache
    _signal_cache = {}
    csv_path = config.data_dir / f"SENSEX_{timeframe}m.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing data file: {csv_path}")
    _worker_df = load_csv(csv_path)
    _worker_tf = timeframe

    # Warm numba cache with a tiny backtest
    try:
        tiny = _worker_df.head(300).copy()
        run_backtest(
            tiny, vb_per=20, vb_mult=3.0, use_sltp=True,
            sl_pct=1.0, tp_pct=2.0, qty_pct=10,
        )
    except Exception:
        pass


def _get_signals(vb_per: int, vb_mult: float) -> tuple[np.ndarray, np.ndarray]:
    global _signal_cache
    key = (vb_per, vb_mult)
    if key not in _signal_cache:
        src = _worker_df["close"].values.astype(np.float64)
        _signal_cache[key] = compute_vb_signals(src, vb_per, vb_mult)
    return _signal_cache[key]


def _run_backtest_slice(
    start_idx: int,
    end_idx: int,
    params: dict[str, Any],
    config: OptConfig,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    df = _worker_df.iloc[start_idx:end_idx].reset_index(drop=True)
    long_sig, short_sig = _get_signals(params["vb_per"], params["vb_mult"])
    long_sig = long_sig[start_idx:end_idx]
    short_sig = short_sig[start_idx:end_idx]

    trades, equity, final_equity = run_backtest_with_signals(
        df, long_sig, short_sig,
        use_sltp=params["use_sltp"],
        sl_pct=params["sl_pct"],
        tp_pct=params["tp_pct"],
        qty_pct=params["qty_pct"],
        initial_capital=config.initial_capital,
        commission=config.commission,
        long_only=config.long_only,
    )
    return trades, equity, final_equity


# ─────────────────────────────────────────────────────────────────────────────
# OPTUNA OBJECTIVE
# ─────────────────────────────────────────────────────────────────────────────
def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    vb_per = trial.suggest_int("vb_per", 10, 120, step=2)
    vb_mult = trial.suggest_float("vb_mult", 1.0, 10.0, step=0.2)
    use_sltp = trial.suggest_categorical("use_sltp", [True, False])
    qty_pct = trial.suggest_categorical("qty_pct", QTY_PCT_GRID)

    params = {
        "vb_per": int(vb_per),
        "vb_mult": float(vb_mult),
        "use_sltp": bool(use_sltp),
        "qty_pct": int(qty_pct),
        "sl_pct": 0.0,
        "tp_pct": 0.0,
    }
    if use_sltp:
        params["sl_pct"] = float(trial.suggest_categorical("sl_pct", SL_PCT_GRID))
        params["tp_pct"] = float(trial.suggest_categorical("tp_pct", TP_PCT_GRID))
    return params


def _min_trades_for_slice(start: int, end: int, total: int) -> int:
    """Scale the 150-trade minimum to the slice length."""
    return max(1, int(round(150 * (end - start) / total)))


def _build_objective(
    train_start: int,
    train_end: int,
    total_bars: int,
    config: OptConfig,
) -> Callable[[optuna.Trial], float]:
    """Build an objective that evaluates params on the training slice."""

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial)

        # Chunk-based intermediate pruning
        n = train_end - train_start
        chunk_size = max(n // config.chunk_prune, n)
        last_score = -1.0
        for k in range(1, config.chunk_prune + 1):
            end = train_start + min(chunk_size * k, n)
            trades, equity, _ = _run_backtest_slice(
                train_start, end, params, config
            )
            df_slice = _worker_df.iloc[train_start:end].reset_index(drop=True)
            metrics = compute_metrics(
                trades, equity, df_slice["Datetime"], config.initial_capital,
                min_trades=_min_trades_for_slice(train_start, end, total_bars),
            )
            score = metrics["score"]
            trial.report(score, step=k)
            last_score = score
            if trial.should_prune():
                raise optuna.TrialPruned()
        return last_score

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# OPTIMIZATION PER TIMEFRAME
# ─────────────────────────────────────────────────────────────────────────────
def optimize_timeframe(
    timeframe: int,
    config: OptConfig,
    progress_queue: Any | None = None,
) -> dict[str, Any]:
    """Run the full optimization pipeline for one timeframe."""
    _init_worker(timeframe, config)
    n = len(_worker_df)

    # Train / Val / Test split
    train_end = int(n * config.train_frac)
    val_end = train_end + int(n * config.val_frac)
    train_start = 0

    sampler = optuna.samplers.TPESampler(seed=config.random_seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=20,
        n_warmup_steps=1,
        interval_steps=1,
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name=f"vb_sensex_{timeframe}m",
    )

    objective = _build_objective(train_start, train_end, n, config)
    study.optimize(objective, n_trials=config.n_trials, show_progress_bar=False)

    # Evaluate all completed trials on train/val/test and on combined OOS
    records = []
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        params = trial.params
        params_full = {
            "vb_per": int(params["vb_per"]),
            "vb_mult": float(params["vb_mult"]),
            "use_sltp": params["use_sltp"],
            "qty_pct": int(params["qty_pct"]),
            "sl_pct": float(params.get("sl_pct", 0.0)),
            "tp_pct": float(params.get("tp_pct", 0.0)),
        }
        row = {"tf": timeframe, "trial": trial.number}
        row.update(params_full)

        for label, (s, e) in [
            ("train", (train_start, train_end)),
            ("val", (train_end, val_end)),
            ("test", (val_end, n)),
        ]:
            trades, equity, _ = _run_backtest_slice(s, e, params_full, config)
            df_slice = _worker_df.iloc[s:e].reset_index(drop=True)
            metrics = compute_metrics(
                trades, equity, df_slice["Datetime"], config.initial_capital,
                min_trades=_min_trades_for_slice(s, e, n),
            )
            for mkey, mval in metrics.items():
                if mkey in ("filters",):
                    continue
                row[f"{label}_{mkey}"] = mval

        # Combined OOS (val + test) for final ranking
        trades_oos, equity_oos, _ = _run_backtest_slice(train_end, n, params_full, config)
        df_oos = _worker_df.iloc[train_end:n].reset_index(drop=True)
        metrics_oos = compute_metrics(
            trades_oos, equity_oos, df_oos["Datetime"], config.initial_capital,
            min_trades=_min_trades_for_slice(train_end, n, n),
        )
        for mkey, mval in metrics_oos.items():
            if mkey in ("filters",):
                continue
            row[f"oos_{mkey}"] = mval

        records.append(row)

    results_df = pd.DataFrame(records)
    if not results_df.empty and "oos_score" in results_df.columns:
        results_df = results_df.sort_values("oos_score", ascending=False).reset_index(drop=True)

    # Walk-forward analysis on top params
    wfo_results = _walk_forward_analysis(study, config)

    # Monte Carlo on top-N params
    top_params = _top_params_from_study(study, config.top_n)
    mc_results = []
    for params in top_params:
        mc = _monte_carlo(params, val_end, n, config)
        mc["tf"] = timeframe
        mc.update(params)
        mc_results.append(mc)
    mc_df = pd.DataFrame(mc_results)

    out = {
        "tf": timeframe,
        "study": study,
        "results_df": results_df,
        "wfo_results": wfo_results,
        "mc_df": mc_df,
        "train_end": train_end,
        "val_end": val_end,
    }

    if config.save_studies:
        out_dir = config.output_dir / "studies"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"study_{timeframe}m.pkl", "wb") as f:
            pickle.dump(study, f)

    return out


def _top_params_from_study(study: optuna.Study, n: int) -> list[dict[str, Any]]:
    """Return the top-n parameter dictionaries from an Optuna study."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value if t.value is not None else -np.inf, reverse=True)
    out = []
    seen = set()
    for t in completed:
        params = t.params
        key = (
            int(params["vb_per"]),
            float(params["vb_mult"]),
            params["use_sltp"],
            int(params["qty_pct"]),
            float(params.get("sl_pct", 0.0)),
            float(params.get("tp_pct", 0.0)),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "vb_per": key[0],
            "vb_mult": key[1],
            "use_sltp": key[2],
            "qty_pct": key[3],
            "sl_pct": key[4],
            "tp_pct": key[5],
        })
        if len(out) >= n:
            break
    return out


# ─────────────────────────────────────────────────────────────────────────────
# WALK-FORWARD ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def _walk_forward_analysis(
    study: optuna.Study,
    config: OptConfig,
) -> pd.DataFrame:
    """
    Rolling-window validation of the top study parameters.
    The data after the training set is split into folds; each fold is evaluated
    with the best parameters discovered on the training data.
    """
    n = len(_worker_df)
    test_start = int(n * config.train_frac)
    test_data = _worker_df.iloc[test_start:].reset_index(drop=True)
    m = len(test_data)

    fold_size = m // config.wfo_folds
    top_params = _top_params_from_study(study, max(config.top_n, 10))

    rows = []
    for fold in range(config.wfo_folds):
        fold_abs_start = test_start + fold * fold_size
        fold_abs_end = min(fold_abs_start + fold_size, n)
        for params in top_params:
            trades, equity, _ = _run_backtest_slice(
                fold_abs_start, fold_abs_end, params, config
            )
            df_slice = _worker_df.iloc[fold_abs_start:fold_abs_end].reset_index(drop=True)
            metrics = compute_metrics(trades, equity, df_slice["Datetime"], config.initial_capital)
            row = {"fold": fold + 1}
            row.update(params)
            for k, v in metrics.items():
                if k != "filters":
                    row[k] = v
            rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# MONTE CARLO ROBUSTNESS TEST
# ─────────────────────────────────────────────────────────────────────────────
def _monte_carlo(
    params: dict[str, Any],
    start_idx: int,
    end_idx: int,
    config: OptConfig,
) -> dict[str, Any]:
    """
    Run Monte Carlo simulations by bootstrapping the closed trades.
    Also perturbs slippage/commission randomly.
    """
    trades, equity, _ = _run_backtest_slice(start_idx, end_idx, params, config)
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "mc_trades_mean": 0,
            "mc_net_profit_mean": 0.0,
            "mc_net_profit_std": 0.0,
            "mc_pf_mean": 0.0,
            "mc_pf_std": 0.0,
            "mc_sharpe_mean": 0.0,
            "mc_sharpe_std": 0.0,
            "mc_maxdd_mean": 0.0,
            "mc_maxdd_std": 0.0,
            "mc_winrate_mean": 0.0,
            "mc_winrate_std": 0.0,
            "mc_pass_rate": 0.0,
            "robust": False,
        }

    pnls = trades["pnl"].values.astype(np.float64)
    is_win = trades["is_win"].values.astype(np.int8)

    rng = np.random.default_rng(config.random_seed)

    sim_net_profits = []
    sim_pfs = []
    sim_sharpes = []
    sim_maxdds = []
    sim_winrates = []
    sim_pass = 0

    for _ in range(config.mc_sims):
        # Random trade order
        order = rng.permutation(n_trades)
        sim_pnls = pnls[order]
        # Perturb each trade's PnL by random slippage/commission noise (~0.02%)
        noise = rng.normal(0.0, 0.0002, size=n_trades)
        sim_pnls = sim_pnls * (1.0 + noise)

        sim_equity = np.empty(n_trades + 1)
        sim_equity[0] = config.initial_capital
        sim_equity[1:] = config.initial_capital + np.cumsum(sim_pnls)

        sim_net = sim_equity[-1] - config.initial_capital
        sim_gross_profit = float(np.sum(sim_pnls[sim_pnls > 0]))
        sim_gross_loss = float(abs(np.sum(sim_pnls[sim_pnls <= 0])))
        if sim_gross_loss > 1e-9:
            sim_pf = sim_gross_profit / sim_gross_loss
        else:
            # No losing trades — cap PF at a large finite value for stable averaging
            sim_pf = 100.0 if sim_gross_profit > 0 else 0.0
        sim_wr = float(np.mean((sim_pnls > 0).astype(float)))

        peak = np.maximum.accumulate(sim_equity)
        dd = (peak - sim_equity) / peak
        sim_maxdd = float(np.max(dd))

        # Approximate Sharpe from trade returns
        rets = np.diff(sim_equity) / sim_equity[:-1]
        if len(rets) > 1 and rets.std() > 1e-12:
            sim_sharpe = (rets.mean() / rets.std()) * np.sqrt(252)
        else:
            sim_sharpe = 0.0

        sim_net_profits.append(sim_net)
        sim_pfs.append(sim_pf)
        sim_sharpes.append(sim_sharpe)
        sim_maxdds.append(sim_maxdd)
        sim_winrates.append(sim_wr)

        if sim_pf >= 1.40 and sim_wr >= 0.55 and sim_maxdd <= 0.20:
            sim_pass += 1

    def arr(x):
        return np.array(x)

    pass_rate = sim_pass / config.mc_sims
    return {
        "mc_trades_mean": int(np.mean([n_trades])),
        "mc_net_profit_mean": float(arr(sim_net_profits).mean()),
        "mc_net_profit_std": float(arr(sim_net_profits).std()),
        "mc_pf_mean": float(arr(sim_pfs).mean()),
        "mc_pf_std": float(arr(sim_pfs).std()),
        "mc_sharpe_mean": float(arr(sim_sharpes).mean()),
        "mc_sharpe_std": float(arr(sim_sharpes).std()),
        "mc_maxdd_mean": float(arr(sim_maxdds).mean()),
        "mc_maxdd_std": float(arr(sim_maxdds).std()),
        "mc_winrate_mean": float(arr(sim_winrates).mean()),
        "mc_winrate_std": float(arr(sim_winrates).std()),
        "mc_pass_rate": pass_rate,
        "robust": pass_rate >= 0.70,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FULL RUN
# ─────────────────────────────────────────────────────────────────────────────
def run_optimization(config: OptConfig | None = None) -> dict[str, Any]:
    """Run the optimization for every configured timeframe in parallel."""
    if config is None:
        config = OptConfig()

    config.output_dir.mkdir(parents=True, exist_ok=True)

    n_workers = config.n_jobs_timeframes or max(1, os.cpu_count() or 1)
    # Limit workers so we do not spawn more processes than timeframes
    n_workers = min(n_workers, len(TIMEFRAMES))

    results = {}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(optimize_timeframe, tf, config): tf
                for tf in TIMEFRAMES
            }
            for future in as_completed(futures):
                tf = futures[future]
                try:
                    res = future.result()
                    results[tf] = res
                    print(f"[DONE] timeframe {tf}m completed")
                except Exception as exc:
                    print(f"[ERROR] timeframe {tf}m failed: {exc}", file=sys.stderr)
                    import traceback
                    traceback.print_exc()
    else:
        for tf in TIMEFRAMES:
            results[tf] = optimize_timeframe(tf, config)

    return {"config": config, "results": results}
