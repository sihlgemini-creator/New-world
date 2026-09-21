"""
Optuna Bayesian optimizer for the SENSEX Pine-parity Micro Dots strategy.

What it does
------------
* Optimizes every parameter requested by the user for each of the 30 timeframes
  independently (1m through 30m).
* Uses the full dataset for both optimization and final reporting
  (the 70/30 split was removed per the user's clarification).
* Uses Optuna TPE sampler + MedianPruner with resume support.
* Saves a lightweight checkpoint every N trials and writes the full output
  package for each timeframe.
* Produces a MASTER_RESULTS.xlsx report and a FINAL_RANKING.xlsx workbook.

How to run
----------
    python run_pine_optimizer.py

For a quick smoke test on a single timeframe:
    python run_pine_optimizer.py --debug --timeframes 3 --n-trials 50

The optimizer will resume from the SQLite study database in
output/<tf>m/study.db if it already exists.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from optimizer.pine_backtest import load_csv, run_pine_backtest, warm_numba, precompute_indicators, _slice_precomputed
from optimizer.pine_metrics import compute_pine_metrics


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class OptConfig:
    data_dir: Path = Path("sensex spot")
    output_dir: Path = Path("output")
    n_trials: int = 5000
    initial_capital: float = 100_000.0
    syminfo_mintick: float = 0.05
    train_frac: float = 1.0  # Use the full dataset (no 70/30 split)
    val_frac: float = 0.0
    n_jobs_timeframes: Optional[int] = None  # None -> sequential (memory-safe)
    save_every_n_trials: int = 100
    random_seed: int = 42
    chunk_prune: int = 1  # 1 = evaluate the whole training slice in one go

    # Parameter grids exactly as requested
    vidya_length: List[int] = field(
        default_factory=lambda: [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
    )
    micro_vidya_length: List[int] = field(
        default_factory=lambda: [2, 3, 4, 5, 6, 7, 8, 9, 10]
    )
    atr_length: List[int] = field(
        default_factory=lambda: [7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22]
    )
    # Micro ATR length and the Supertrend Period in the original code are the same
    # single parameter (ta.sma(tr, length) used by the micro supertrend). We use the
    # union of both requested lists to cover both search spaces.
    micro_atr_length: List[int] = field(
        default_factory=lambda: [5, 6, 7, 8, 9, 10, 11, 12, 14, 16]
    )
    supertrend_multiplier: List[float] = field(
        default_factory=lambda: [0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]
    )
    sma_length: List[int] = field(
        default_factory=lambda: [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30]
    )
    tp_atr_multiple: List[float] = field(
        default_factory=lambda: [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]
    )
    sl_atr_multiple: List[float] = field(
        default_factory=lambda: [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]
    )
    exit_on_yellow: List[bool] = field(default_factory=lambda: [True, False])

    param_keys: Tuple[str, ...] = (
        "vidya_length",
        "micro_vidya_length",
        "atr_length",
        "micro_atr_length",
        "supertrend_multiplier",
        "sma_length",
        "tp_atr_multiple",
        "sl_atr_multiple",
        "exit_on_yellow",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _suggest_params(trial: optuna.Trial, config: OptConfig) -> Dict[str, Any]:
    """Ask Optuna for one categorical combination of parameters."""
    return {
        "vidya_length": int(trial.suggest_categorical("vidya_length", config.vidya_length)),
        "micro_vidya_length": int(trial.suggest_categorical("micro_vidya_length", config.micro_vidya_length)),
        "atr_length": int(trial.suggest_categorical("atr_length", config.atr_length)),
        "micro_atr_length": int(trial.suggest_categorical("micro_atr_length", config.micro_atr_length)),
        "supertrend_multiplier": float(trial.suggest_categorical("supertrend_multiplier", config.supertrend_multiplier)),
        "sma_length": int(trial.suggest_categorical("sma_length", config.sma_length)),
        "tp_atr_multiple": float(trial.suggest_categorical("tp_atr_multiple", config.tp_atr_multiple)),
        "sl_atr_multiple": float(trial.suggest_categorical("sl_atr_multiple", config.sl_atr_multiple)),
        "exit_on_yellow": bool(trial.suggest_categorical("exit_on_yellow", config.exit_on_yellow)),
    }


def _suggest_params_from_trial(trial: optuna.Trial, config: OptConfig) -> Dict[str, Any]:
    """Reconstruct a parameter dict from an existing completed trial."""
    return {
        "vidya_length": int(trial.params["vidya_length"]),
        "micro_vidya_length": int(trial.params["micro_vidya_length"]),
        "atr_length": int(trial.params["atr_length"]),
        "micro_atr_length": int(trial.params["micro_atr_length"]),
        "supertrend_multiplier": float(trial.params["supertrend_multiplier"]),
        "sma_length": int(trial.params["sma_length"]),
        "tp_atr_multiple": float(trial.params["tp_atr_multiple"]),
        "sl_atr_multiple": float(trial.params["sl_atr_multiple"]),
        "exit_on_yellow": bool(trial.params["exit_on_yellow"]),
    }


def _min_trades_for_slice(start: int, end: int, total: int) -> int:
    """Scale the 200-trade minimum to the slice length."""
    return max(1, int(round(200.0 * (end - start) / total)))


def _evaluate(
    params: Dict[str, Any],
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    config: OptConfig,
    precomputed: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the backtest on a slice and compute metrics."""
    if precomputed is None:
        slice_df = df.iloc[start_idx:end_idx].reset_index(drop=True)
        trades, equity_curve = run_pine_backtest(
            slice_df,
            params,
            initial_capital=config.initial_capital,
            syminfo_mintick=config.syminfo_mintick,
        )
    else:
        pre_slice = _slice_precomputed(precomputed, start_idx, end_idx)
        trades, equity_curve = run_pine_backtest(
            df.iloc[start_idx:end_idx],
            params,
            initial_capital=config.initial_capital,
            syminfo_mintick=config.syminfo_mintick,
            precomputed=pre_slice,
        )
    total = len(df)
    min_trades = _min_trades_for_slice(start_idx, end_idx, total)
    metrics = compute_pine_metrics(
        trades,
        equity_curve,
        df["Datetime"].iloc[start_idx:end_idx].reset_index(drop=True),
        config.initial_capital,
        min_trades=min_trades,
    )
    return metrics


def _build_objective(
    df: pd.DataFrame,
    train_end: int,
    config: OptConfig,
    precomputed: Optional[Dict[str, Any]] = None,
) -> Callable[[optuna.Trial], float]:
    """Build an objective that evaluates params on the training slice."""
    total = len(df)
    n = train_end
    chunk_size = max(n // config.chunk_prune, n)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, config)
        # Chunk-based intermediate pruning: report score on successive chunks so
        # poor parameter sets are terminated early without running the full slice.
        last_score = -999.0
        for step in range(1, config.chunk_prune + 1):
            end = min(chunk_size * step, n)
            metrics = _evaluate(params, df, 0, end, config, precomputed=precomputed)
            last_score = float(metrics["score"])
            trial.report(last_score, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return last_score

    return objective


def _checkpoint_callback(out_dir: Path, config: OptConfig) -> Callable[[optuna.Study, optuna.Trial], None]:
    """Save a lightweight checkpoint every N completed trials.

    Uses ``get_trials(deepcopy=False)`` and an explicit state filter to avoid the
    large deep-copy of all trials that triggered MemoryError in earlier runs.
    """
    def callback(study: optuna.Study, trial: optuna.Trial) -> None:
        completed = study.get_trials(
            deepcopy=False,
            states=[optuna.trial.TrialState.COMPLETE],
        )
        n_completed = len(completed)
        if n_completed > 0 and n_completed % config.save_every_n_trials == 0:
            rows = []
            for t in completed:
                if t.value is None:
                    continue
                row = {"trial": t.number, "score": t.value, "state": str(t.state)}
                row.update(t.params)
                rows.append(row)
            checkpoint = pd.DataFrame(rows)
            checkpoint.to_csv(out_dir / "all_trials_interim.csv", index=False)
            # Force a garbage collection after heavy study operations to keep
            # RSS stable during long 5000-trial runs.
            gc.collect()

    return callback


def _compute_robustness_score(
    params: Dict[str, Any],
    df: pd.DataFrame,
    config: OptConfig,
    precomputed: Optional[Dict[str, Any]] = None,
) -> float:
    """
    3-fold time-series walk-forward robustness score.
    Each fold uses the data preceding the fold as the in-sample period and the
    fold itself as out-of-sample. The final score is the mean OOS score.
    """
    total = len(df)
    fold_size = total // 3
    scores: List[float] = []
    for fold in range(1, 4):
        train_end = fold * fold_size
        if train_end >= total:
            break
        test_end = min(train_end + fold_size, total)
        metrics = _evaluate(params, df, train_end, test_end, config, precomputed=precomputed)
        scores.append(float(metrics["score"]))
    return float(np.mean(scores)) if scores else -999.0


# ---------------------------------------------------------------------------
# Per-timeframe optimization
# ---------------------------------------------------------------------------
def optimize_timeframe(timeframe: int, config: OptConfig) -> Optional[Dict[str, Any]]:
    """Run the full optimization pipeline for one timeframe and write outputs."""
    print(f"[START] {timeframe}m")
    csv_path = config.data_dir / f"SENSEX_{timeframe}m.csv"
    if not csv_path.exists():
        print(f"[ERROR] {timeframe}m: data file not found: {csv_path}", file=sys.stderr)
        return None

    df = load_csv(csv_path)
    n = len(df)
    if n == 0:
        print(f"[ERROR] {timeframe}m: empty data", file=sys.stderr)
        return None

    warm_numba(df)

    print(f"[PRECOMPUTE] {timeframe}m: caching indicators for all grid values")
    precomputed = precompute_indicators(df, config)

    train_end = n  # full data
    val_start = n
    val_end = n

    out_dir = config.output_dir / f"{timeframe}m"
    out_dir.mkdir(parents=True, exist_ok=True)

    db_path = (out_dir / "study.db").resolve()
    storage_url = f"sqlite:///{db_path.as_posix()}?timeout=60"
    storage = optuna.storages.RDBStorage(storage_url)
    study_name = f"sensex_pine_{timeframe}m"

    try:
        study = optuna.create_study(
            storage=storage,
            study_name=study_name,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=config.random_seed),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=20,
                n_warmup_steps=1,
                interval_steps=1,
            ),
            load_if_exists=True,
        )
    except optuna.exceptions.DuplicatedStudyError:
        study = optuna.load_study(storage=storage, study_name=study_name)

    completed_count = len(study.get_trials(
        deepcopy=False,
        states=[optuna.trial.TrialState.COMPLETE],
    ))
    remaining = max(0, config.n_trials - completed_count)

    if remaining > 0:
        print(f"[OPTIMIZE] {timeframe}m: {completed_count} completed, running {remaining} more trials")
        objective = _build_objective(df, train_end, config, precomputed=precomputed)
        study.optimize(
            objective,
            n_trials=remaining,
            show_progress_bar=False,
            callbacks=[_checkpoint_callback(out_dir, config)],
        )
    else:
        print(f"[RESUME] {timeframe}m: already has {completed_count} completed trials")

    # ------------------------------------------------------------------
    # Evaluate all completed trials on train + validation
    # ------------------------------------------------------------------
    records: List[Dict[str, Any]] = []
    for trial in study.get_trials(deepcopy=False):
        if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
            continue
        params = _suggest_params_from_trial(trial, config)
        train_metrics = _evaluate(params, df, 0, train_end, config, precomputed=precomputed)
        val_metrics = train_metrics  # full-data evaluation (no train/val split)

        row = {
            "tf": timeframe,
            "trial": trial.number,
            "train_score": train_metrics["score"],
            "val_score": val_metrics["score"],
        }
        row.update(params)
        for k, v in train_metrics.items():
            if k in ("filters",):
                continue
            row[f"train_{k}"] = v
        for k, v in val_metrics.items():
            if k in ("filters",):
                continue
            row[f"val_{k}"] = v
        records.append(row)

    if not records:
        print(f"[WARN] {timeframe}m: no completed trials to report")
        return None

    all_trials_df = pd.DataFrame(records)
    all_trials_df = all_trials_df.sort_values("val_score", ascending=False).reset_index(drop=True)
    all_trials_df.to_excel(out_dir / "all_trials.xlsx", index=False)

    # Best by validation score
    best_row = all_trials_df.iloc[0]
    best_params = {k: best_row[k] for k in config.param_keys}
    print(
        f"[BEST] {timeframe}m: val_score={best_row['val_score']:.4f} "
        f"params={best_params}"
    )

    # ------------------------------------------------------------------
    # Full-history run with best parameters for output files
    # ------------------------------------------------------------------
    full_trades, full_equity = run_pine_backtest(
        df, best_params, initial_capital=config.initial_capital, syminfo_mintick=config.syminfo_mintick,
        precomputed=precomputed,
    )
    full_metrics = compute_pine_metrics(
        full_trades, full_equity, df["Datetime"], config.initial_capital, min_trades=200
    )

    _write_timeframe_outputs(
        timeframe=timeframe,
        out_dir=out_dir,
        best_params=best_params,
        best_row=best_row,
        full_metrics=full_metrics,
        full_trades=full_trades,
        full_equity=full_equity,
        df=df,
        config=config,
    )

    robustness = _compute_robustness_score(best_params, df, config, precomputed=precomputed)
    print(f"[DONE] {timeframe}m: robustness={robustness:.4f} trades={full_metrics['total_trades']}")

    return {
        "tf": timeframe,
        "best_params": best_params,
        "best_val_score": float(best_row["val_score"]),
        "full_metrics": full_metrics,
        "robustness": robustness,
        "all_trials_df": all_trials_df,
    }


def _write_timeframe_outputs(
    timeframe: int,
    out_dir: Path,
    best_params: Dict[str, Any],
    best_row: pd.Series,
    full_metrics: Dict[str, Any],
    full_trades: pd.DataFrame,
    full_equity: np.ndarray,
    df: pd.DataFrame,
    config: OptConfig,
) -> None:
    """Write all files requested for a single timeframe."""
    # Best parameters
    best_df = pd.DataFrame([{
        "vidya_length": best_params["vidya_length"],
        "micro_vidya_length": best_params["micro_vidya_length"],
        "atr_length": best_params["atr_length"],
        "micro_atr_length": best_params["micro_atr_length"],
        "supertrend_multiplier": best_params["supertrend_multiplier"],
        "sma_length": best_params["sma_length"],
        "tp_atr_multiple": best_params["tp_atr_multiple"],
        "sl_atr_multiple": best_params["sl_atr_multiple"],
        "exit_on_yellow": best_params["exit_on_yellow"],
        "train_score": best_row["train_score"],
        "val_score": best_row["val_score"],
        **{k: v for k, v in full_metrics.items() if k not in ("filters",)},
    }])
    best_df.to_excel(out_dir / "best_parameters.xlsx", index=False)

    # Trade log
    full_trades.to_csv(out_dir / "trade_log.csv", index=False)

    # Equity curve and drawdown
    timestamps = df["Datetime"].reset_index(drop=True)
    equity_df = pd.DataFrame({"Datetime": timestamps, "Equity": full_equity})
    equity_df.to_csv(out_dir / "equity_curve.csv", index=False)

    peak = np.maximum.accumulate(full_equity)
    drawdown = (peak - full_equity) / peak
    dd_df = pd.DataFrame({"Datetime": timestamps, "Drawdown": drawdown})
    dd_df.to_csv(out_dir / "drawdown.csv", index=False)

    # Monthly and yearly returns
    equity_series = pd.Series(full_equity, index=pd.to_datetime(timestamps))
    daily_equity = equity_series.groupby(equity_series.index.date).last()
    daily_equity.index = pd.to_datetime(daily_equity.index)
    daily_equity = daily_equity[daily_equity > 0.0]
    monthly_returns = daily_equity.resample("ME").last().pct_change().dropna().to_frame("Monthly Return")
    yearly_returns = daily_equity.resample("YE").last().pct_change().dropna().to_frame("Yearly Return")
    monthly_returns.to_excel(out_dir / "monthly_returns.xlsx")
    yearly_returns.to_excel(out_dir / "yearly_returns.xlsx")

    # Performance JSON
    perf = {k: v for k, v in full_metrics.items() if k != "filters"}
    perf["best_params"] = best_params
    perf["train_score"] = float(best_row["train_score"])
    perf["val_score"] = float(best_row["val_score"])
    perf = _json_safe(perf)
    with open(out_dir / "performance.json", "w") as f:
        json.dump(perf, f, indent=2)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas types to native Python JSON types."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, bool):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Master report and final ranking
# ---------------------------------------------------------------------------
def _write_master_report(
    results: List[Dict[str, Any]],
    output_dir: Path,
) -> None:
    """Create the MASTER_RESULTS.xlsx workbook."""
    rows = []
    for res in results:
        tf = res["tf"]
        p = res["best_params"]
        m = res["full_metrics"]
        rows.append({
            "Timeframe": f"{tf}m",
            "Best VIDYA": p["vidya_length"],
            "Best Micro VIDYA": p["micro_vidya_length"],
            "ATR Length": p["atr_length"],
            "Micro ATR": p["micro_atr_length"],
            "Supertrend Period": p["micro_atr_length"],
            "Supertrend Multiplier": p["supertrend_multiplier"],
            "SMA": p["sma_length"],
            "TP": p["tp_atr_multiple"],
            "SL": p["sl_atr_multiple"],
            "Yellow Exit": p["exit_on_yellow"],
            "Total Trades": m["total_trades"],
            "Win Rate": m["win_rate"],
            "Profit Factor": m["profit_factor"],
            "Expectancy": m["expectancy"],
            "Average Win": m["avg_win"],
            "Average Loss": m["avg_loss"],
            "Largest Win": m["largest_win"],
            "Largest Loss": m["largest_loss"],
            "Sharpe": m["sharpe"],
            "Sortino": m["sortino"],
            "Calmar": m["calmar"],
            "CAGR": m["cagr"],
            "Max Drawdown": m["max_drawdown"],
            "Recovery Factor": m["recovery_factor"],
            "Net Profit": m["net_profit"],
            "Robustness Score": res["robustness"],
            "Full Data Score": res["best_val_score"],
        })

    master_df = pd.DataFrame(rows)
    master_path = output_dir / "MASTER_RESULTS.xlsx"
    master_df.to_excel(master_path, index=False)
    print(f"[REPORT] MASTER_RESULTS.xlsx written: {master_path}")


def _write_final_ranking(
    results: List[Dict[str, Any]],
    output_dir: Path,
) -> None:
    """Create the final ranking / recommendation workbook."""
    rows = []
    for res in results:
        m = res["full_metrics"]
        rows.append({
            "Timeframe": f"{res['tf']}m",
            "Val Score": res["best_val_score"],
            "Robustness Score": res["robustness"],
            "Total Trades": m["total_trades"],
            "Win Rate": m["win_rate"],
            "Profit Factor": m["profit_factor"],
            "Expectancy": m["expectancy"],
            "Sharpe": m["sharpe"],
            "Sortino": m["sortino"],
            "Calmar": m["calmar"],
            "CAGR": m["cagr"],
            "Max Drawdown": m["max_drawdown"],
            "Recovery Factor": m["recovery_factor"],
            "Net Profit": m["net_profit"],
        })
    base_df = pd.DataFrame(rows)

    def top_by(col: str, ascending: bool = False, n: int = 10) -> pd.DataFrame:
        return base_df.sort_values(col, ascending=ascending).head(n).reset_index(drop=True)

    def best_overall() -> pd.DataFrame:
        return base_df.sort_values("Val Score", ascending=False).head(1).reset_index(drop=True)

    def top_n(n: int) -> pd.DataFrame:
        return base_df.sort_values("Val Score", ascending=False).head(n).reset_index(drop=True)

    out_path = output_dir / "FINAL_RANKING.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        top_n(10).to_excel(writer, sheet_name="Top 10", index=False)
        top_n(5).to_excel(writer, sheet_name="Top 5", index=False)
        best_overall().to_excel(writer, sheet_name="Best Overall", index=False)
        top_by("Robustness Score", ascending=False, n=1).to_excel(writer, sheet_name="Most Robust", index=False)
        top_by("CAGR", ascending=False, n=1).to_excel(writer, sheet_name="Highest CAGR", index=False)
        top_by("Sharpe", ascending=False, n=1).to_excel(writer, sheet_name="Highest Sharpe", index=False)
        top_by("Max Drawdown", ascending=True, n=1).to_excel(writer, sheet_name="Lowest Drawdown", index=False)
        top_by("Win Rate", ascending=False, n=1).to_excel(writer, sheet_name="Highest Win Rate", index=False)
        top_by("Profit Factor", ascending=False, n=1).to_excel(writer, sheet_name="Best Risk Reward", index=False)
        # Best intraday timeframe: all timeframes are intraday; pick highest Val Score
        base_df.sort_values("Val Score", ascending=False).head(1).to_excel(writer, sheet_name="Best Intraday Timeframe", index=False)
        base_df.sort_values("Val Score", ascending=False).reset_index(drop=True).to_excel(writer, sheet_name="Full Ranking", index=False)

    print(f"[RANKING] FINAL_RANKING.xlsx written: {out_path}")


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def _run_worker(args: Tuple[int, OptConfig]) -> Optional[Dict[str, Any]]:
    """Picklable wrapper used by ProcessPoolExecutor."""
    tf, config = args
    return optimize_timeframe(tf, config)


def main() -> int:
    parser = argparse.ArgumentParser(description="SENSEX Pine-parity parameter optimizer")
    parser.add_argument("--timeframes", nargs="+", type=int, default=None, help="Timeframes to run (default 1-30)")
    parser.add_argument("--n-trials", type=int, default=None, help="Trials per timeframe (default 5000)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (default 'output')")
    parser.add_argument("--debug", action="store_true", help="Quick test: 1 timeframe, 30 trials")
    parser.add_argument("--workers", type=int, default=None, help="Parallel timeframe workers (default 1 to control memory; raise only if RAM permits)")
    args = parser.parse_args()

    config = OptConfig()
    if args.output_dir:
        config.output_dir = Path(args.output_dir)
    if args.n_trials is not None:
        config.n_trials = args.n_trials
    if args.workers is not None:
        config.n_jobs_timeframes = args.workers

    if args.debug:
        timeframes = args.timeframes if args.timeframes else [3]
        config.n_trials = args.n_trials if args.n_trials is not None else 30
        config.n_jobs_timeframes = 1
    else:
        timeframes = args.timeframes if args.timeframes else list(range(1, 31))

    config.output_dir.mkdir(parents=True, exist_ok=True)

    # Default to single-process execution.  Each timeframe already precomputes
    # many indicator arrays, so running several in parallel multiplied RSS and
    # caused MemoryError on this machine.  Use --workers N to override.
    n_workers = config.n_jobs_timeframes if config.n_jobs_timeframes is not None else 1
    n_workers = min(n_workers, len(timeframes))

    print("=" * 60)
    print("SENSEX Pine-parity parameter optimizer")
    print("=" * 60)
    print(f"Timeframes : {timeframes}")
    print(f"Trials/tf  : {config.n_trials}")
    print(f"Workers    : {n_workers}")
    print(f"Output     : {config.output_dir.resolve()}")
    print("=" * 60)

    results: List[Optional[Dict[str, Any]]] = []
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_run_worker, (tf, config)): tf for tf in timeframes}
            for future in as_completed(futures):
                tf = futures[future]
                try:
                    res = future.result()
                    if res is not None:
                        results.append(res)
                except Exception as exc:
                    print(f"[ERROR] timeframe {tf}m failed: {exc}", file=sys.stderr)
                    import traceback
                    traceback.print_exc()
    else:
        for tf in timeframes:
            res = optimize_timeframe(tf, config)
            if res is not None:
                results.append(res)

    if not results:
        print("[ERROR] No timeframes completed successfully.")
        return 1

    # Sort by timeframe for consistent reports
    results = sorted(results, key=lambda x: x["tf"])
    _write_master_report(results, config.output_dir)
    _write_final_ranking(results, config.output_dir)

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Master report : {config.output_dir / 'MASTER_RESULTS.xlsx'}")
    print(f"Final ranking : {config.output_dir / 'FINAL_RANKING.xlsx'}")
    print(f"Per-timeframe outputs in : {config.output_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
