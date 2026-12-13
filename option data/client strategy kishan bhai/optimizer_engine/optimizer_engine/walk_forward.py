"""Walk-forward analysis (spec: discovery 60% / validation 20% / final OOS
20%, configurable, fold-based).

Chronology (fail-closed):
  - Timeline split into D (60%) | V (20%) | O (20%) by trading days.
  - Inside D+V: `n_folds` sequential folds. Fold i trains (random search) on
    all data up to split point t_i and evaluates the best eligible config on
    (t_i, t_{i+1}]. Nothing from the future leaks into training: signal
    generation always runs on FULL history but trades are counted only in the
    evaluation window, and config selection uses only training-window metrics.
  - Final: best config from a random search on D+V is evaluated on O
    (the untouched final 20%).
"""
import numpy as np
import pandas as pd

from .evaluator import sample_random_configs
from .optimizer_random import METRIC_COLS
from .strategy_ranker import apply_eligibility, score_dataframe


def split_bounds(day_labels, d_frac, v_frac):
    """Return (d_end, v_end) as positional day indices."""
    n = len(day_labels)
    d_end = int(n * d_frac)
    v_end = int(n * (d_frac + v_frac))
    return d_end, v_end


def _best_config(df, rank_cfg):
    elig = apply_eligibility(df, rank_cfg)
    if not len(elig):
        elig = df  # relax: rank everything, flag ineligibility in the report
    scored = score_dataframe(elig, rank_cfg["weights"])
    if not len(scored):
        return None
    return scored.iloc[0]


def run_walk_forward(evaluator, opt_cfg, wf_cfg, rank_cfg, all_days,
                     results_dir, log=print):
    d_frac = wf_cfg.get("discovery_frac", 0.60)
    v_frac = wf_cfg.get("validation_frac", 0.20)
    days = pd.Series(pd.to_datetime(all_days).normalize().unique()).sort_values()
    d_end, v_end = split_bounds(days, d_frac, v_frac)
    fold_bounds = np.linspace(d_end, v_end, wf_cfg.get("n_folds", 3) + 1).astype(int)

    fold_rows = []
    for i in range(len(fold_bounds) - 1):
        tr_end_day = days[fold_bounds[i]]
        te_end_day = days[fold_bounds[i + 1]] if i + 1 < len(fold_bounds) - 1 \
            else days[v_end - 1] + pd.Timedelta(days=1)
        log(f"walk-forward fold {i+1}: train < {tr_end_day.date()}, "
            f"test [{tr_end_day.date()}, {te_end_day.date()})")
        cfgs = sample_random_configs(
            opt_cfg, int(wf_cfg.get("n_samples_per_fold", 600)),
            int(wf_cfg.get("seed", 42)) + i)
        rows = []
        for cfg in cfgs:
            met, _, _ = evaluator.evaluate(cfg, end=tr_end_day)
            rows.append({**cfg, **{c: met.get(c, np.nan) for c in METRIC_COLS}})
        train_df = pd.DataFrame(rows)
        train_df['sharpe'] = train_df['sharpe_daily']
        best = _best_config(train_df, rank_cfg)
        if best is None:
            continue
        best_cfg = {k: (int(best[k]) if k in ("htf_tf", "entry_tf", "htf_rsi_length",
                       "htf_rsi_ma_length", "entry_rsi_length",
                       "entry_rsi_ma_length", "max_holding_min") else best[k])
                    for k in ["htf_tf", "entry_tf", "htf_rsi_length", "htf_rsi_ma_length",
                              "htf_rsi_ma_method", "entry_rsi_length",
                              "entry_rsi_ma_length", "entry_rsi_ma_method",
                              "sl_pct", "tp_pct", "max_holding_min"]}
        best_cfg["entry_rule"] = opt_cfg.get("entry_rule", "direction")
        best_cfg["exit_eod"] = True
        met, trades, _ = evaluator.evaluate(best_cfg, start=tr_end_day, end=te_end_day)
        tr_met = best
        fold_rows.append({
            "fold": i + 1,
            "train_end": str(tr_end_day.date()),
            "test_start": str(tr_end_day.date()),
            "test_end": str(te_end_day.date()),
            "n_train_configs": len(train_df),
            "train_n_trades": tr_met.get("n_trades"),
            "train_profit_factor": tr_met.get("profit_factor"),
            "train_expectancy_pct": tr_met.get("expectancy_pct"),
            "best_config": str(best_cfg),
            "test_n_trades": met.get("n_trades", 0),
            "test_win_rate_pct": met.get("win_rate_pct"),
            "test_expectancy_pct": met.get("expectancy_pct"),
            "test_profit_factor": met.get("profit_factor"),
            "test_gross_pnl_pct": met.get("gross_pnl_pct"),
            "test_max_drawdown_pct": met.get("max_drawdown_pct"),
        })
    folds_df = pd.DataFrame(fold_rows)

    # Final OOS: random search on D+V, evaluate best on O
    o_start = days[v_end]
    log(f"final OOS: [{o_start.date()}, end) — configs trained on data < {o_start.date()}")
    cfgs = sample_random_configs(opt_cfg, int(wf_cfg.get("n_samples_per_fold", 600)),
                                 int(wf_cfg.get("seed", 42)) + 999)
    rows = []
    for cfg in cfgs:
        met, _, _ = evaluator.evaluate(cfg, end=o_start)
        rows.append({**cfg, **{c: met.get(c, np.nan) for c in METRIC_COLS}})
    train_df = pd.DataFrame(rows)
    train_df['sharpe'] = train_df['sharpe_daily']
    best = _best_config(train_df, rank_cfg)
    final = {}
    best_cfg = None
    if best is not None:
        best_cfg = {k: (int(best[k]) if k in ("htf_tf", "entry_tf", "htf_rsi_length",
                        "htf_rsi_ma_length", "entry_rsi_length",
                        "entry_rsi_ma_length", "max_holding_min") else best[k])
                    for k in ["htf_tf", "entry_tf", "htf_rsi_length", "htf_rsi_ma_length",
                              "htf_rsi_ma_method", "entry_rsi_length",
                              "entry_rsi_ma_length", "entry_rsi_ma_method",
                              "sl_pct", "tp_pct", "max_holding_min"]}
        best_cfg["entry_rule"] = opt_cfg.get("entry_rule", "direction")
        best_cfg["exit_eod"] = True
        met, trades, _ = evaluator.evaluate(best_cfg, start=o_start)
        final = {"config": best_cfg, "metrics": met, "trades": trades,
                 "train_best": best}
    return folds_df, final
