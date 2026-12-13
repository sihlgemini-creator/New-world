"""Main pipeline: data -> validation -> baseline -> random search ->
walk-forward -> ranking -> robustness -> reports. Run:
    python main.py [--n-samples N] [--wf-samples N] [--skip-walk-forward]
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from optimizer_engine.data_loader import load_all  # noqa: E402
from optimizer_engine.indicator_engine import IndicatorCache  # noqa: E402
from optimizer_engine.cost_model import CostModel  # noqa: E402
from optimizer_engine.evaluator import Evaluator  # noqa: E402
from optimizer_engine.forward_movement_analyzer import (  # noqa: E402
    forward_movement, directional_accuracy)
from optimizer_engine.metrics import per_direction_metrics  # noqa: E402
from optimizer_engine.optimizer_random import run_random_search  # noqa: E402
from optimizer_engine.walk_forward import run_walk_forward  # noqa: E402
from optimizer_engine.strategy_ranker import (  # noqa: E402
    apply_eligibility, score_dataframe, pareto_frontier)
from optimizer_engine import reporting  # noqa: E402

log = logging.getLogger("optimizer")


def load_cfg(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = Path(path).resolve().parent if path else ROOT
    cfg["data"]["spot_dir"] = str((base / cfg["data"]["spot_dir"]).resolve())
    return cfg, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--wf-samples", type=int, default=None)
    ap.add_argument("--skip-walk-forward", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    t0 = time.time()
    cfg, base = load_cfg(args.config)
    results_dir = base / cfg["outputs"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = base / cfg.get("cache_dir", "cache")
    cost = CostModel.from_config(cfg)

    needed_tfs = sorted(set(cfg["optimizer"]["htf_tfs"])
                        | set(cfg["optimizer"]["entry_tfs"])
                        | {cfg["baseline"]["htf_tf"], cfg["baseline"]["entry_tf"],
                           cfg["data"]["finest_tf"], cfg["data"]["resample_from"]})
    log.info("loading timeframes: %s", needed_tfs)
    frames = load_all(cfg["data"], needed_tfs, log=log.info)
    bars1m = frames[cfg["data"]["finest_tf"]]
    quality = []
    for tf, df in frames.items():
        quality.append(
            f"{tf}M: rows={len(df)} range={df['Datetime'].min()} .. {df['Datetime'].max()} "
            f"invalid_ohlc={int((~df['ohlc_valid']).sum())}")
    date_range = f"{bars1m['Datetime'].min()} .. {bars1m['Datetime'].max()}"
    log.info("1M bars=%d, %s", len(bars1m), date_range)

    ind = IndicatorCache(frames, cache_dir)
    evaluator = Evaluator(frames, ind, bars1m,
                          entry_rule=cfg["optimizer"].get("entry_rule", "direction"),
                          allow_equal=cfg["baseline"].get("allow_equal_htf_close", False),
                          cost_model=cost)

    # ------------------------------------------------------------------
    # 1. Baseline
    # ------------------------------------------------------------------
    log.info("=== BASELINE ===")
    bcfg = dict(cfg["baseline"])
    bcfg["config_id"] = "BASELINE"
    bmet, btrades, bsig = evaluator.evaluate(bcfg)
    bdir = per_direction_metrics(btrades)
    log.info("baseline: signals=%d trades=%d win_rate=%.2f%% expectancy=%.4f%% "
             "PF=%.2f gross=%.2f%% maxDD=%.2f%%",
             len(bsig), bmet.get("n_trades", 0), bmet.get("win_rate_pct", np.nan),
             bmet.get("expectancy_pct", np.nan), bmet.get("profit_factor", np.nan),
             bmet.get("gross_pnl_pct", np.nan), bmet.get("max_drawdown_pct", np.nan))
    reporting.write_baseline_report(
        results_dir / "baseline_report.xlsx", bcfg, bmet, btrades, bsig, bdir,
        label=cost.label)
    btrades.to_csv(results_dir / "trade_ledger.csv", index=False)

    fm = forward_movement(bsig, bars1m, cfg["forward_movement"]["horizons_min"],
                          cfg["forward_movement"]["thresholds_pct"])
    fm.to_csv(results_dir / "signal_forward_movement.csv", index=False)
    fm_acc = directional_accuracy(fm, cfg["forward_movement"]["horizons_min"])

    # ------------------------------------------------------------------
    # 2. Random search over the full space (grid/Bayesian skipped by decision)
    # ------------------------------------------------------------------
    log.info("=== RANDOM SEARCH ===")
    opt_cfg = cfg["optimizer"]
    if args.n_samples:
        opt_cfg = dict(opt_cfg, n_samples=args.n_samples)
    results_df = run_random_search(evaluator, opt_cfg, results_dir, log=log.info)
    results_df["sharpe"] = results_df["sharpe_daily"]  # ranker weight name
    reporting.write_optimization_results(results_dir / "optimization_results.xlsx",
                                         results_df)

    # ------------------------------------------------------------------
    # 3. Ranking: eligibility + score + Pareto
    # ------------------------------------------------------------------
    log.info("=== RANKING ===")
    rank_cfg = cfg["ranking"]
    clean = results_df.dropna(subset=["n_trades"])
    scored_all = score_dataframe(clean, rank_cfg["weights"])
    elig = apply_eligibility(results_df, rank_cfg)
    log.info("eligibility: %d/%d pass (min_trades=%d, min_PF=%.2f, maxDD=%.1f)",
             len(elig), len(results_df), rank_cfg["min_trades"],
             rank_cfg["min_profit_factor"], rank_cfg["max_drawdown_pct"])
    scored = score_dataframe(elig, rank_cfg["weights"]) if len(elig) else scored_all
    top20 = scored.head(20).copy()
    reporting.write_top20(results_dir / "top_20_strategies.xlsx", top20,
                          fm_summary=fm_acc)
    pareto = pareto_frontier(elig if len(elig) else clean)
    pareto.to_csv(results_dir / "pareto_frontier.csv", index=False)

    best = scored.iloc[0].to_dict() if len(scored) else None
    best_cfg, best_met, best_trades = None, None, None
    if best:
        num_int = ("htf_tf", "entry_tf", "htf_rsi_length", "htf_rsi_ma_length",
                   "entry_rsi_length", "entry_rsi_ma_length", "max_holding_min")
        best_cfg = {k: (int(best[k]) if k in num_int else best[k])
                    for k in ["htf_tf", "entry_tf", "htf_rsi_length",
                              "htf_rsi_ma_length", "htf_rsi_ma_method",
                              "entry_rsi_length", "entry_rsi_ma_length",
                              "entry_rsi_ma_method", "sl_pct", "tp_pct",
                              "max_holding_min"]}
        best_cfg["entry_rule"] = opt_cfg.get("entry_rule", "direction")
        best_cfg["exit_eod"] = True
        best_met, best_trades, _ = evaluator.evaluate(best_cfg)
        log.info("best eligible config: %s", best_cfg)
        log.info("best metrics: trades=%s win=%.2f%% PF=%.2f gross=%.2f%% maxDD=%.2f%%",
                 best_met.get("n_trades"), best_met.get("win_rate_pct", np.nan),
                 best_met.get("profit_factor", np.nan),
                 best_met.get("gross_pnl_pct", np.nan),
                 best_met.get("max_drawdown_pct", np.nan))

    # ------------------------------------------------------------------
    # 4. Parameter-neighborhood stability (one-at-a-time perturbations)
    # ------------------------------------------------------------------
    stability = None
    if best_cfg:
        base_cfg = dict(best_cfg)
        neigh_rows = []
        dims = [("htf_tf", opt_cfg["htf_tfs"]), ("entry_tf", opt_cfg["entry_tfs"]),
                ("htf_rsi_length", opt_cfg["htf_rsi_lengths"]),
                ("htf_rsi_ma_length", opt_cfg["htf_rsi_ma_lengths"]),
                ("htf_rsi_ma_method", opt_cfg["ma_methods"]),
                ("entry_rsi_length", opt_cfg["entry_rsi_lengths"]),
                ("entry_rsi_ma_length", opt_cfg["entry_rsi_ma_lengths"]),
                ("entry_rsi_ma_method", opt_cfg["ma_methods"]),
                ("sl_pct", opt_cfg["sl_pcts"]), ("tp_pct", opt_cfg["tp_pcts"]),
                ("max_holding_min", opt_cfg["max_holding_mins"])]
        for dim, values in dims:
            for v in values:
                if v == base_cfg[dim]:
                    continue
                c = dict(base_cfg, **{dim: v})
                m, _, _ = evaluator.evaluate(c)
                if m.get("n_trades"):
                    neigh_rows.append({"dim": dim, "value": str(v),
                                       **{k: m.get(k, np.nan) for k in
                                          ("n_trades", "win_rate_pct",
                                           "expectancy_pct", "profit_factor",
                                           "gross_pnl_pct")}})
        stability = pd.DataFrame(neigh_rows)

    # ------------------------------------------------------------------
    # 5. Walk-forward + final OOS
    # ------------------------------------------------------------------
    folds_df = pd.DataFrame()
    oos = {}
    if not args.skip_walk_forward:
        log.info("=== WALK-FORWARD ===")
        wf_cfg = cfg["walk_forward"]
        if args.wf_samples:
            wf_cfg = dict(wf_cfg, n_samples_per_fold=args.wf_samples)
        all_days = bars1m["Datetime"].dt.date.unique()
        folds_df, oos = run_walk_forward(evaluator, opt_cfg, wf_cfg, rank_cfg,
                                         all_days, results_dir, log=log.info)
        log.info("walk-forward folds done; OOS trades=%s",
                 (oos.get("metrics") or {}).get("n_trades"))

    # ------------------------------------------------------------------
    # 6. Robustness slices: by year, time-of-day
    # ------------------------------------------------------------------
    def slices_for(trades, label):
        if trades is None or not len(trades):
            return pd.DataFrame(), pd.DataFrame()
        t = trades.copy()
        t["year"] = t["exit_time"].dt.year
        by_year = t.groupby("year").agg(
            n_trades=("pnl_pct", "size"),
            win_rate_pct=("pnl_pct", lambda s: (s > 0).mean() * 100),
            gross_pnl_pct=("pnl_pct", "sum")).reset_index()
        by_year.insert(0, "strategy", label)
        t["tod"] = t["entry_time"].dt.hour
        by_tod = t.groupby("tod").agg(
            n_trades=("pnl_pct", "size"),
            win_rate_pct=("pnl_pct", lambda s: (s > 0).mean() * 100),
            gross_pnl_pct=("pnl_pct", "sum")).reset_index()
        by_tod.insert(0, "strategy", label)
        return by_year, by_tod

    by_year_b, by_tod_b = slices_for(btrades, "baseline")
    by_year_o, by_tod_o = slices_for(best_trades, "best_optimized")
    by_year = pd.concat([by_year_b, by_year_o], ignore_index=True)
    by_tod = pd.concat([by_tod_b, by_tod_o], ignore_index=True)
    oos_trades = oos.get("trades")
    oos_n_trades = len(oos_trades) if isinstance(oos_trades, pd.DataFrame) else None
    reporting.write_robustness(results_dir / "robustness_report.xlsx", by_year,
                               by_tod, folds_df,
                               oos.get("metrics"), oos_n_trades,
                               stability_df=stability)

    # ------------------------------------------------------------------
    # 7. Summary text + data quality report
    # ------------------------------------------------------------------
    def _m(d, k):
        v = (d or {}).get(k, np.nan)
        try:
            return f"{float(v):.3f}"
        except (TypeError, ValueError):
            return str(v)

    sections = [
        ("DATA", quality + [f"date range: {date_range}",
                            f"costs: {cost.label} (all zero)"]),
        ("METHOD", [
            "random search ONLY over the full parameter space (staged grid and "
            "Bayesian methods SKIPPED by user decision)",
            f"seed={opt_cfg['seed']}  n_configs_tested={len(results_df)}",
            "entry at next candle open after signal; SL/TP resolved on 1M bars, "
            "stop-first when both in one bar; time & EOD exits; GROSS P&L"]),
        ("BASELINE", [f"{k} = {v}" for k, v in bcfg.items()
                      if k != "config_id"] + [
            f"signals={len(bsig)} trades={bmet.get('n_trades')}",
            f"win_rate={_m(bmet,'win_rate_pct')}% expectancy={_m(bmet,'expectancy_pct')}%",
            f"realized_rr={_m(bmet,'realized_rr')} planned_rr={_m(bmet,'planned_rr')}",
            f"profit_factor={_m(bmet,'profit_factor')} gross_pnl={_m(bmet,'gross_pnl_pct')}%",
            f"maxDD={_m(bmet,'max_drawdown_pct')}% sharpe={_m(bmet,'sharpe_daily')}"]),
        ("OPTIMIZATION", [
            f"configs tested: {len(results_df)}",
            f"eligible (min_trades>={rank_cfg['min_trades']}, "
            f"PF>={rank_cfg['min_profit_factor']}, DD<={rank_cfg['max_drawdown_pct']}%): {len(elig)}",
            f"pareto frontier size: {len(pareto)}"]),
        ("BEST ELIGIBLE CONFIG", [f"{k} = {v}" for k, v in (best_cfg or {}).items()] + [
            f"trades={_m(best_met,'n_trades')} win_rate={_m(best_met,'win_rate_pct')}%",
            f"realized_rr={_m(best_met,'realized_rr')} expectancy={_m(best_met,'expectancy_pct')}%",
            f"gross_pnl={_m(best_met,'gross_pnl_pct')}% maxDD={_m(best_met,'max_drawdown_pct')}%"]),
        ("BASELINE vs OPTIMIZED", [
            f"win_rate:   {_m(bmet,'win_rate_pct')}%  ->  {_m(best_met,'win_rate_pct')}%",
            f"realized RR: {_m(bmet,'realized_rr')}  ->  {_m(best_met,'realized_rr')}",
            f"expectancy: {_m(bmet,'expectancy_pct')}%  ->  {_m(best_met,'expectancy_pct')}%",
            f"gross P&L:  {_m(bmet,'gross_pnl_pct')}%  ->  {_m(best_met,'gross_pnl_pct')}%",
            f"maxDD:      {_m(bmet,'max_drawdown_pct')}%  ->  {_m(best_met,'max_drawdown_pct')}%",
            f"profit factor: {_m(bmet,'profit_factor')}  ->  {_m(best_met,'profit_factor')}"]),
        ("WALK-FORWARD / OOS",
         ([f"OOS trades={_m(oos.get('metrics'),'n_trades')} "
           f"win_rate={_m(oos.get('metrics'),'win_rate_pct')}% "
           f"expectancy={_m(oos.get('metrics'),'expectancy_pct')}%"]
          if oos.get("metrics") else ["walk-forward skipped"]) +
         ([f"folds: {len(folds_df)}"] if len(folds_df) else [])),
        ("NEIGHBORHOOD STABILITY", [
            f"one-at-a-time perturbations around best config evaluated: "
            f"{0 if stability is None else len(stability)}",
            "see robustness_report.xlsx / NeighborhoodStability sheet"]),
        ("FORWARD MOVEMENT (baseline)", fm_acc.to_string(index=False).splitlines()),
        ("OUTPUTS", sorted(p.name for p in results_dir.iterdir())),
    ]
    reporting.optimization_summary_txt(results_dir / "optimization_summary.txt",
                                       sections)
    reporting.data_quality_report(results_dir / "data_quality_report.txt",
                                  ["DATA QUALITY REPORT", "=" * 60, ""] + quality)
    log.info("done in %.1fs; outputs in %s", time.time() - t0, results_dir)


if __name__ == "__main__":
    main()
