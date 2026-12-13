import os
import sys
import yaml
import datetime
import optuna
import json
import numpy as np
import pandas as pd
import sqlite3
from joblib import Parallel, delayed

# Import strategy_optimizer functions and classes
from strategy_optimizer import (
    passes_acceptance_criteria,
    evaluate_strategy,
    make_sorting_key,
    generate_excel_report,
    generate_html_dashboard,
    LegConfig,
    StrategyConfig,
    PositionType,
    OptionType,
    options_data_cache,
    cached_load_daily_options_data,
    cached_load_spot_data
)

import engine.data_loader
# Apply monkeypatches to DataLoader
engine.data_loader.DataLoader.load_daily_options_data = cached_load_daily_options_data
engine.data_loader.DataLoader.load_spot_data = cached_load_spot_data

def evaluate_single_trial(t, train_dates, initial_cap, mult):
    params = t.params.copy()
    if params.get("main_reentry_limit") is None:
        params["main_reentry_limit"] = 0
    if params.get("lazy_reentry_limit") is None:
        params["lazy_reentry_limit"] = 0
        
    full_res = evaluate_strategy(params, train_dates, initial_cap, mult)
    full_res["trial_id"] = t.number
    full_res["params"] = params
    
    passed, reason = passes_acceptance_criteria(full_res)
    full_res["passed_acceptance"] = passed
    full_res["rejection_reason"] = reason
    return full_res

def main():
    study_name = "study_opt_run_20260729_114148"
    db_path = "output/optimization_results.db"
    config_path = "optimizer_config.yaml"
    
    print(f"Loading config from {config_path}...")
    with open(config_path, "r", encoding="utf-8") as f:
        opt_cfg = yaml.safe_load(f)
        
    print("Scanning option dates from data source...")
    symbol = "NIFTY"
    legs_cfg = [
        LegConfig(leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1, target_premium=25.0)
    ]
    temp_config = StrategyConfig(symbol=symbol, legs=legs_cfg)
    
    import re
    rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
    all_dates = []
    for root, _, files in os.walk(temp_config.options_data_root):
        for file in files:
            m = rx.match(file)
            if m:
                try:
                    day = int(m.group(2))
                    month = int(m.group(3))
                    year = int(m.group(4))
                    if 2019 <= year <= 2026:
                        all_dates.append(datetime.date(year, month, day))
                except ValueError:
                    pass
    all_dates = sorted(list(set(all_dates)))
    from engine.expiry_engine import ExpiryEngine
    ee = ExpiryEngine()
    holidays = ee.holidays
    get_expiry = lambda d: holidays.get(d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()), d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()))
    all_dates = [d for d in all_dates if d == get_expiry(d)]
    print(f"Found {len(all_dates)} weekly option expiry dates.")
    
    validation_mode = opt_cfg.get("validation_mode", "single_split")
    
    if validation_mode == "single_split":
        ds = opt_cfg["date_split"]
        tr_start = datetime.datetime.strptime(ds["train_start"], "%Y-%m-%d").date()
        tr_end = datetime.datetime.strptime(ds["train_end"], "%Y-%m-%d").date()
        te_start = datetime.datetime.strptime(ds["test_start"], "%Y-%m-%d").date()
        te_end = datetime.datetime.strptime(ds["test_end"], "%Y-%m-%d").date()
        
        train_dates = [d for d in all_dates if tr_start <= d <= tr_end]
        test_dates = [d for d in all_dates if te_start <= d <= te_end]
    else:
        wfw = opt_cfg["walk_forward_windows"][0]
        tr_start = datetime.datetime.strptime(wfw["train_start"], "%Y-%m-%d").date()
        tr_end = datetime.datetime.strptime(wfw["train_end"], "%Y-%m-%d").date()
        te_start = datetime.datetime.strptime(wfw["test_start"], "%Y-%m-%d").date()
        te_end = datetime.datetime.strptime(wfw["test_end"], "%Y-%m-%d").date()
        
        train_dates = [d for d in all_dates if tr_start <= d <= tr_end]
        test_dates = [d for d in all_dates if te_start <= d <= te_end]

    print(f"Loading study '{study_name}' from {db_path}...")
    study = optuna.load_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}?timeout=300"
    )
    
    initial_cap = float(opt_cfg.get("initial_capital", 2000.0))
    mult = float(opt_cfg.get("multiplier", 50.0))
    
    trials = study.trials
    completed_trials = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Total completed trials: {len(completed_trials)}")
    
    # Pre-warm spot data and options data caches in the parent process before forks
    print("Pre-warming data caches...")
    # Evaluate a dummy trial first to load the cache
    if completed_trials:
        evaluate_single_trial(completed_trials[0], train_dates[:10], initial_cap, mult)
    
    print("Evaluating all completed trials on full training dates in parallel...")
    evaluated_results = Parallel(n_jobs=-1)(
        delayed(evaluate_single_trial)(t, train_dates, initial_cap, mult)
        for t in completed_trials
    )
        
    passed_strategies = [r for r in evaluated_results if r["passed_acceptance"]]
    print(f"Strategies satisfying acceptance criteria: {len(passed_strategies)}")
    
    if not passed_strategies:
        print("WARNING: No strategies met the strict institutional criteria. Ranking all trials by Max Drawdown.")
        passed_strategies = sorted(evaluated_results, key=lambda x: x.get("max_drawdown_pct", 100.0))
    else:
        passed_strategies = sorted(passed_strategies, key=make_sorting_key)
        
    top_100 = passed_strategies[:100]
    top_20 = passed_strategies[:20]
    
    print("Running Out-of-Sample / Test Validation on Top 20 strategies...")
    for idx, strat in enumerate(top_20):
        test_res = evaluate_strategy(strat["params"], test_dates, initial_cap, mult)
        strat["test_metrics"] = test_res
        
        in_sample_cagr = strat["cagr"]
        out_sample_cagr = test_res.get("cagr", -100.0)
        strat["wfa_efficiency"] = out_sample_cagr / in_sample_cagr if in_sample_cagr > 0 else 0.0
        
        all_returns = list(strat["yearly_returns"].values()) + list(test_res.get("yearly_returns", {}).values())
        strat["yearly_variance"] = float(np.var(all_returns)) if all_returns else 0.0
        
    top_20 = sorted(top_20, key=lambda x: (-x["test_metrics"].get("cagr", -100.0), -x["wfa_efficiency"]))
    
    print("Calculating Parameter Importance using Optuna...")
    try:
        importance_cagr = optuna.importance.get_param_importances(study, target=lambda t: t.values[0])
        importance_dd = optuna.importance.get_param_importances(study, target=lambda t: t.values[1])
    except Exception as e:
        print(f"Could not compute parameter importance: {e}")
        importance_cagr = {k: 1.0 / len(study.best_trials[0].params) for k in study.best_trials[0].params.keys()} if study.best_trials else {}
        importance_dd = importance_cagr.copy()
        
    # Export Reports
    run_dir = f"output/{study_name}_final_reports"
    os.makedirs(run_dir, exist_ok=True)
    
    # Save CSV
    df_trials = pd.DataFrame([{
        "trial_id": r["trial_id"],
        "cagr": r["cagr"],
        "max_drawdown_pct": r["max_drawdown_pct"],
        "sharpe_ratio": r["sharpe_ratio"],
        "net_profit": r["net_profit"],
        "trade_count": r["trade_count"],
        "profit_factor": r["profit_factor"],
        "passed_acceptance": r["passed_acceptance"],
        **r["params"]
    } for r in evaluated_results])
    df_trials.to_csv(f"{run_dir}/trials_metrics.csv", index=False)
    
    # Save JSON history
    with open(f"{run_dir}/history.json", "w", encoding="utf-8") as f_json:
        json.dump({
            "run_id": study_name,
            "best_params": top_20[0]["params"] if top_20 else {},
            "importance_cagr": {k: float(v) for k, v in importance_cagr.items()},
            "importance_dd": {k: float(v) for k, v in importance_dd.items()}
        }, f_json, indent=4)
        
    print("Generating Excel Report...")
    generate_excel_report(run_dir, top_100, top_20, importance_cagr, importance_dd, evaluated_results)
    
    print("Generating Interactive HTML Dashboard...")
    generate_html_dashboard(run_dir, top_20, importance_cagr, importance_dd, study_name, df_trials)
    
    print("Copying final report and dashboard to output root...")
    import shutil
    shutil.copy2(f"{run_dir}/optimization_report.xlsx", "output/backtest_execution_report.xlsx")
    shutil.copy2(f"{run_dir}/dashboard.html", "output/dashboard.html")
    
    print(f"====================================================")
    print(f"REPORT GENERATION COMPLETE")
    print(f"Results exported successfully to: {run_dir}")
    print(f"Final Excel Report: output/backtest_execution_report.xlsx")
    print(f"Final Dashboard: output/dashboard.html")
    print(f"====================================================")

if __name__ == "__main__":
    main()
