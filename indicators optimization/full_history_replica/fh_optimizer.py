import itertools
import pandas as pd
import numpy as np
import concurrent.futures
import os
import multiprocessing
from full_history_replica.fh_backtester import run_backtest
from full_history_replica.fh_ranking import calculate_metrics

def _generate_param_combinations(param_grid):
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))

def _get_exit_models():
    import full_history_replica.fh_config as config
    models = []
    for tp in config.TP_POINTS_LIST:
        for sl in config.SL_POINTS_LIST:
            models.append({'type': 'fixed', 'tp': tp, 'sl': sl, 'name': f"TP{tp}_SL{sl}"})
            
    for rr in config.RR_RATIOS:
        for sl in config.RR_SL_POINTS:
            tp = int(sl * rr)
            models.append({'type': 'fixed', 'tp': tp, 'sl': sl, 'name': f"RR{rr}_SL{sl}"})
            
    models.append({'type': 'indicator', 'tp': None, 'sl': None, 'name': "Indicator Reverse"})
    models.append({'type': 'next_candle', 'tp': None, 'sl': None, 'name': "Next Candle Close"})
    return models

def compute_yearly_breakdown(trades_df, ind_name, params_str, tf, exit_model_name, hp_str):
    yearly_rows = []
    if trades_df.empty:
        return yearly_rows
        
    trades_df['Date'] = pd.to_datetime(trades_df['Date'])
    trades_df['Year'] = trades_df['Date'].dt.year
    
    for yr in range(2021, 2027):
        sub = trades_df[trades_df['Year'] == yr]
        t_count = len(sub)
        if t_count == 0:
            yearly_rows.append({
                'Indicator': ind_name, 'Parameters': params_str, 'Timeframe': tf, 'Exit Model': exit_model_name, 'Holding Period': hp_str,
                'Year': yr, 'Trades': 0, 'Winners': 0, 'Losers': 0, 'Win Rate %': 0.0, 'Points': 0.0, 'Gross P&L': 0.0, 'Net P&L': 0.0, 'Avg P&L/Trade': 0.0
            })
            continue
            
        wins = len(sub[sub['Points'] > 0])
        losses = len(sub[sub['Points'] <= 0])
        wr = (wins / t_count) * 100.0
        pts = sub['Points'].sum()
        gross = pts * 50.0
        net = sub['P&L'].sum()
        avg_pnl = net / t_count
        
        yearly_rows.append({
            'Indicator': ind_name, 'Parameters': params_str, 'Timeframe': tf, 'Exit Model': exit_model_name, 'Holding Period': hp_str,
            'Year': yr, 'Trades': t_count, 'Winners': wins, 'Losers': losses, 'Win Rate %': round(wr, 2),
            'Points': round(pts, 2), 'Gross P&L': round(gross, 2), 'Net P&L': round(net, 2), 'Avg P&L/Trade': round(avg_pnl, 2)
        })
    return yearly_rows

def compute_intraday_behavior(trades_df, ind_name, params_str, tf, exit_model_name, hp_str):
    if trades_df.empty or hp_str != "Intraday":
        return None
        
    trades_df['Date'] = pd.to_datetime(trades_df['Date'])
    try:
        trades_df['Hour'] = [t.hour for t in trades_df['Entry Time']]
    except:
        trades_df['Hour'] = [int(str(t).split(':')[0]) for t in trades_df['Entry Time']]
    trades_df['Weekday'] = trades_df['Date'].dt.day_name()
    
    total_trades = len(trades_df)
    unique_days = trades_df['Date'].nunique()
    trades_per_day = round(total_trades / max(1, unique_days), 2)
    trades_per_month = round(total_trades / 67.0, 2) # ~67 months in 2021-2026 dataset
    
    e_time_dist = trades_df['Entry Time'].value_counts().head(3).to_dict()
    x_time_dist = trades_df['Exit Time'].value_counts().head(3).to_dict()
    
    morning_trades = len(trades_df[trades_df['Hour'] < 12])
    afternoon_trades = len(trades_df[trades_df['Hour'] >= 12])
    morning_pnl = trades_df[trades_df['Hour'] < 12]['P&L'].sum()
    afternoon_pnl = trades_df[trades_df['Hour'] >= 12]['P&L'].sum()
    
    return {
        'Indicator': ind_name, 'Parameters': params_str, 'Timeframe': tf, 'Exit Model': exit_model_name, 'Holding Period': hp_str,
        'Trades/Day': trades_per_day, 'Trades/Month': trades_per_month,
        'Avg Hold (Mins)': round(trades_df['Holding Minutes'].mean(), 1),
        'Med Hold (Mins)': round(trades_df['Holding Minutes'].median(), 1),
        'Min Hold (Mins)': round(trades_df['Holding Minutes'].min(), 1),
        'Max Hold (Mins)': round(trades_df['Holding Minutes'].max(), 1),
        'Top Entry Times': str(e_time_dist), 'Top Exit Times': str(x_time_dist),
        'Morning Trades (<12pm)': morning_trades, 'Afternoon Trades (>=12pm)': afternoon_trades,
        'Morning P&L (Rs)': round(morning_pnl, 2), 'Afternoon P&L (Rs)': round(afternoon_pnl, 2)
    }

def _worker_task(indicator_name, params_chunk, price_data, tf):
    from indicator_registry import get_registry
    from signal_adapters import generate_signals
    
    registry = get_registry()
    func = registry[indicator_name]['func']
    exit_models = _get_exit_models()
    
    results = []
    yearly_results = []
    behavior_results = []
    errors = []
    
    for params in params_chunk:
        try:
            ind_result = func(price_data, **params)
        except Exception as e:
            try:
                ind_result = func(price_data['Close'], **params)
            except Exception as e2:
                errors.append({
                    'Timeframe': tf, 'Indicator': indicator_name, 'Parameters': str(params),
                    'Error': str(e2), 'Severity': 'Skipped Config'
                })
                continue
                
        try:
            signals = generate_signals(indicator_name, ind_result, price_data)
        except Exception as e:
            errors.append({
                'Timeframe': tf, 'Indicator': indicator_name, 'Parameters': str(params),
                'Error': str(e), 'Severity': 'Signal Generation Error'
            })
            continue
            
        if not signals.any():
            continue
            
        for model in exit_models:
            for holding_days in [0, 3, 15]:
                try:
                    trades_df = run_backtest(price_data, signals, tp_points=model['tp'], sl_points=model['sl'], exit_model=model['type'], max_holding_days=holding_days)
                except Exception as e:
                    errors.append({
                        'Timeframe': tf, 'Indicator': indicator_name, 'Parameters': str(params),
                        'Error': str(e), 'Severity': 'Backtest Execution Error'
                    })
                    continue
                    
                if trades_df.empty:
                    continue
                    
                hp_str = "Intraday" if holding_days == 0 else f"{holding_days}-Day Swing"
                metrics = calculate_metrics(trades_df)
                if metrics:
                    metrics['Indicator'] = indicator_name
                    metrics['Parameters'] = str(params)
                    metrics['Exit Model'] = model['name']
                    metrics['Holding Period'] = hp_str
                    metrics['Timeframe'] = tf
                    
                    results.append(metrics)
                    
                    # Only compute detailed breakdowns for non-failing candidates to save RAM
                    if not metrics.get('Fails Hard Criteria', True):
                        # Compute Year-wise Breakdown
                        y_rows = compute_yearly_breakdown(trades_df, indicator_name, str(params), tf, model['name'], hp_str)
                        yearly_results.extend(y_rows)
                        
                        # Compute Intraday Behavior if intraday
                        b_row = compute_intraday_behavior(trades_df, indicator_name, str(params), tf, model['name'], hp_str)
                        if b_row:
                            behavior_results.append(b_row)
                        
    return {
        'results': results,
        'yearly': yearly_results,
        'behavior': behavior_results,
        'errors': errors
    }

def optimize_indicator_full_history(indicator_name, info, price_data, tf):
    param_grid = info['param_grid']
    all_params = list(_generate_param_combinations(param_grid))
    
    if not all_params:
        return {'results': [], 'yearly': [], 'behavior': [], 'errors': []}
        
    num_cpus = max(1, multiprocessing.cpu_count() - 1)
    chunk_size = max(1, len(all_params) // (num_cpus * 4))
    chunks = [all_params[i:i + chunk_size] for i in range(0, len(all_params), chunk_size)]
    
    aggregated_results = []
    aggregated_yearly = []
    aggregated_behavior = []
    aggregated_errors = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus) as executor:
        futures = [executor.submit(_worker_task, indicator_name, chunk, price_data, tf) for chunk in chunks]
        for future in concurrent.futures.as_completed(futures):
            try:
                res_dict = future.result()
                aggregated_results.extend(res_dict['results'])
                aggregated_yearly.extend(res_dict['yearly'])
                aggregated_behavior.extend(res_dict['behavior'])
                aggregated_errors.extend(res_dict['errors'])
            except Exception as e:
                aggregated_errors.append({
                    'Timeframe': tf, 'Indicator': indicator_name, 'Parameters': 'N/A',
                    'Error': f"Process pool error: {str(e)}", 'Severity': 'Worker Failure'
                })
                
    return {
        'results': aggregated_results,
        'yearly': aggregated_yearly,
        'behavior': aggregated_behavior,
        'errors': aggregated_errors
    }
