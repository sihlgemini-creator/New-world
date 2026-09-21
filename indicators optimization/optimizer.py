import itertools
import pandas as pd
import numpy as np
import concurrent.futures
import os
import multiprocessing

def _generate_param_combinations(param_grid):
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))

def _get_exit_models():
    import config
    models = []
    # Fixed models
    for tp in config.TP_POINTS_LIST:
        for sl in config.SL_POINTS_LIST:
            models.append({'type': 'fixed', 'tp': tp, 'sl': sl, 'name': f"TP{tp}_SL{sl}"})
            
    # RR models
    for rr in config.RR_RATIOS:
        for sl in config.RR_SL_POINTS:
            tp = int(sl * rr)
            models.append({'type': 'fixed', 'tp': tp, 'sl': sl, 'name': f"RR{rr}_SL{sl}"})
            
    # Indicator models
    models.append({'type': 'indicator', 'tp': None, 'sl': None, 'name': "Indicator Reverse"})
    
    # Next Candle
    models.append({'type': 'next_candle', 'tp': None, 'sl': None, 'name': "Next Candle Close"})
    
    return models

def _worker_task(indicator_name, params_chunk, price_data):
    from indicator_registry import get_registry
    from signal_adapters import generate_signals
    from backtester import run_backtest
    from ranking import calculate_metrics
    
    registry = get_registry()
    func = registry[indicator_name]['func']
    exit_models = _get_exit_models()
    
    results = []
    for params in params_chunk:
        try:
            ind_result = func(price_data, **params)
        except Exception as e:
            try:
                ind_result = func(price_data['Close'], **params)
            except Exception as e2:
                continue
                
        try:
            signals = generate_signals(indicator_name, ind_result, price_data)
        except Exception:
            continue
            
        if not signals.any():
            continue
            
        for model in exit_models:
            for holding_days in [0, 3, 15]:
                trades_df = run_backtest(price_data, signals, tp_points=model['tp'], sl_points=model['sl'], exit_model=model['type'], max_holding_days=holding_days)
                
                if trades_df.empty:
                    continue
                    
                metrics = calculate_metrics(trades_df)
                if metrics:
                    metrics['Indicator'] = indicator_name
                    metrics['Parameters'] = str(params)
                    metrics['Exit Model'] = model['name']
                    metrics['Holding Period'] = "Intraday" if holding_days == 0 else f"{holding_days}-Day Swing"
                    
                    metrics['Raw Parameters'] = params
                    metrics['Raw Exit Model'] = model
                    metrics['Raw Holding Days'] = holding_days
                    
                    results.append(metrics)
                    
    return results

def optimize_indicator(indicator_name, info, price_data):
    """
    Optimizes a single indicator by testing all parameter combinations and exit models.
    Runs in parallel using ProcessPoolExecutor.
    """
    param_grid = info['param_grid']
    all_params = list(_generate_param_combinations(param_grid))
    
    if not all_params:
        return []
        
    num_cpus = max(1, multiprocessing.cpu_count() - 1)
    chunk_size = max(1, len(all_params) // (num_cpus * 4))
    
    chunks = [all_params[i:i + chunk_size] for i in range(0, len(all_params), chunk_size)]
    print(f"  -> Testing {len(all_params)} combinations across {len(chunks)} parallel chunks...")
    
    results = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus) as executor:
        futures = []
        for chunk in chunks:
            futures.append(executor.submit(_worker_task, indicator_name, chunk, price_data))
            
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            try:
                chunk_results = future.result()
                results.extend(chunk_results)
                if (i + 1) % 10 == 0:
                    print(f"     [Completed {i + 1}/{len(chunks)} chunks]")
            except Exception as e:
                print(f"     [Chunk Failed]: {e}")
                
    return results
