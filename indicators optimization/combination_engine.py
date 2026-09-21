import itertools
import numpy as np
import pandas as pd
from backtester import run_backtest
from ranking import calculate_metrics
from optimizer import _get_exit_models

def test_combinations(best_signals_dict, price_data, k=2):
    """
    Tests combinations of k indicators.
    Combination logic:
    LONG: All indicators == 1
    SHORT: All indicators == -1
    """
    keys = list(best_signals_dict.keys())
    if len(keys) < k:
        return []
        
    results = []
    exit_models = _get_exit_models()
    
    # Generate all combinations of length k
    for combo in itertools.combinations(keys, k):
        # Retrieve signals
        signals_list = [best_signals_dict[key].values for key in combo]
        
        # Combine signals
        # Sum them up. If sum == k, then 1. If sum == -k, then -1. Else 0.
        sig_sum = np.sum(signals_list, axis=0)
        combined_signals = np.where(sig_sum == k, 1, np.where(sig_sum == -k, -1, 0))
        combined_series = pd.Series(combined_signals, index=price_data.index)
        
        # Skip if no signals
        if not combined_series.any():
            continue
            
        combo_name = " + ".join(combo)
        
        # Test all exit models
        for model in exit_models:
            trades_df = run_backtest(price_data, combined_series, tp_points=model['tp'], sl_points=model['sl'], exit_model=model['type'])
            
            if trades_df.empty:
                continue
                
            metrics = calculate_metrics(trades_df)
            if metrics:
                metrics['Combination'] = combo_name
                metrics['Exit Model'] = model['name']
                metrics['Trades DF'] = trades_df
                results.append(metrics)
                
    return results
