import inspect
import technical_indicators as ti
import advanced_indicators as ai
import config

# Define specific indicators to ignore because they don't produce signals directly
IGNORE_INDICATORS = {
    'add_common_indicators', 'add_advanced_features', 'add_session_fields',
    'endpoint', 'forecast', 'calc', 'slope', 'r2', 'local_rsi', 'ac', 'hurst', 'fd', 'sampen', 'count',
    'true_range', 'rma', 'sma', 'ema', 'wma', 'vwma', 'hma', 'dema', 'tema', 'smma', 'alma',
    't3', 'kama', 'mcginley_dynamic', 'zlema', 'vidya', 'lsma', 'ehlers_super_smoother', 'ehlers_roofing_filter',
    'rolling_regression', 'regression_slope', 'regression_r2', 'autocorrelation',
    'rolling_correlation', 'rolling_beta', 'rolling_alpha', 'rolling_sharpe',
    'rolling_downside_deviation', 'rolling_sortino', 'rolling_max_drawdown',
    'hurst_exponent', 'fractal_dimension', 'sample_entropy', 'count', 'rolling_percentile',
    'percentile_rank', 'rolling_skew', 'rolling_kurtosis', 'zscore', 'vwap_deviation',
    'anchored_vwap', 'rolling_vwap', 'session_vwap', 'session_high_low', 'previous_session_levels',
    'gap_features', 'intraday_range_features', 'time_of_day_features', 'relative_volume',
    'distance_from_level', 'regime_score', 'classic_pivots', 'cpr', 'camarilla', 'fibonacci_levels',
    'swing_points', 'market_structure', 'previous_high_low', 'equal_highs_lows', 'displacement_candle',
    'imbalance_ratio', 'premium_discount'
}

def get_param_grid(func):
    """
    Generates a parameter grid for a given indicator function based on its signature.
    """
    sig = inspect.signature(func)
    grid = {}
    
    for param_name, param in sig.parameters.items():
        # Skip dataframe/series inputs
        if param_name in ('df', 'series', 'high', 'low', 'close', 'open', 'volume', 'inplace'):
            continue
            
        pname_lower = param_name.lower()
        
        if 'length' in pname_lower or 'period' in pname_lower or 'lookback' in pname_lower:
            grid[param_name] = config.DEFAULT_LENGTHS
        elif 'mult' in pname_lower or 'factor' in pname_lower or 'sigma' in pname_lower or 'offset' in pname_lower:
            grid[param_name] = config.DEFAULT_MULTIPLIERS
        elif 'fast' in pname_lower or 'short' in pname_lower:
            grid[param_name] = [x[0] for x in config.DEFAULT_FAST_SLOW]
        elif 'slow' in pname_lower or 'long' in pname_lower:
            grid[param_name] = [x[1] for x in config.DEFAULT_FAST_SLOW]
        elif 'signal' in pname_lower or 'smooth' in pname_lower:
            grid[param_name] = config.DEFAULT_SIGNAL
        elif param.default is not inspect.Parameter.empty:
            # Numeric defaults
            if isinstance(param.default, bool):
                grid[param_name] = [True, False]
            elif isinstance(param.default, (int, float)):
                if param.default > 0:
                    grid[param_name] = [param.default, type(param.default)(param.default * 1.5)]
                else:
                    grid[param_name] = [param.default]
            else:
                grid[param_name] = [param.default]
        else:
            # Fallback for parameters with no default
            if 'level' in pname_lower or 'price' in pname_lower:
                grid[param_name] = [0]
            else:
                grid[param_name] = [14]
                
    # Basic sanity checks: ensure fast < slow if both exist
    if 'fast' in grid and 'slow' in grid:
        # Instead of zipping, we'll let optimizer product them, 
        # but filter invalid ones in the optimizer or adapter.
        pass
        
    return grid

def build_registry():
    registry = {}
    
    for name, func in inspect.getmembers(ti, inspect.isfunction):
        if name.startswith('_') or name in IGNORE_INDICATORS:
            continue
        registry[name] = {
            'module': 'technical',
            'func': func,
            'param_grid': get_param_grid(func)
        }
        
    for name, func in inspect.getmembers(ai, inspect.isfunction):
        if name.startswith('_') or name in IGNORE_INDICATORS:
            continue
        
        # Determine unique key if duplicate
        key = name if name not in registry else f"adv_{name}"
        
        registry[key] = {
            'module': 'advanced',
            'func': func,
            'param_grid': get_param_grid(func)
        }
        
    return registry

INDICATOR_REGISTRY = build_registry()

def get_registry():
    return INDICATOR_REGISTRY
