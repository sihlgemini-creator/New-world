import pandas as pd
import numpy as np

def _cross_above(series1, series2):
    """Returns boolean series where series1 crosses above series2"""
    if isinstance(series2, (int, float)):
        return (series1 > series2) & (series1.shift(1) <= series2)
    return (series1 > series2) & (series1.shift(1) <= series2.shift(1))

def _cross_below(series1, series2):
    """Returns boolean series where series1 crosses below series2"""
    if isinstance(series2, (int, float)):
        return (series1 < series2) & (series1.shift(1) >= series2)
    return (series1 < series2) & (series1.shift(1) >= series2.shift(1))

def generate_signals(indicator_name, ind_result, price_data):
    """
    Translates indicator output into deterministic LONG (1), SHORT (-1), NEUTRAL (0) signals.
    """
    signals = pd.Series(0, index=price_data.index)
    close = price_data['Close']
    
    if isinstance(ind_result, pd.DataFrame):
        cols = list(ind_result.columns)
        
        # === MACD and Similar ===
        if indicator_name in ['macd', 'ppo', 'elder_impulse']:
            macd_line = ind_result.iloc[:, 0]
            sig_line = ind_result.iloc[:, 1]
            signals = np.where(_cross_above(macd_line, sig_line), 1, 
                      np.where(_cross_below(macd_line, sig_line), -1, 0))
                      
        # === ADX ===
        elif indicator_name == 'adx' and 'ADX' in cols and '+DI' in cols:
            adx, pdi, mdi = ind_result['ADX'], ind_result['+DI'], ind_result['-DI']
            long_sig = _cross_above(pdi, mdi) & (adx > 20)
            short_sig = _cross_above(mdi, pdi) & (adx > 20)
            signals = np.where(long_sig, 1, np.where(short_sig, -1, 0))
            
        # === Aroon ===
        elif indicator_name == 'aroon' and 'Aroon_up' in cols:
            up, down = ind_result['Aroon_up'], ind_result['Aroon_down']
            signals = np.where(_cross_above(up, down), 1, np.where(_cross_below(up, down), -1, 0))
            
        # === Supertrend ===
        elif 'Supertrend_direction' in cols:
            direction = ind_result['Supertrend_direction']
            signals = np.where((direction == 1) & (direction.shift(1) == -1), 1,
                      np.where((direction == -1) & (direction.shift(1) == 1), -1, 0))
                      
        # === Bollinger Bands ===
        elif indicator_name == 'bollinger_bands' and 'BB_lower' in cols:
            lower, upper = ind_result['BB_lower'], ind_result['BB_upper']
            signals = np.where(_cross_above(close, lower), 1,
                      np.where(_cross_below(close, upper), -1, 0))
                      
        # === Keltner ===
        elif indicator_name == 'keltner_channel' and 'KC_upper' in cols:
            upper, lower = ind_result['KC_upper'], ind_result['KC_lower']
            signals = np.where(_cross_above(close, upper), 1,
                      np.where(_cross_below(close, lower), -1, 0))

        # === Donchian ===
        elif indicator_name == 'donchian_channel' and 'Donchian_upper' in cols:
            upper, lower = ind_result['Donchian_upper'], ind_result['Donchian_lower']
            signals = np.where(_cross_above(close, upper), 1,
                      np.where(_cross_below(close, lower), -1, 0))
                      
        # === Stochastic ===
        elif indicator_name == 'stochastic' and 'Stoch_%K' in cols:
            k, d = ind_result['Stoch_%K'], ind_result['Stoch_%D']
            signals = np.where(_cross_above(k, d) & (k < 20), 1,
                      np.where(_cross_below(k, d) & (k > 80), -1, 0))
                      
        elif indicator_name == 'stoch_rsi' and 'StochRSI_K' in cols:
            k, d = ind_result['StochRSI_K'], ind_result['StochRSI_D']
            signals = np.where(_cross_above(k, d) & (k < 20), 1,
                      np.where(_cross_below(k, d) & (k > 80), -1, 0))
                      
        # === Generic DataFrame 2 lines (assume 0 cross 1) ===
        elif len(cols) >= 2:
            signals = np.where(_cross_above(ind_result.iloc[:, 0], ind_result.iloc[:, 1]), 1,
                      np.where(_cross_below(ind_result.iloc[:, 0], ind_result.iloc[:, 1]), -1, 0))
            
    elif isinstance(ind_result, pd.Series):
        # === Parabolic SAR (Series) ===
        if indicator_name == 'parabolic_sar':
            signals = np.where(_cross_above(close, ind_result), 1,
                      np.where(_cross_below(close, ind_result), -1, 0))
                      
        # === Threshold Oscillators (Series) ===
        elif indicator_name in ['rsi', 'mfi', 'connors_rsi', 'rsi_local', 'chande_forecast_oscillator']:
            signals = np.where(_cross_above(ind_result, 30), 1,
                      np.where(_cross_below(ind_result, 70), -1, 0))
                      
        elif indicator_name in ['williams_r']:
            signals = np.where(_cross_above(ind_result, -80), 1,
                      np.where(_cross_below(ind_result, -20), -1, 0))
                      
        elif indicator_name in ['cci']:
            signals = np.where(_cross_above(ind_result, -100), 1,
                      np.where(_cross_below(ind_result, 100), -1, 0))
                      
        # === Zero-line Cross Oscillators (Series) ===
        elif indicator_name in ['momentum', 'roc', 'awesome_oscillator', 'chaikin_oscillator', 'bull_bear_power', 'volume_oscillator', 'trix', 'dpo']:
            signals = np.where(_cross_above(ind_result, 0), 1,
                      np.where(_cross_below(ind_result, 0), -1, 0))
                      
        # === Generic Series (crossover with close) ===
        else:
            signals = np.where(_cross_above(close, ind_result), 1,
                      np.where(_cross_below(close, ind_result), -1, 0))
                      
    elif isinstance(ind_result, tuple) and len(ind_result) >= 2:
        l1, l2 = ind_result[0], ind_result[1]
        signals = np.where(_cross_above(l1, l2), 1,
                  np.where(_cross_below(l1, l2), -1, 0))
                  
    return pd.Series(signals, index=price_data.index).fillna(0)
