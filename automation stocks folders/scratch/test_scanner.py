import os
import glob
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

def calculate_supertrend(df_weekly, length=10, multiplier=3.0):
    """
    Standard TradingView Supertrend(10, 3) calculation on weekly candles.
    Uses Wilder's RMA (Smoothed Moving Average) for ATR.
    """
    df = df_weekly.copy().reset_index(drop=True)
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    n = len(df)
    
    if n < length:
        df['supertrend'] = np.nan
        df['st_direction'] = np.nan
        return df

    # 1. True Range
    tr = np.zeros(n, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    
    # 2. Wilder's ATR (RMA with alpha = 1 / length)
    atr = np.zeros(n, dtype=float)
    # Initial ATR is simple moving average of first 'length' bars
    atr[length-1] = np.mean(tr[:length])
    alpha = 1.0 / length
    for i in range(length, n):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i-1]
        
    # 3. Basic & Final Bands
    hl2 = (high + low) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr
    
    final_upper = np.zeros(n, dtype=float)
    final_lower = np.zeros(n, dtype=float)
    supertrend = np.zeros(n, dtype=float)
    direction = np.zeros(n, dtype=int) # 1 for Bullish, -1 for Bearish
    
    # Initialize for index length-1
    final_upper[:length-1] = np.nan
    final_lower[:length-1] = np.nan
    supertrend[:length-1] = np.nan
    
    final_upper[length-1] = basic_upper[length-1]
    final_lower[length-1] = basic_lower[length-1]
    direction[length-1] = 1 if close[length-1] >= final_lower[length-1] else -1
    supertrend[length-1] = final_lower[length-1] if direction[length-1] == 1 else final_upper[length-1]
    
    for i in range(length, n):
        # Final Upper Band
        if basic_upper[i] < final_upper[i-1] or close[i-1] > final_upper[i-1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i-1]
            
        # Final Lower Band
        if basic_lower[i] > final_lower[i-1] or close[i-1] < final_lower[i-1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i-1]
            
        # Direction & Supertrend Value
        prev_dir = direction[i-1]
        if prev_dir == -1 and close[i] > final_upper[i-1]:
            curr_dir = 1
        elif prev_dir == 1 and close[i] < final_lower[i-1]:
            curr_dir = -1
        else:
            curr_dir = prev_dir
            
        direction[i] = curr_dir
        supertrend[i] = final_lower[i] if curr_dir == 1 else final_upper[i]
        
    df['atr'] = atr
    df['final_upper'] = final_upper
    df['final_lower'] = final_lower
    df['supertrend'] = supertrend
    df['st_direction'] = direction
    return df

def calculate_rsi(df_weekly, length=14):
    """
    Standard TradingView RSI(14) calculation using Wilder's RMA.
    """
    df = df_weekly.copy()
    close = df['close'].values
    n = len(df)
    rsi = np.full(n, np.nan, dtype=float)
    
    if n <= length:
        df['rsi'] = rsi
        return df
        
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    
    avg_gain = np.zeros(n, dtype=float)
    avg_loss = np.zeros(n, dtype=float)
    
    # First average is simple mean of first 'length' gains/losses
    avg_gain[length] = np.mean(gain[:length])
    avg_loss[length] = np.mean(loss[:length])
    
    alpha = 1.0 / length
    for i in range(length + 1, n):
        avg_gain[i] = alpha * gain[i-1] + (1.0 - alpha) * avg_gain[i-1]
        avg_loss[i] = alpha * loss[i-1] + (1.0 - alpha) * avg_loss[i-1]
        
    for i in range(length, n):
        if avg_loss[i] == 0:
            rsi[i] = 100.0 if avg_gain[i] > 0 else 50.0
        else:
            rs = avg_gain[i] / avg_loss[i]
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))
            
    df['rsi'] = rsi
    return df

print("Indicator functions defined.")
