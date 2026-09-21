import numpy as np
import pandas as pd
from datetime import datetime
import full_history_replica.fh_config as fh_config
from numba import njit

@njit
def fast_backtest_loop(
    opens, highs, lows, closes, 
    dates, # YYYYMMDD integers
    times, # minutes from midnight
    sig,
    tp_points, sl_points, 
    exit_model_type, # 0=fixed, 1=indicator, 2=next_candle
    max_holding_days,
    start_time_min, end_time_min, no_exit_min,
    assume_sl_first,
    lot_multiplier, lot_size, brokerage, slippage_points
):
    n = len(opens)
    max_trades = n // 2 + 1
    
    t_entry_price = np.zeros(max_trades, dtype=np.float64)
    t_exit_price = np.zeros(max_trades, dtype=np.float64)
    t_direction = np.zeros(max_trades, dtype=np.int32)
    t_entry_idx = np.zeros(max_trades, dtype=np.int32)
    t_exit_idx = np.zeros(max_trades, dtype=np.int32)
    t_exit_reason = np.zeros(max_trades, dtype=np.int32)
    t_days_held = np.zeros(max_trades, dtype=np.int32)
    
    trade_count = 0
    in_position = 0 # 1 long, -1 short
    entry_price = 0.0
    entry_idx = -1
    sl_level = 0.0
    tp_level = 0.0
    days_held = 0
    
    for i in range(1, n):
        c_open = opens[i]
        c_high = highs[i]
        c_low = lows[i]
        c_time = times[i]
        c_date = dates[i]
        
        if in_position != 0 and c_date != dates[i-1]:
            days_held += 1
            
        is_square_off = False
        if max_holding_days == 0:
            if c_time >= end_time_min or i == n - 1:
                is_square_off = True
        else:
            if (days_held >= max_holding_days and c_time >= end_time_min) or i == n - 1:
                is_square_off = True
                
        exited_this_candle = False
        if in_position != 0:
            exit_price = 0.0
            exit_reason = 0
            
            can_exit = (c_time > no_exit_min) or is_square_off
            
            if can_exit:
                if exit_model_type == 0: # fixed
                    hit_tp = False
                    hit_sl = False
                    
                    if in_position == 1:
                        if c_high >= tp_level: hit_tp = True
                        if c_low <= sl_level: hit_sl = True
                    else:
                        if c_low <= tp_level: hit_tp = True
                        if c_high >= sl_level: hit_sl = True
                        
                    if hit_tp and hit_sl:
                        if assume_sl_first:
                            exit_price = sl_level
                            exit_reason = 2
                        else:
                            exit_price = tp_level
                            exit_reason = 1
                    elif hit_sl:
                        exit_price = sl_level
                        exit_reason = 2
                    elif hit_tp:
                        exit_price = tp_level
                        exit_reason = 1
                
                elif exit_model_type == 1 and not is_square_off:
                    if in_position == 1 and sig[i-1] == -1:
                        exit_price = c_open
                        exit_reason = 3
                    elif in_position == -1 and sig[i-1] == 1:
                        exit_price = c_open
                        exit_reason = 3
                        
                elif exit_model_type == 2:
                    exit_price = closes[i]
                    exit_reason = 4
                    is_square_off = True
                    
                if is_square_off and exit_reason == 0:
                    exit_price = closes[i]
                    exit_reason = 5
                    
                if exit_reason != 0:
                    t_entry_price[trade_count] = entry_price
                    t_exit_price[trade_count] = exit_price
                    t_direction[trade_count] = in_position
                    t_entry_idx[trade_count] = entry_idx
                    t_exit_idx[trade_count] = i
                    t_exit_reason[trade_count] = exit_reason
                    t_days_held[trade_count] = days_held
                    trade_count += 1
                    
                    in_position = 0
                    days_held = 0
                    exited_this_candle = True
                    
        # Check for new entries
        if in_position == 0 and not is_square_off and not exited_this_candle and c_time >= start_time_min:
            s = sig[i-1]
            if s == 1:
                in_position = 1
                entry_price = c_open
                entry_idx = i
                if tp_points is not None and tp_points > 0: tp_level = entry_price + tp_points
                if sl_points is not None and sl_points > 0: sl_level = entry_price - sl_points
            elif s == -1:
                in_position = -1
                entry_price = c_open
                entry_idx = i
                if tp_points is not None and tp_points > 0: tp_level = entry_price - tp_points
                if sl_points is not None and sl_points > 0: sl_level = entry_price + sl_points
                
    return (
        t_entry_price[:trade_count],
        t_exit_price[:trade_count],
        t_direction[:trade_count],
        t_entry_idx[:trade_count],
        t_exit_idx[:trade_count],
        t_exit_reason[:trade_count],
        t_days_held[:trade_count]
    )

def _time_str_to_min(t_str):
    h, m = map(int, t_str.split(':'))
    return h * 60 + m

def run_backtest(price_data, signals, tp_points=None, sl_points=None, exit_model='fixed', max_holding_days=0):
    opens = price_data['Open'].values
    highs = price_data['High'].values
    lows = price_data['Low'].values
    closes = price_data['Close'].values
    
    if 'DatesInt' in price_data.columns and 'TimesMin' in price_data.columns:
        dates_int = price_data['DatesInt'].values
        times_min = price_data['TimesMin'].values
    else:
        dates_int = pd.to_datetime(price_data['Date']).dt.strftime('%Y%m%d').astype(int).values
        times_obj = price_data['Time']
        try:
            times_min = np.array([t.hour * 60 + t.minute for t in times_obj], dtype=np.int32)
        except:
            times_min = np.array([int(t.split(':')[0]) * 60 + int(t.split(':')[1]) for t in times_obj.astype(str)], dtype=np.int32)
            
    sig = np.nan_to_num(signals.values).astype(np.int32)
    
    em_type = 0
    if exit_model == 'indicator': em_type = 1
    elif exit_model == 'next_candle': em_type = 2
    
    tp_pts = float(tp_points) if tp_points is not None else -1.0
    sl_pts = float(sl_points) if sl_points is not None else -1.0
    
    start_time_min = _time_str_to_min(fh_config.TRADING_START_TIME)
    end_time_min = _time_str_to_min(fh_config.TRADING_END_TIME)
    no_exit_min = _time_str_to_min(fh_config.NO_EXIT_TIME)
    
    out = fast_backtest_loop(
        opens, highs, lows, closes, 
        dates_int, times_min, sig,
        tp_pts, sl_pts, em_type,
        int(max_holding_days),
        start_time_min, end_time_min, no_exit_min,
        fh_config.ASSUME_SL_FIRST_IN_SAME_CANDLE,
        fh_config.NIFTY_LOT_MULTIPLIER, fh_config.LOT_SIZE, fh_config.BROKERAGE_PER_ORDER, fh_config.SLIPPAGE_POINTS
    )
    
    t_entry_price, t_exit_price, t_direction, t_entry_idx, t_exit_idx, t_exit_reason_codes, t_days_held = out
    
    if len(t_entry_idx) == 0:
        return pd.DataFrame()
        
    reason_map = {1: "TP", 2: "SL", 3: "Indicator Reverse", 4: "Next Candle Close", 5: "EOD Square Off"}
    reasons = [reason_map.get(c, "Unknown") for c in t_exit_reason_codes]
    
    points = np.where(t_direction == 1, t_exit_price - t_entry_price, t_entry_price - t_exit_price)
    lot_multiplier = fh_config.NIFTY_LOT_MULTIPLIER
    pnl = points * lot_multiplier * fh_config.LOT_SIZE - fh_config.BROKERAGE_PER_ORDER - (fh_config.SLIPPAGE_POINTS * lot_multiplier)
    
    entry_dates = dates_int[t_entry_idx]
    
    # Compute exact holding minutes per trade using pd.to_datetime fast conversion
    e_dts = pd.to_datetime(price_data['Date'].values[t_entry_idx].astype(str)) + pd.to_timedelta(price_data['Time'].values[t_entry_idx].astype(str))
    x_dts = pd.to_datetime(price_data['Date'].values[t_exit_idx].astype(str)) + pd.to_timedelta(price_data['Time'].values[t_exit_idx].astype(str))
    holding_mins = (x_dts - e_dts).total_seconds() / 60.0
    
    trades_df = pd.DataFrame({
        'Date': price_data['Date'].values[t_entry_idx],
        'Signal Time': price_data['Time'].values[t_entry_idx - 1],
        'Entry Time': price_data['Time'].values[t_entry_idx],
        'Entry Price': t_entry_price,
        'Direction': np.where(t_direction == 1, 'LONG', 'SHORT'),
        'SL': np.where(t_direction == 1, t_entry_price - sl_pts, t_entry_price + sl_pts) if exit_model == 'fixed' else 0,
        'TP': np.where(t_direction == 1, t_entry_price + tp_pts, t_entry_price - tp_pts) if exit_model == 'fixed' else 0,
        'Exit Date': price_data['Date'].values[t_exit_idx],
        'Exit Time': price_data['Time'].values[t_exit_idx],
        'Exit Price': t_exit_price,
        'Exit Reason': reasons,
        'Points': points,
        'P&L': pnl,
        'Days Held': t_days_held,
        'Holding Minutes': holding_mins,
        'Year': (entry_dates // 10000)
    })
    
    return trades_df
