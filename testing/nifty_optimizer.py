import os
import time
import warnings
import sqlite3
import multiprocessing
import numpy as np
import pandas as pd
import optuna
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from numba import jit

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# 1. Numba-Compiled Pine nz() and Indicators
# ---------------------------------------------------------------------------
@jit(nopython=True)
def nz_numba(x, replacement=0.0):
    if np.isnan(x):
        return replacement
    return x

@jit(nopython=True)
def compute_tr_numba(high, low, close):
    n = len(high)
    tr = np.zeros(n)
    for i in range(n):
        if i == 0:
            tr[i] = high[i] - low[i]
        else:
            tr[i] = max(high[i] - low[i],
                        abs(high[i] - close[i-1]),
                        abs(low[i] - close[i-1]))
    return tr

@jit(nopython=True)
def compute_atr_numba(tr, atr_len):
    n = len(tr)
    atr = np.full(n, np.nan)
    if n < atr_len:
        return atr
    sum_tr = 0.0
    for i in range(atr_len):
        sum_tr += tr[i]
    atr[atr_len - 1] = sum_tr / atr_len
    for i in range(atr_len, n):
        atr[i] = (atr[i-1] * (atr_len - 1) + tr[i]) / atr_len
    return atr

@jit(nopython=True)
def compute_sma_numba(values, length):
    n = len(values)
    sma = np.full(n, np.nan)
    if n < length:
        return sma
    current_sum = 0.0
    for i in range(length):
        current_sum += values[i]
    sma[length - 1] = current_sum / length
    for i in range(length, n):
        current_sum = current_sum - values[i - length] + values[i]
        sma[i] = current_sum / length
    return sma

@jit(nopython=True)
def compute_vidya_numba(src, length):
    k = 1.0 / length
    n_ = len(src)
    iS = np.zeros(n_)
    vma_ = np.zeros(n_)

    prev_pdmS = 0.0
    prev_mdmS = 0.0
    prev_pdiS = 0.0
    prev_mdiS = 0.0
    prev_iS = 0.0
    prev_vma = 0.0

    for i in range(n_):
        if i == 0:
            pdm = 0.0
            mdm = 0.0
        else:
            pdm = max(src[i] - src[i-1], 0.0)
            mdm = max(src[i-1] - src[i], 0.0)

        pdmS_val = (1.0 - k) * prev_pdmS + k * pdm
        mdmS_val = (1.0 - k) * prev_mdmS + k * mdm

        s = pdmS_val + mdmS_val
        if s != 0.0:
            pdi = pdmS_val / s
            mdi = mdmS_val / s
        else:
            pdi = 0.0
            mdi = 0.0

        pdiS_val = (1.0 - k) * prev_pdiS + k * pdi
        mdiS_val = (1.0 - k) * prev_mdiS + k * mdi

        d = abs(pdiS_val - mdiS_val)
        s1 = pdiS_val + mdiS_val

        if s1 != 0.0:
            iS_val = (1.0 - k) * prev_iS + k * (d / s1)
        else:
            iS_val = (1.0 - k) * prev_iS

        iS[i] = iS_val

        start = max(0, i - length + 1)
        hhv = iS[start]
        llv = iS[start]
        for idx in range(start + 1, i + 1):
            if iS[idx] > hhv:
                hhv = iS[idx]
            if iS[idx] < llv:
                llv = iS[idx]
        d1 = hhv - llv

        if d1 != 0.0:
            vI = (iS_val - llv) / d1
        else:
            vI = 0.0

        vma_val = (1.0 - k * vI) * prev_vma + k * vI * src[i]
        vma_[i] = vma_val

        prev_pdmS = pdmS_val
        prev_mdmS = mdmS_val
        prev_pdiS = pdiS_val
        prev_mdiS = mdiS_val
        prev_iS = iS_val
        prev_vma = vma_val

    return vma_

@jit(nopython=True)
def compute_supertrend_numba(high, low, close, mst_atr, mst_mult):
    n = len(high)
    mst_trend = np.full(n, np.nan)
    
    prev_up = np.nan
    prev_dn = np.nan
    prev_close = np.nan
    prev_trend = np.nan

    for i in range(n):
        if np.isnan(mst_atr[i]):
            continue

        hl2 = (high[i] + low[i]) / 2.0
        up_raw = hl2 - mst_mult * mst_atr[i]
        dn_raw = hl2 + mst_mult * mst_atr[i]

        if i == 0 or np.isnan(prev_up):
            up = up_raw
            dn = dn_raw
            trend = 1.0
        else:
            nz_prev_up = prev_up if not np.isnan(prev_up) else up_raw
            nz_prev_dn = prev_dn if not np.isnan(prev_dn) else dn_raw

            if prev_close > nz_prev_up:
                up = max(up_raw, nz_prev_up)
            else:
                up = up_raw

            if prev_close < nz_prev_dn:
                dn = min(dn_raw, nz_prev_dn)
            else:
                dn = dn_raw

            nz_prev_dn_for_trend = prev_dn if not np.isnan(prev_dn) else dn
            nz_prev_up_for_trend = prev_up if not np.isnan(prev_up) else up
            nz_prev_trend = prev_trend if not np.isnan(prev_trend) else 1.0

            if nz_prev_trend == -1.0 and close[i] > nz_prev_dn_for_trend:
                trend = 1.0
            elif nz_prev_trend == 1.0 and close[i] < nz_prev_up_for_trend:
                trend = -1.0
            else:
                trend = nz_prev_trend

        mst_trend[i] = trend
        
        prev_up = up
        prev_dn = dn
        prev_close = close[i]
        prev_trend = trend

    return mst_trend

@jit(nopython=True)
def run_trade_simulation_numba(open_p, high, low, close, atr, vma, mvma, sma_val, st_trend,
                               tp_mult, sl_mult, exit_on_yellow, start_eval_idx, syminfo_mintick=0.05):
    n = len(close)
    
    vmaGreen = np.zeros(n, dtype=np.bool_)
    vmaRed = np.zeros(n, dtype=np.bool_)
    vmaYellow = np.zeros(n, dtype=np.bool_)
    for i in range(1, n):
        if np.isnan(vma[i]) or np.isnan(vma[i-1]):
            continue
        diff = vma[i] - vma[i-1]
        if diff > 0.0:
            vmaGreen[i] = True
        elif diff < 0.0:
            vmaRed[i] = True
        else:
            vmaYellow[i] = True

    microUp = np.zeros(n, dtype=np.bool_)
    microDown = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if np.isnan(st_trend[i]):
            continue
        vmaUp_ = mvma[i] < close[i]
        vmaDown_ = mvma[i] > close[i]
        maUp_ = close[i] > sma_val[i] if not np.isnan(sma_val[i]) else False
        maDown_ = close[i] < sma_val[i] if not np.isnan(sma_val[i]) else False
        microUp[i] = vmaUp_ and maUp_ and (st_trend[i] == 1.0) and not vmaDown_
        microDown[i] = vmaDown_ and maDown_ and (st_trend[i] == -1.0) and not vmaUp_

    buySignal = vmaGreen & microUp & ~vmaYellow
    sellSignal = vmaRed & microDown & ~vmaYellow

    max_trades = n
    entry_prices = np.zeros(max_trades)
    exit_prices = np.zeros(max_trades)
    entry_indices = np.zeros(max_trades, dtype=np.int32)
    exit_indices = np.zeros(max_trades, dtype=np.int32)
    directions = np.zeros(max_trades, dtype=np.int8)  # 1=Long, -1=Short
    pnl = np.zeros(max_trades)
    exit_reasons = np.zeros(max_trades, dtype=np.int8) 
    
    pos = 0
    entry_price = 0.0
    entry_bar_idx = -1
    trade_direction = 0 
    
    pending_long_entry = False
    pending_short_entry = False
    pending_close = False
    pending_close_reason = 0
    
    trade_count = 0
    
    tp_price = 0.0
    sl_price = 0.0
    equity = 1000000.0
    qty = 0.0

    for i in range(start_eval_idx, n):
        bar_o = open_p[i]
        bar_h = high[i]
        bar_l = low[i]
        bar_c = close[i]
        
        exited_this_bar = False
        
        # 1. Process pending close at open of bar
        if pending_close:
            px = bar_o
            entry_px = entry_price
            p_val = (px - entry_px) if trade_direction == 1 else (entry_px - px)
            trade_pnl = qty * p_val
            equity += trade_pnl
            
            entry_prices[trade_count] = entry_px
            exit_prices[trade_count] = px
            entry_indices[trade_count] = entry_bar_idx
            exit_indices[trade_count] = i
            directions[trade_count] = trade_direction
            pnl[trade_count] = trade_pnl
            exit_reasons[trade_count] = pending_close_reason
            trade_count += 1
            
            pos = 0
            pending_close = False
            
        # 2. Process pending entries at open of bar
        if pending_long_entry:
            pos = 1
            trade_direction = 1
            entry_price = bar_o
            entry_bar_idx = i
            qty = (equity * 0.01) / entry_price
            pending_long_entry = False
            prev_atr = atr[i-1] if (i > 0 and not np.isnan(atr[i-1])) else 0.0
            tp_ticks = round(tp_mult * prev_atr / syminfo_mintick)
            sl_ticks = round(sl_mult * prev_atr / syminfo_mintick)
            tp_price = entry_price + tp_ticks * syminfo_mintick
            sl_price = entry_price - sl_ticks * syminfo_mintick
            
        elif pending_short_entry:
            pos = -1
            trade_direction = -1
            entry_price = bar_o
            entry_bar_idx = i
            qty = (equity * 0.01) / entry_price
            pending_short_entry = False
            prev_atr = atr[i-1] if (i > 0 and not np.isnan(atr[i-1])) else 0.0
            tp_ticks = round(tp_mult * prev_atr / syminfo_mintick)
            sl_ticks = round(sl_mult * prev_atr / syminfo_mintick)
            tp_price = entry_price - tp_ticks * syminfo_mintick
            sl_price = entry_price + sl_ticks * syminfo_mintick
            
        # 3. Intrabar TP/SL check (using fixed tp_price and sl_price)
        if pos == 1 and i > entry_bar_idx:
            hit_tp = bar_h >= tp_price
            hit_sl = bar_l <= sl_price
            
            if hit_sl and hit_tp:
                if bar_c > bar_o:
                    exit_px = bar_o if bar_o <= sl_price else sl_price
                    reason = 6
                else:
                    exit_px = bar_o if bar_o >= tp_price else tp_price
                    reason = 8
                pnl_pts = exit_px - entry_price
                trade_pnl = qty * pnl_pts
                equity += trade_pnl
                
                entry_prices[trade_count] = entry_price
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = 1
                pnl[trade_count] = trade_pnl
                exit_reasons[trade_count] = reason
                trade_count += 1
                pos = 0
                exited_this_bar = True
            elif hit_sl:
                exit_px = bar_o if bar_o <= sl_price else sl_price
                pnl_pts = exit_px - entry_price
                trade_pnl = qty * pnl_pts
                equity += trade_pnl
                
                entry_prices[trade_count] = entry_price
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = 1
                pnl[trade_count] = trade_pnl
                exit_reasons[trade_count] = 6
                trade_count += 1
                pos = 0
                exited_this_bar = True
            elif hit_tp:
                exit_px = bar_o if bar_o >= tp_price else tp_price
                pnl_pts = exit_px - entry_price
                trade_pnl = qty * pnl_pts
                equity += trade_pnl
                
                entry_prices[trade_count] = entry_price
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = 1
                pnl[trade_count] = trade_pnl
                exit_reasons[trade_count] = 6
                trade_count += 1
                pos = 0
                exited_this_bar = True
                    
        elif pos == -1 and i > entry_bar_idx:
            hit_tp = bar_l <= tp_price
            hit_sl = bar_h >= sl_price
            
            if hit_sl and hit_tp:
                if bar_c < bar_o:
                    exit_px = bar_o if bar_o <= tp_price else tp_price
                    reason = 7
                else:
                    exit_px = bar_o if bar_o >= sl_price else sl_price
                    reason = 9
                pnl_pts = entry_price - exit_px
                trade_pnl = qty * pnl_pts
                equity += trade_pnl
                
                entry_prices[trade_count] = entry_price
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = -1
                pnl[trade_count] = trade_pnl
                exit_reasons[trade_count] = reason
                trade_count += 1
                pos = 0
                exited_this_bar = True
            elif hit_sl:
                exit_px = bar_o if bar_o >= sl_price else sl_price
                pnl_pts = entry_price - exit_px
                trade_pnl = qty * pnl_pts
                equity += trade_pnl
                
                entry_prices[trade_count] = entry_price
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = -1
                pnl[trade_count] = trade_pnl
                exit_reasons[trade_count] = 7
                trade_count += 1
                pos = 0
                exited_this_bar = True
            elif hit_tp:
                exit_px = bar_o if bar_o <= tp_price else tp_price
                pnl_pts = entry_price - exit_px
                trade_pnl = qty * pnl_pts
                equity += trade_pnl
                
                entry_prices[trade_count] = entry_price
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = -1
                pnl[trade_count] = trade_pnl
                exit_reasons[trade_count] = 7
                trade_count += 1
                pos = 0
                exited_this_bar = True
                    
        # 4. Close-of-bar exits and signal order generation
        if pos == 1:
            if sellSignal[i]:
                pending_close = True
                pending_close_reason = 1 
                pending_short_entry = True
                pos = 0
            elif exit_on_yellow and vmaYellow[i]:
                pending_close = True
                pending_close_reason = 2 
            elif vmaRed[i]:
                pending_close = True
                pending_close_reason = 4 
                
        elif pos == -1:
            if buySignal[i]:
                pending_close = True
                pending_close_reason = 1 
                pending_long_entry = True
                pos = 0
            elif exit_on_yellow and vmaYellow[i]:
                pending_close = True
                pending_close_reason = 3 
            elif vmaGreen[i]:
                pending_close = True
                pending_close_reason = 5 
                
        # 5. Entry if flat
        if pos == 0 and not pending_close and not exited_this_bar:
            if buySignal[i] and not pending_long_entry:
                pending_long_entry = True
            elif sellSignal[i] and not pending_short_entry:
                pending_short_entry = True
                
    return (entry_prices[:trade_count], exit_prices[:trade_count],
            entry_indices[:trade_count], exit_indices[:trade_count],
            directions[:trade_count], pnl[:trade_count], exit_reasons[:trade_count])

# ---------------------------------------------------------------------------
# 3. Calculation of Indicator Outputs
# ---------------------------------------------------------------------------
@jit(nopython=True)
def calculate_indicators_numba(high, low, close, tr,
                               vma_len, mvma_len, atr_len, micro_atr_len, sma_len,
                               st_period, st_mult):
    atr = compute_atr_numba(tr, atr_len)
    vma = compute_vidya_numba(close, vma_len)
    mvma = compute_vidya_numba(close, mvma_len)
    sma_val = compute_sma_numba(close, sma_len)
    mst_atr = compute_sma_numba(tr, st_period)
    st_trend, _, _ = compute_supertrend_numba(high, low, close, mst_atr, st_mult)
    return atr, vma, mvma, sma_val, st_trend

def run_backtest_full(df, vma_len, mvma_len, atr_len, micro_atr_len, sma_len,
                      st_period, st_mult, tp_mult, sl_mult, exit_on_yellow, start_eval_idx):
    high = df['High'].values.astype(float)
    low = df['Low'].values.astype(float)
    close = df['Close'].values.astype(float)
    open_p = df['Open'].values.astype(float)
    
    tr = compute_tr_numba(high, low, close)
    atr, vma, mvma, sma_val, st_trend = calculate_indicators_numba(
        high, low, close, tr,
        vma_len, mvma_len, atr_len, micro_atr_len, sma_len, st_period, st_mult
    )
    
    return run_trade_simulation_numba(
        open_p, high, low, close, atr, vma, mvma, sma_val, st_trend,
        tp_mult, sl_mult, exit_on_yellow, start_eval_idx
    )

# ---------------------------------------------------------------------------
# 4. Calculation of Quantitative Metrics & Score
# ---------------------------------------------------------------------------
def compute_trade_metrics(pnl_arr, exit_prices, directions, entry_indices, exit_indices, dt_arr, start_price):
    trades = len(pnl_arr)
    if trades == 0:
        return {
            "Total Trades": 0, "Winning Trades": 0, "Losing Trades": 0, "Win Rate": 0.0,
            "Profit Factor": 0.0, "Average Profit": 0.0, "Average Loss": 0.0, "Largest Win": 0.0,
            "Largest Loss": 0.0, "Risk/Reward Ratio": 0.0, "Expectancy": 0.0, "Sharpe Ratio": 0.0,
            "CAGR": 0.0, "Maximum Drawdown": 0.0, "Recovery Factor": 0.0, "Net P&L": 0.0,
            "Average Holding Time": 0.0, "Trades Per Year": 0.0, "Robustness Score": 0.0,
            "Optimization Score": 0.0
        }
        
    net_pnl = np.sum(pnl_arr)
    wins = np.sum(pnl_arr > 0)
    losses = np.sum(pnl_arr <= 0)
    win_rate = wins / trades
    
    gross_prof = np.sum(pnl_arr[pnl_arr > 0])
    gross_loss = abs(np.sum(pnl_arr[pnl_arr < 0]))
    pf = gross_prof / gross_loss if gross_loss > 0 else (gross_prof if gross_prof > 0 else 0.0)
    
    avg_prof = np.mean(pnl_arr[pnl_arr > 0]) if wins > 0 else 0.0
    avg_loss = np.mean(pnl_arr[pnl_arr <= 0]) if losses > 0 else 0.0
    largest_win = np.max(pnl_arr) if wins > 0 else 0.0
    largest_loss = np.min(pnl_arr) if losses > 0 else 0.0
    
    rr_ratio = abs(avg_prof / avg_loss) if avg_loss != 0 else 0.0
    expectancy = (win_rate * avg_prof) + ((1.0 - win_rate) * avg_loss)
    
    std_val = np.std(pnl_arr)
    sharpe = (np.mean(pnl_arr) / std_val * np.sqrt(252)) if std_val > 0 else 0.0
    
    equity = np.zeros(trades + 1)
    equity[0] = start_price
    for t_idx in range(trades):
        equity[t_idx+1] = equity[t_idx] + pnl_arr[t_idx]
        
    peak = equity[0]
    drawdowns_pct = []
    drawdowns_points = []
    
    for t_idx in range(len(equity)):
        if equity[t_idx] > peak:
            peak = equity[t_idx]
        dd_pts = peak - equity[t_idx]
        drawdowns_points.append(dd_pts)
        dd_pct = (dd_pts / peak) * 100.0 if peak > 0 else 0.0
        drawdowns_pct.append(dd_pct)
        
    max_dd_pct = np.max(drawdowns_pct)
    max_dd_pts = np.max(drawdowns_points)
    
    recovery_factor = net_pnl / max_dd_pts if max_dd_pts > 0 else net_pnl
    
    start_dt = pd.to_datetime(dt_arr[0])
    end_dt = pd.to_datetime(dt_arr[-1])
    years_held = max(0.1, (end_dt - start_dt).days / 365.25)
    
    final_eq = start_price + net_pnl
    cagr = (((final_eq / start_price) ** (1.0 / years_held)) - 1.0) * 100.0 if final_eq > 0 else 0.0
    
    avg_hold = np.mean(exit_indices - entry_indices)
    trades_per_year = trades / years_held
    
    # Linear stability of equity curve
    linear_x = np.arange(len(equity))
    slope, intercept = np.polyfit(linear_x, equity, 1)
    linear_fit = slope * linear_x + intercept
    corr_matrix = np.corrcoef(equity, linear_fit)
    stability = corr_matrix[0, 1] if not np.isnan(corr_matrix[0, 1]) else 0.0
    
    # Normalized scoring metrics
    norm_wr = np.clip((win_rate - 0.50) / 0.30, 0.0, 1.0)
    norm_sharpe = np.clip(sharpe / 3.0, 0.0, 1.0)
    norm_pf = np.clip((pf - 1.0) / 1.5, 0.0, 1.0)
    norm_cagr = np.clip(cagr / 50.0, 0.0, 1.0)
    dd_quality = np.clip(1.0 - (max_dd_pct / 20.0), 0.0, 1.0)
    norm_exp = np.clip(expectancy / 200.0, 0.0, 1.0)
    norm_stab = np.clip(stability, 0.0, 1.0)
    
    opt_score = (norm_cagr * 0.35 +
                  norm_sharpe * 0.20 +
                  norm_pf * 0.15 +
                  norm_wr * 0.10 +
                  norm_exp * 0.10 +
                  dd_quality * 0.05 +
                  norm_stab * 0.05) * 100.0
                  
    is_valid = (win_rate >= 0.55 and pf >= 1.30 and sharpe >= 1.30 and 
                trades >= 200 and max_dd_pct <= 20.0 and recovery_factor >= 2)
        
    robustness_score = opt_score if is_valid else -999999.0
    
    return {
        "Total Trades": int(trades),
        "Winning Trades": int(wins),
        "Losing Trades": int(losses),
        "Win Rate": win_rate,
        "Profit Factor": pf,
        "Average Profit": avg_prof,
        "Average Loss": avg_loss,
        "Largest Win": largest_win,
        "Largest Loss": largest_loss,
        "Risk/Reward Ratio": rr_ratio,
        "Expectancy": expectancy,
        "Sharpe Ratio": sharpe,
        "CAGR": cagr,
        "Maximum Drawdown": max_dd_pct,
        "Recovery Factor": recovery_factor,
        "Net P&L": net_pnl,
        "Average Holding Time": avg_hold,
        "Trades Per Year": trades_per_year,
        "Robustness Score": robustness_score,
        "Optimization Score": opt_score,
        "Is Valid": is_valid
    }

# ---------------------------------------------------------------------------
# 5. Single Timeframe Optimizer (SQLite-backed per timeframe)
# ---------------------------------------------------------------------------
def optimize_timeframe(tf):
    csv_file = f"E:\\Sensex testing\\nifty spot\\NIFTY_50_{tf}m.csv"
    if not os.path.exists(csv_file):
        print(f"[Timeframe {tf}m] Data file not found. Skipping.")
        return None
        
    df = pd.read_csv(csv_file)
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df = df.sort_values('Datetime').reset_index(drop=True)
    
    # Warmup calculations (done on full history)
    high_fl = df['High'].values.astype(float)
    low_fl = df['Low'].values.astype(float)
    close_fl = df['Close'].values.astype(float)
    open_fl = df['Open'].values.astype(float)
    dt_fl = df['Datetime'].values
    tr_fl = compute_tr_numba(high_fl, low_fl, close_fl)
    
    # Identify indices corresponding to the 2021-01-01 -> latest available evaluation period
    eval_mask = df['Datetime'] >= '2021-01-01 00:00:00'
    eval_indices = np.where(eval_mask)[0]
    if len(eval_indices) == 0:
        print(f"[Timeframe {tf}m] No evaluation data found. Skipping.")
        return None
        
    start_eval_idx = eval_indices[0]
    
    # Pre-calculate baseline metrics
    baseline_params = {
        "vma_len": 7, "mvma_len": 4, "atr_len": 14, "micro_atr_len": 10, "sma_len": 18,
        "st_period": 10, "st_mult": 1.1, "tp_mult": 1.5, "sl_mult": 1.5, "exit_on_yellow": True
    }
    
    base_atr, base_vma, base_mvma, base_sma, base_st_trend = calculate_indicators_numba(
        high_fl, low_fl, close_fl, tr_fl,
        7, 4, 14, 10, 18, 10, 1.1
    )
    base_res = run_trade_simulation_numba(
        open_fl, high_fl, low_fl, close_fl, base_atr, base_vma, base_mvma, base_sma, base_st_trend,
        1.5, 1.5, True, start_eval_idx
    )
    
    base_t_entry   = base_res[2]
    base_t_exit    = base_res[3]
    base_t_prices  = base_res[1]
    base_t_dirs    = base_res[4]
    base_t_pnl     = base_res[5]
    base_t_reasons = base_res[6]
            
    base_metrics = compute_trade_metrics(
        base_t_pnl, base_t_prices, base_t_dirs,
        base_t_entry, base_t_exit, dt_fl[eval_indices], close_fl[start_eval_idx]
    )
    points_pnl_sum = np.sum((base_t_prices - base_res[0]) * base_t_dirs) if len(base_t_pnl) > 0 else 0.0
    print(f"[Timeframe {tf}m] Baseline run complete. Trades: {base_metrics['Total Trades']}, Python P&L (Points): {points_pnl_sum:.2f}, TV P&L (INR): {base_metrics['Net P&L']:.2f}")

    # Parameter search spaces
    vidya_lengths = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
    mvma_lengths = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    atr_lengths = [7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22]
    micro_atr_lengths = [5, 6, 7, 8, 9, 10, 12, 14, 16]
    sma_lengths = [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30]
    st_periods = [5, 6, 7, 8, 9, 10, 11, 12, 14, 16]
    st_multipliers = [0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]
    tp_multipliers = [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]
    sl_multipliers = [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]

    # SQLite backed study per timeframe to prevent locks
    db_path = f"nifty_optuna_{tf}m.db"
    db_exists = os.path.exists(db_path)
    if db_exists:
        print(f"[Timeframe {tf}m] Found existing database: {db_path}. Resuming...")
    else:
        print(f"[Timeframe {tf}m] Creating new database: {db_path}")
        
    storage_url = f"sqlite:///{db_path}"
    study_name = f"NIFTY_{tf}m_study"
    
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(),
        pruner=optuna.pruners.MedianPruner()
    )
    
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    trials_done = len(completed_trials)
    print(f"[Timeframe {tf}m] Found {trials_done} completed trials in database.")
    
    # Enqueue baseline trial only if database is new/empty
    if trials_done == 0:
        study.enqueue_trial(baseline_params)
        
    trials_to_run = max(0, 1000 - trials_done)
    
    def objective(trial):
        vma_len = trial.suggest_categorical("vma_len", vidya_lengths)
        mvma_len = trial.suggest_categorical("mvma_len", mvma_lengths)
        atr_len = trial.suggest_categorical("atr_len", atr_lengths)
        micro_atr_len = trial.suggest_categorical("micro_atr_len", micro_atr_lengths)
        sma_len = trial.suggest_categorical("sma_len", sma_lengths)
        st_period = trial.suggest_categorical("st_period", st_periods)
        st_mult = trial.suggest_categorical("st_mult", st_multipliers)
        tp_mult = trial.suggest_categorical("tp_mult", tp_multipliers)
        sl_mult = trial.suggest_categorical("sl_mult", sl_multipliers)
        exit_on_yellow = trial.suggest_categorical("exit_on_yellow", [True, False])
        
        atr, vma, mvma, sma_val, st_trend = calculate_indicators_numba(
            high_fl, low_fl, close_fl, tr_fl,
            vma_len, mvma_len, atr_len, micro_atr_len, sma_len, st_period, st_mult
        )
        res = run_trade_simulation_numba(
            open_fl, high_fl, low_fl, close_fl, atr, vma, mvma, sma_val, st_trend,
            tp_mult, sl_mult, exit_on_yellow, start_eval_idx
        )
        
        t_pnl = res[5]
        metrics = compute_trade_metrics(
            t_pnl, res[1], res[4], res[2], res[3], dt_fl[eval_indices], close_fl[start_eval_idx]
        )
        return metrics["Robustness Score"]

    if trials_to_run > 0:
        print(f"[Timeframe {tf}m] Starting Optuna search (running remaining {trials_to_run} trials)...")
        study.optimize(objective, n_trials=trials_to_run, n_jobs=1)
    else:
        print(f"[Timeframe {tf}m] Already has 1000 or more completed trials. Skipping optimize phase.")
    
    # -----------------------------------------------------------------------
    # 6. Robustness Selection Process (Neighboring parameter checks)
    # -----------------------------------------------------------------------
    # Get top 10 trials based on their optimization values
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    valid_trials = [t for t in completed_trials if t.value > -900000.0]
    if len(valid_trials) > 0:
        sorted_trials = sorted(valid_trials, key=lambda x: x.value, reverse=True)
    else:
        print(f"[Timeframe {tf}m] WARNING: No trials met the validation criteria! Falling back to invalid trials.")
        sorted_trials = sorted(completed_trials, key=lambda x: x.value, reverse=True)
    top_candidates = sorted_trials[:10]
    
    best_candidate_params = None
    best_robustness_score = -9999999999.0
    best_metrics = None
    
    print(f"[Timeframe {tf}m] Evaluating neighboring combinations for robustness...")
    for candidate in top_candidates:
        cp = candidate.params
        
        # Grid parameters maps for step index calculations
        param_lists = {
            "vma_len": vidya_lengths,
            "mvma_len": mvma_lengths,
            "atr_len": atr_lengths,
            "micro_atr_len": micro_atr_lengths,
            "sma_len": sma_lengths,
            "st_period": st_periods,
            "st_mult": st_multipliers,
            "tp_mult": tp_multipliers,
            "sl_mult": sl_multipliers
        }
        
        neighbors = []
        # Generate 1-step neighbors (one parameter varied at a time)
        for key, p_list in param_lists.items():
            curr_val = cp[key]
            curr_idx = p_list.index(curr_val)
            # Down step
            if curr_idx > 0:
                neighbor_down = cp.copy()
                neighbor_down[key] = p_list[curr_idx - 1]
                neighbors.append(neighbor_down)
            # Up step
            if curr_idx < len(p_list) - 1:
                neighbor_up = cp.copy()
                neighbor_up[key] = p_list[curr_idx + 1]
                neighbors.append(neighbor_up)
                
        # Evaluate all neighbors
        neighbor_scores = []
        for nb in neighbors:
            atr, vma, mvma, sma_val, st_trend = calculate_indicators_numba(
                high_fl, low_fl, close_fl, tr_fl,
                nb["vma_len"], nb["mvma_len"], nb["atr_len"], nb["micro_atr_len"], nb["sma_len"],
                nb["st_period"], nb["st_mult"]
            )
            res = run_trade_simulation_numba(
                open_fl, high_fl, low_fl, close_fl, atr, vma, mvma, sma_val, st_trend,
                nb["tp_mult"], nb["sl_mult"], cp["exit_on_yellow"], start_eval_idx
            )
            
            t_pnl = res[5]
            metrics = compute_trade_metrics(
                t_pnl, res[1], res[4], res[2], res[3], dt_fl[eval_indices], close_fl[start_eval_idx]
            )
            neighbor_scores.append(metrics["Robustness Score"])
            
        avg_neighbor_score = np.mean(neighbor_scores) if neighbor_scores else candidate.value
        # Final selection score combines the candidate score and the neighbors average score
        stability_score = 0.5 * candidate.value + 0.5 * avg_neighbor_score
        
        if stability_score > best_robustness_score:
            best_robustness_score = stability_score
            best_candidate_params = cp
            
    # Re-run best robust parameters to get final outputs and metrics
    best_atr, best_vma, best_mvma, best_sma, best_st_trend = calculate_indicators_numba(
        high_fl, low_fl, close_fl, tr_fl,
        best_candidate_params["vma_len"], best_candidate_params["mvma_len"], best_candidate_params["atr_len"],
        best_candidate_params["micro_atr_len"], best_candidate_params["sma_len"],
        best_candidate_params["st_period"], best_candidate_params["st_mult"]
    )
    best_res = run_trade_simulation_numba(
        open_fl, high_fl, low_fl, close_fl, best_atr, best_vma, best_mvma, best_sma, best_st_trend,
        best_candidate_params["tp_mult"], best_candidate_params["sl_mult"], best_candidate_params["exit_on_yellow"], start_eval_idx
    )
    
    t_entry   = best_res[2]
    t_exit    = best_res[3]
    t_prices  = best_res[1]
    t_dirs    = best_res[4]
    t_pnl     = best_res[5]
    t_reasons = best_res[6]
            
    best_metrics = compute_trade_metrics(
        t_pnl, t_prices, t_dirs,
        t_entry, t_exit, dt_fl[eval_indices], close_fl[start_eval_idx]
    )
    
    # Process yearly performance details for output
    trades_df = pd.DataFrame({
        "Entry Datetime": pd.to_datetime(dt_fl[t_entry]),
        "P&L": t_pnl
    })
    trades_df['Year'] = trades_df['Entry Datetime'].dt.year
    
    yearly_perf = []
    for yr in [2021, 2022, 2023, 2024, 2025, 2026]:
        df_yr = trades_df[trades_df['Year'] == yr]
        yr_pnl = df_yr['P&L'].values
        t_count = len(yr_pnl)
        if t_count == 0:
            yearly_perf.append({"Year": yr, "Trades": 0, "Win Rate": 0.0, "PF": 0.0, "Net P&L": 0.0, "Sharpe": 0.0, "Drawdown": 0.0})
            continue
        w_count = np.sum(yr_pnl > 0)
        wr = w_count / t_count
        gp = np.sum(yr_pnl[yr_pnl > 0])
        gl = abs(np.sum(yr_pnl[yr_pnl < 0]))
        pf = gp / gl if gl > 0 else gp
        npnl = np.sum(yr_pnl)
        
        std_p = np.std(yr_pnl)
        sh = np.mean(yr_pnl) / std_p * np.sqrt(252) if std_p > 0 else 0.0
        
        cum_p = np.cumsum(yr_pnl)
        peak = np.maximum.accumulate(cum_p)
        dd = peak - cum_p
        max_dd_pts = np.max(dd) if len(dd) > 0 else 0.0
        max_dd_pct = (max_dd_pts / 1000000.0) * 100.0
        
        yearly_perf.append({
            "Year": yr,
            "Trades": t_count,
            "Win Rate": wr,
            "PF": pf,
            "Net P&L": npnl,
            "Sharpe": sh,
            "Drawdown": max_dd_pct
        })
        
    # Get top 10 trial combinations and their metrics to save
    top_trials_data = []
    for t_idx, tr in enumerate(sorted_trials[:10]):
        top_trials_data.append({
            "Rank": t_idx + 1,
            "Params": tr.params,
            "Value": tr.value
        })
        
    # Compile all Optuna trials to save
    all_trials_data = []
    for tr in completed_trials:
        all_trials_data.append({
            "Trial Number": tr.number,
            "Params": tr.params,
            "Value": tr.value
        })
        
    timeframe_res = {
        "tf": tf,
        "best_params": best_candidate_params,
        "metrics": best_metrics,
        "yearly_perf": yearly_perf,
        "top_trials": top_trials_data,
        "all_trials": all_trials_data,
        "baseline_metrics": base_metrics
    }
    
    best_points_pnl_sum = np.sum((t_prices - best_res[0]) * t_dirs) if len(t_pnl) > 0 else 0.0
    print(f"[Timeframe {tf}m] Optimization complete! Best robust Python P&L (Points): {best_points_pnl_sum:.2f}, TV P&L (INR): {best_metrics['Net P&L']:.2f}")
    
    return timeframe_res

# ---------------------------------------------------------------------------
# 6. Main Pipeline Runner (Multiprocessing & Excel report generator)
# ---------------------------------------------------------------------------
def run_master_pipeline():
    timeframes = list(range(1, 31))
    
    print("=====================================================================")
    print("NIFTY MASTER TIMEFRAME OPTIMIZATION PIPELINE")
    print("=====================================================================")
    print(f"Timeframes to process: {timeframes}")
    
    num_cores = multiprocessing.cpu_count()
    # Safely parallelize using 3-4 workers (or half of total cores to not overload memory)
    n_workers = max(1, num_cores // 2)
    print(f"Parallelizing optimization across {n_workers} CPU workers...")
    
    t_start = time.time()
    
    with multiprocessing.Pool(processes=n_workers) as pool:
        results = pool.map(optimize_timeframe, timeframes)
        
    t_end = time.time()
    runtime = t_end - t_start
    
    results = [r for r in results if r is not None]
    if not results:
        print("Error: No timeframe optimization results generated. Aborting.")
        return
        
    print("\nAll timeframes completed. Generating master Excel report...")
    
    excel_file = "NIFTY_MASTER_OPTIMIZATION.xlsx"
    wb = openpyxl.Workbook()
    wb.remove(wb.active) # Remove default sheet
    
    navy_dark = "1B365D"
    zebra_light = "F0F4FA"
    white_fill = "FFFFFF"
    accent_green = "E2F0D9"
    accent_red = "FCE4D6"
    
    # Sort timeframes by Net P&L to rank them
    ranked_results = sorted(results, key=lambda x: x["metrics"]["Robustness Score"], reverse=True)
    for rank_idx, res in enumerate(ranked_results):
        res["rank"] = rank_idx + 1

    # --- Sheet 1: FINAL RESULTS ---
    ws_1 = wb.create_sheet(title="FINAL RESULTS")
    ws_1.views.sheetView[0].showGridLines = True
    
    headers_1 = [
        "Timeframe", "VIDYA Length", "Micro VIDYA Length", "ATR Length", "Micro ATR", "SMA Length",
        "Supertrend Period", "Supertrend Multiplier", "TP ATR Multiplier", "SL ATR Multiplier", "Exit On Yellow",
        "Total Trades", "Winning Trades", "Losing Trades", "Win Rate", "Profit Factor", "Average Profit",
        "Average Loss", "Largest Win", "Largest Loss", "Risk Reward Ratio", "Expectancy", "Sharpe Ratio",
        "CAGR", "Maximum Drawdown", "Recovery Factor", "Net P&L", "Average Holding Time", "Trades Per Year",
        "Robustness Score", "Optimization Score", "Rank"
    ]
    ws_1.append(headers_1)
    
    for res in results:
        bp = res["best_params"]
        om = res["metrics"]
        
        ws_1.append([
            f"{res['tf']}m", bp["vma_len"], bp["mvma_len"], bp["atr_len"], bp["micro_atr_len"], bp["sma_len"],
            bp["st_period"], bp["st_mult"], bp["tp_mult"], bp["sl_mult"], str(bp["exit_on_yellow"]),
            om["Total Trades"], om["Winning Trades"], om["Losing Trades"], om["Win Rate"], om["Profit Factor"],
            om["Average Profit"], om["Average Loss"], om["Largest Win"], om["Largest Loss"], om["Risk/Reward Ratio"],
            om["Expectancy"], om["Sharpe Ratio"], om["CAGR"], om["Maximum Drawdown"], om["Recovery Factor"],
            om["Net P&L"], om["Average Holding Time"], om["Trades Per Year"], om["Robustness Score"],
            om["Optimization Score"], res["rank"]
        ])
        
    # --- Sheet 2: RISK MATRIX ---
    ws_2 = wb.create_sheet(title="RISK MATRIX")
    ws_2.views.sheetView[0].showGridLines = True
    headers_2 = [
        "Timeframe", "Net P&L", "CAGR", "Sharpe", "Profit Factor", "Win Rate",
        "Maximum Drawdown", "Recovery Factor", "Expectancy", "Trades", "Robustness Score", "Risk/Reward"
    ]
    ws_2.append(headers_2)
    for res in results:
        om = res["metrics"]
        ws_2.append([
            f"{res['tf']}m", om["Net P&L"], om["CAGR"], om["Sharpe Ratio"], om["Profit Factor"], om["Win Rate"],
            om["Maximum Drawdown"], om["Recovery Factor"], om["Expectancy"], om["Total Trades"],
            om["Robustness Score"], om["Risk/Reward Ratio"]
        ])

    # --- Sheet 3: ALL TRIALS ---
    ws_3 = wb.create_sheet(title="ALL TRIALS")
    ws_3.views.sheetView[0].showGridLines = True
    headers_3 = [
        "Timeframe", "Trial Number", "VIDYA", "Micro VIDYA", "ATR", "Micro ATR", "SMA",
        "Supertrend Period", "Supertrend Multiplier", "TP ATR", "SL ATR", "Exit On Yellow",
        "Robustness Score"
    ]
    ws_3.append(headers_3)
    for res in results:
        tf_name = f"{res['tf']}m"
        for trial in res["all_trials"]:
            p = trial["Params"]
            ws_3.append([
                tf_name, trial["Trial Number"], p.get("vma_len", np.nan), p.get("mvma_len", np.nan),
                p.get("atr_len", np.nan), p.get("micro_atr_len", np.nan), p.get("sma_len", np.nan),
                p.get("st_period", np.nan), p.get("st_mult", np.nan), p.get("tp_mult", np.nan),
                p.get("sl_mult", np.nan), str(p.get("exit_on_yellow", np.nan)), trial["Value"]
            ])

    # --- Sheet 4: TOP CONFIGURATIONS ---
    ws_4 = wb.create_sheet(title="TOP CONFIGURATIONS")
    ws_4.views.sheetView[0].showGridLines = True
    headers_4 = [
        "Timeframe", "Rank", "VIDYA", "Micro VIDYA", "ATR", "Micro ATR", "SMA",
        "Supertrend Period", "Supertrend Multiplier", "TP ATR", "SL ATR", "Exit On Yellow",
        "Optimization Score"
    ]
    ws_4.append(headers_4)
    for res in results:
        tf_name = f"{res['tf']}m"
        for tr in res["top_trials"]:
            p = tr["Params"]
            ws_4.append([
                tf_name, tr["Rank"], p.get("vma_len", np.nan), p.get("mvma_len", np.nan),
                p.get("atr_len", np.nan), p.get("micro_atr_len", np.nan), p.get("sma_len", np.nan),
                p.get("st_period", np.nan), p.get("st_mult", np.nan), p.get("tp_mult", np.nan),
                p.get("sl_mult", np.nan), str(p.get("exit_on_yellow", np.nan)), tr["Value"]
            ])

    # --- Sheet 5: YEARLY PERFORMANCE ---
    ws_5 = wb.create_sheet(title="YEARLY PERFORMANCE")
    ws_5.views.sheetView[0].showGridLines = True
    headers_5 = ["Timeframe", "Year", "Trades", "Win Rate", "PF", "Net P&L", "Drawdown", "Sharpe"]
    ws_5.append(headers_5)
    for res in results:
        tf_name = f"{res['tf']}m"
        for yp in res["yearly_perf"]:
            ws_5.append([
                tf_name, yp["Year"], yp["Trades"], yp["Win Rate"], yp["PF"],
                yp["Net P&L"], yp["Drawdown"], yp["Sharpe"]
            ])

    # --- Sheet 6: RANKING ---
    ws_6 = wb.create_sheet(title="RANKING")
    ws_6.views.sheetView[0].showGridLines = True
    headers_6 = ["Metric", "Best Timeframe", "Value", "Parameters"]
    ws_6.append(headers_6)
    
    best_overall = ranked_results[0]
    ws_6.append(["Best Overall Timeframe", f"{best_overall['tf']}m", best_overall["metrics"]["Robustness Score"], str(best_overall["best_params"])])
    
    best_cagr = max(results, key=lambda x: x["metrics"]["CAGR"])
    ws_6.append(["Highest CAGR", f"{best_cagr['tf']}m", f"{best_cagr['metrics']['CAGR']:.2f}%", str(best_cagr["best_params"])])
    
    best_sharpe = max(results, key=lambda x: x["metrics"]["Sharpe Ratio"])
    ws_6.append(["Highest Sharpe", f"{best_sharpe['tf']}m", best_sharpe["metrics"]["Sharpe Ratio"], str(best_sharpe["best_params"])])
    
    best_pf = max(results, key=lambda x: x["metrics"]["Profit Factor"])
    ws_6.append(["Highest Profit Factor", f"{best_pf['tf']}m", best_pf["metrics"]["Profit Factor"], str(best_pf["best_params"])])
    
    best_wr = max(results, key=lambda x: x["metrics"]["Win Rate"])
    ws_6.append(["Highest Win Rate", f"{best_wr['tf']}m", f"{best_wr['metrics']['Win Rate']*100:.2f}%", str(best_wr["best_params"])])
    
    best_dd = min(results, key=lambda x: x["metrics"]["Maximum Drawdown"])
    ws_6.append(["Lowest Drawdown", f"{best_dd['tf']}m", f"{best_dd['metrics']['Maximum Drawdown']:.2f}%", str(best_dd["best_params"])])

    # -----------------------------------------------------------------------
    # Formatting and Styling Sheets
    # -----------------------------------------------------------------------
    font_family = "Inter"
    font_base = Font(name=font_family, size=10, bold=False, color="000000")
    font_header = Font(name=font_family, size=10, bold=True, color="FFFFFF")
    
    fill_header = PatternFill(start_color=navy_dark, end_color=navy_dark, fill_type="solid")
    fill_zebra = PatternFill(start_color=zebra_light, end_color=zebra_light, fill_type="solid")
    fill_white = PatternFill(start_color=white_fill, end_color=white_fill, fill_type="solid")
    
    border_thin = Side(border_style="thin", color="D3D3D3")
    cell_border = Border(left=border_thin, right=border_thin, top=border_thin, bottom=border_thin)
    
    for ws in wb.worksheets:
        for r_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=ws.max_row, min_col=1, max_col=ws.max_column)):
            for cell in row:
                cell.font = font_base
                cell.border = cell_border
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=False)
                
                if r_idx == 0:
                    cell.font = font_header
                    cell.fill = fill_header
                    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    ws.row_dimensions[cell.row].height = 28
                else:
                    ws.row_dimensions[cell.row].height = 20
                    if cell.row % 2 == 0:
                        cell.fill = fill_zebra
                    else:
                        cell.fill = fill_white
                        
                    header_val = ws.cell(row=1, column=cell.column).value
                    if header_val in ["Net P&L", "Average Profit", "Average Loss", "Largest Win", "Largest Loss", "P&L", "Value"]:
                        cell.number_format = "[$₹-4009] #,##0.00;([$₹-4009] #,##0.00);\"-\""
                    elif header_val in ["Win Rate", "Probability of Loss"]:
                        cell.number_format = "0.0%"
                    elif header_val in ["CAGR", "Maximum Drawdown", "Validation Score", "Optimization Score", "Robustness Score", "Score", "Drawdown"]:
                        cell.number_format = "0.00"
                    elif header_val in ["Sharpe Ratio", "Recovery Factor", "Profit Factor", "Expectancy", "Average Holding Time", "Trades Per Year", "Risk/Reward Ratio", "Sharpe", "PF", "Risk/Reward"]:
                        cell.number_format = "0.00"
                    elif header_val in ["Total Trades", "Winning Trades", "Losing Trades", "Trades", "Trial Number", "Rank", "Year"]:
                        cell.number_format = "#,##0"
                        
        for col in ws.columns:
            max_len = 0
            for cell in col:
                val = str(cell.value or '')
                if cell.number_format and ('₹' in cell.number_format or '$' in cell.number_format):
                    val = "₹" + val
                if len(val) > max_len:
                    max_len = len(val)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
            
    wb.save(excel_file)
    wb.close()
    
    total_optuna_trials = len(results) * 1000
    
    print("\n" + "="*40)
    print("NIFTY OPTIMIZATION COMPLETE")
    print("="*40)
    print(f"Timeframes Completed: {len(results)}/30")
    print(f"Total Trials: {total_optuna_trials}")
    print(f"\nBest Overall Timeframe: {best_overall['tf']}m")
    print(f"Best Parameters: {best_overall['best_params']}")
    print(f"\nHighest CAGR: {best_cagr['metrics']['CAGR']:.2f}% (Timeframe: {best_cagr['tf']}m)")
    print(f"Highest Sharpe: {best_sharpe['metrics']['Sharpe Ratio']:.2f} (Timeframe: {best_sharpe['tf']}m)")
    print(f"Highest Profit Factor: {best_pf['metrics']['Profit Factor']:.2f} (Timeframe: {best_pf['tf']}m)")
    print(f"Lowest Drawdown: {best_dd['metrics']['Maximum Drawdown']:.2f}% (Timeframe: {best_dd['tf']}m)")
    print(f"\nBest Robust Configuration (Overall winner):\n{best_overall['best_params']}")
    print(f"\nOutput:\n{excel_file}")
    print(f"\nRuntime: {runtime:.2f} seconds")
    print("="*40)

if __name__ == "__main__":
    run_master_pipeline()
