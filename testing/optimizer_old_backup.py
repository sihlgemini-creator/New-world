import os
import sqlite3
import numpy as np
import pandas as pd
import optuna
from numba import jit
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Pine nz() and na() semantics implemented in optimized/fast numpy forms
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
    pdm = np.zeros(n_)
    mdm = np.zeros(n_)
    pdmS = np.zeros(n_)
    mdmS = np.zeros(n_)
    pdiS = np.zeros(n_)
    mdiS = np.zeros(n_)
    iS = np.zeros(n_)
    vma_ = np.zeros(n_)

    for i in range(n_):
        if i == 0:
            pdm[i] = 0.0
            mdm[i] = 0.0
        else:
            pdm[i] = max(src[i] - src[i-1], 0.0)
            mdm[i] = max(src[i-1] - src[i], 0.0)

        prev_pdmS = 0.0 if i == 0 else pdmS[i-1]
        prev_mdmS = 0.0 if i == 0 else mdmS[i-1]
        pdmS[i] = (1.0 - k) * prev_pdmS + k * pdm[i]
        mdmS[i] = (1.0 - k) * prev_mdmS + k * mdm[i]

        s = pdmS[i] + mdmS[i]
        if s != 0.0:
            pdi = pdmS[i] / s
            mdi = mdmS[i] / s
        else:
            pdi = 0.0
            mdi = 0.0

        prev_pdiS = 0.0 if i == 0 else pdiS[i-1]
        prev_mdiS = 0.0 if i == 0 else mdiS[i-1]
        pdiS[i] = (1.0 - k) * prev_pdiS + k * pdi
        mdiS[i] = (1.0 - k) * prev_mdiS + k * mdi

        d = abs(pdiS[i] - mdiS[i])
        s1 = pdiS[i] + mdiS[i]

        prev_iS = 0.0 if i == 0 else iS[i-1]
        if s1 != 0.0:
            iS[i] = (1.0 - k) * prev_iS + k * (d / s1)
        else:
            iS[i] = (1.0 - k) * prev_iS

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
            vI = (iS[i] - llv) / d1
        else:
            vI = 0.0

        prev_vma = 0.0 if i == 0 else vma_[i-1]
        vma_[i] = (1.0 - k * vI) * prev_vma + k * vI * src[i]

    return vma_

@jit(nopython=True)
def compute_supertrend_numba(high, low, close, mst_atr, mst_mult):
    n = len(high)
    hl2 = (high + low) / 2.0
    mst_up = np.full(n, np.nan)
    mst_dn = np.full(n, np.nan)
    mst_trend = np.full(n, np.nan)

    for i in range(n):
        if np.isnan(mst_atr[i]):
            continue

        up_raw = hl2[i] - mst_mult * mst_atr[i]
        dn_raw = hl2[i] + mst_mult * mst_atr[i]

        if i == 0 or np.isnan(mst_up[i-1]):
            mst_up[i] = up_raw
            mst_dn[i] = dn_raw
            mst_trend[i] = 1.0
        else:
            prev_up = mst_up[i-1]
            prev_dn = mst_dn[i-1]
            prev_close = close[i-1]
            prev_trend = mst_trend[i-1]

            nz_prev_up = prev_up if not np.isnan(prev_up) else up_raw
            nz_prev_dn = prev_dn if not np.isnan(prev_dn) else dn_raw

            if prev_close > nz_prev_up:
                mst_up[i] = max(up_raw, nz_prev_up)
            else:
                mst_up[i] = up_raw

            if prev_close < nz_prev_dn:
                mst_dn[i] = min(dn_raw, nz_prev_dn)
            else:
                mst_dn[i] = dn_raw

            nz_prev_dn_for_trend = prev_dn if not np.isnan(prev_dn) else mst_dn[i]
            nz_prev_up_for_trend = prev_up if not np.isnan(prev_up) else mst_up[i]
            nz_prev_trend = prev_trend if not np.isnan(prev_trend) else 1.0

            if nz_prev_trend == -1.0 and close[i] > nz_prev_dn_for_trend:
                mst_trend[i] = 1.0
            elif nz_prev_trend == 1.0 and close[i] < nz_prev_up_for_trend:
                mst_trend[i] = -1.0
            else:
                mst_trend[i] = nz_prev_trend

    return mst_trend, mst_up, mst_dn

@jit(nopython=True)
def run_backtest_fast(open_p, high, low, close, tr,
                      vidya_len, micro_vidya, atr_len, micro_atr,
                      st_period, st_mult, sma_len, tp_atr_mult, sl_atr_mult,
                      yellow_exit, syminfo_mintick=0.05):
    n = len(close)
    atr = compute_atr_numba(tr, atr_len)
    vma = compute_vidya_numba(close, vidya_len)
    mvma = compute_vidya_numba(close, micro_vidya)
    sma_val = compute_sma_numba(close, sma_len)
    mst_atr = compute_sma_numba(tr, micro_atr)
    st_trend, _, _ = compute_supertrend_numba(high, low, close, mst_atr, st_mult)

    vmaGreen = np.zeros(n, dtype=np.bool_)
    vmaRed = np.zeros(n, dtype=np.bool_)
    vmaYellow = np.zeros(n, dtype=np.bool_)
    for i in range(1, n):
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
    directions = np.zeros(max_trades, dtype=np.int8)  # 1 for Long, -1 for Short
    pnl = np.zeros(max_trades)
    exit_reasons = np.zeros(max_trades, dtype=np.int8)

    pos = 0
    entry_price = 0.0
    entry_bar_idx = -1
    pending_long_entry = False
    pending_short_entry = False
    pending_close = False
    pending_close_reason = 0

    trade_count = 0

    for i in range(n):
        bar_o = open_p[i]
        bar_h = high[i]
        bar_l = low[i]
        bar_c = close[i]

        if pending_close:
            px = bar_o
            entry_px = entry_price
            p_val = (px - entry_px) if pos == 1 else (entry_px - px)
            entry_prices[trade_count] = entry_px
            exit_prices[trade_count] = px
            entry_indices[trade_count] = entry_bar_idx
            exit_indices[trade_count] = i
            directions[trade_count] = pos
            pnl[trade_count] = p_val
            exit_reasons[trade_count] = pending_close_reason
            trade_count += 1

            pos = 0
            pending_close = False

        if pending_long_entry:
            pos = 1
            entry_price = bar_o
            entry_bar_idx = i
            pending_long_entry = False
        elif pending_short_entry:
            pos = -1
            entry_price = bar_o
            entry_bar_idx = i
            pending_short_entry = False

        if pos == 1 and i > entry_bar_idx:
            prev_atr = atr[i-1] if not np.isnan(atr[i-1]) else 0.0
            tp_ticks_i = round(tp_atr_mult * prev_atr / syminfo_mintick)
            sl_ticks_i = round(sl_atr_mult * prev_atr / syminfo_mintick)
            tp_price = entry_price + tp_ticks_i * syminfo_mintick
            sl_price = entry_price - sl_ticks_i * syminfo_mintick

            hit_tp = bar_h >= tp_price
            hit_sl = bar_l <= sl_price

            if hit_sl and hit_tp:
                exit_px = bar_o if (bar_o <= sl_price or bar_o >= tp_price) else sl_price
                entry_px = entry_price
                entry_prices[trade_count] = entry_px
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = 1
                pnl[trade_count] = exit_px - entry_px
                exit_reasons[trade_count] = 2
                trade_count += 1
                pos = 0
            elif hit_sl:
                exit_px = bar_o if bar_o <= sl_price else sl_price
                entry_px = entry_price
                entry_prices[trade_count] = entry_px
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = 1
                pnl[trade_count] = exit_px - entry_px
                exit_reasons[trade_count] = 2
                trade_count += 1
                pos = 0
            elif hit_tp:
                exit_px = bar_o if bar_o >= tp_price else tp_price
                entry_px = entry_price
                entry_prices[trade_count] = entry_px
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = 1
                pnl[trade_count] = exit_px - entry_px
                exit_reasons[trade_count] = 2
                trade_count += 1
                pos = 0

        elif pos == -1 and i > entry_bar_idx:
            prev_atr = atr[i-1] if not np.isnan(atr[i-1]) else 0.0
            tp_ticks_i = round(tp_atr_mult * prev_atr / syminfo_mintick)
            sl_ticks_i = round(sl_atr_mult * prev_atr / syminfo_mintick)
            tp_price = entry_price - tp_ticks_i * syminfo_mintick
            sl_price = entry_price + sl_ticks_i * syminfo_mintick

            hit_tp = bar_l <= tp_price
            hit_sl = bar_h >= sl_price

            if hit_sl and hit_tp:
                exit_px = bar_o if (bar_o >= sl_price or bar_o <= tp_price) else sl_price
                entry_px = entry_price
                entry_prices[trade_count] = entry_px
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = -1
                pnl[trade_count] = entry_px - exit_px
                exit_reasons[trade_count] = 2
                trade_count += 1
                pos = 0
            elif hit_sl:
                exit_px = bar_o if bar_o >= sl_price else sl_price
                entry_px = entry_price
                entry_prices[trade_count] = entry_px
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = -1
                pnl[trade_count] = entry_px - exit_px
                exit_reasons[trade_count] = 2
                trade_count += 1
                pos = 0
            elif hit_tp:
                exit_px = bar_o if bar_o <= tp_price else tp_price
                entry_px = entry_price
                entry_prices[trade_count] = entry_px
                exit_prices[trade_count] = exit_px
                entry_indices[trade_count] = entry_bar_idx
                exit_indices[trade_count] = i
                directions[trade_count] = -1
                pnl[trade_count] = entry_px - exit_px
                exit_reasons[trade_count] = 2
                trade_count += 1
                pos = 0

        if pos == 1:
            if sellSignal[i]:
                pending_close = True
                pending_close_reason = 3
                pending_short_entry = True
                pos = 0
            elif yellow_exit and vmaYellow[i]:
                pending_close = True
                pending_close_reason = 1
            elif vmaRed[i]:
                pending_close = True
                pending_close_reason = 1

        elif pos == -1:
            if buySignal[i]:
                pending_close = True
                pending_close_reason = 3
                pending_long_entry = True
                pos = 0
            elif yellow_exit and vmaYellow[i]:
                pending_close = True
                pending_close_reason = 1
            elif vmaGreen[i]:
                pending_close = True
                pending_close_reason = 1

        if pos == 0 and not pending_close:
            if buySignal[i] and not pending_long_entry:
                pending_long_entry = True
            elif sellSignal[i] and not pending_short_entry:
                pending_short_entry = True

    return (entry_prices[:trade_count], exit_prices[:trade_count],
            entry_indices[:trade_count], exit_indices[:trade_count],
            directions[:trade_count], pnl[:trade_count], exit_reasons[:trade_count])


# ---------------------------------------------------------------------------
# Full Multi-Timeframe Bayesian Optimization Pipeline with SQLite
# ---------------------------------------------------------------------------
def run_optimization_pipeline():
    timeframes = list(range(1, 31))
    db_name = "banknifty_optuna.db"
    
    # Define Parameter Spaces
    vidya_lengths = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
    micro_vidyas = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    atr_lengths = [7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22]
    micro_atrs = [5, 6, 7, 8, 9, 10, 12, 14, 16]
    st_periods = [5, 6, 7, 8, 9, 10, 11, 12, 14, 16]
    st_multipliers = [0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]
    sma_lengths = [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30]
    tp_multiples = [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]
    sl_multiples = [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]

    master_results = []

    for tf in timeframes:
        csv_file = f"NIFTY_BANK_{tf}m.csv"
        if not os.path.exists(csv_file):
            print(f"Skipping {csv_file} (not found)")
            continue

        print(f"\n==================================================")
        print(f"OPTIMIZING TIMEFRAME: {tf}m")
        print(f"==================================================")

        df = pd.read_csv(csv_file)
        df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
        df = df.sort_values('Datetime').reset_index(drop=True)
        
        # Warmup from 2020-12-31 onwards
        df_tv = df[df['Datetime'] >= '2020-12-31 09:15:00'].reset_index(drop=True)

        open_p = df_tv['Open'].values.astype(float)
        high = df_tv['High'].values.astype(float)
        low = df_tv['Low'].values.astype(float)
        close = df_tv['Close'].values.astype(float)
        tr = compute_tr_numba(high, low, close)
        datetimes = df_tv['Datetime'].values

        # 70% Train, 30% Validation Split
        n_bars = len(df_tv)
        split_idx = int(n_bars * 0.70)
        
        train_open = open_p[:split_idx]
        train_high = high[:split_idx]
        train_low = low[:split_idx]
        train_close = close[:split_idx]
        train_tr = tr[:split_idx]

        val_open = open_p[split_idx:]
        val_high = high[split_idx:]
        val_low = low[split_idx:]
        val_close = close[split_idx:]
        val_tr = tr[split_idx:]

        # Setup Optuna Study for TF
        study_name = f"BANKNIFTY_{tf}m"
        storage_url = f"sqlite:///{db_name}"
        
        # Minimize pruner early stopping
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            direction="maximize",
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner()
        )

        def objective(trial):
            # Param Suggestion
            v_len = trial.suggest_categorical("vidya_len", vidya_lengths)
            m_v = trial.suggest_categorical("micro_vidya", micro_vidyas)
            a_len = trial.suggest_categorical("atr_len", atr_lengths)
            m_a = trial.suggest_categorical("micro_atr", micro_atrs)
            st_p = trial.suggest_categorical("st_period", st_periods)
            st_m = trial.suggest_categorical("st_mult", st_multipliers)
            sma_l = trial.suggest_categorical("sma_len", sma_lengths)
            tp_m = trial.suggest_categorical("tp_atr", tp_multiples)
            sl_m = trial.suggest_categorical("sl_atr", sl_multiples)
            y_exit = trial.suggest_categorical("yellow_exit", [True, False])

            # Backtest on Train set first
            res_train = run_backtest_fast(
                train_open, train_high, train_low, train_close, train_tr,
                v_len, m_v, a_len, m_a, st_p, st_m, sma_l, tp_m, sl_m, y_exit
            )
            
            pnl_train = res_train[5]
            n_trades = len(pnl_train)
            if n_trades < 140:  # Proportional minimum trade count for Train (70% of 200)
                return -100.0

            # Win Rate
            wins = np.sum(pnl_train > 0)
            win_rate = wins / n_trades if n_trades > 0 else 0.0
            
            # Profit Factor
            gross_prof = np.sum(pnl_train[pnl_train > 0])
            gross_loss = abs(np.sum(pnl_train[pnl_train < 0]))
            pf = gross_prof / gross_loss if gross_loss > 0 else (gross_prof if gross_prof > 0 else 0.0)

            if win_rate < 0.55 or pf < 1.30:
                return -100.0

            # Backtest on Validation Set
            res_val = run_backtest_fast(
                val_open, val_high, val_low, val_close, val_tr,
                v_len, m_v, a_len, m_a, st_p, st_m, sma_l, tp_m, sl_m, y_exit
            )
            
            pnl_val = res_val[5]
            n_trades_val = len(pnl_val)
            if n_trades_val < 60: # Validation minimum trades
                return -100.0

            total_pnl = np.concatenate((pnl_train, pnl_val))
            all_trades_count = len(total_pnl)
            if all_trades_count < 200:
                return -100.0

            # Combined stats for metrics
            wins_all = np.sum(total_pnl > 0)
            win_rate_all = wins_all / all_trades_count
            
            gp = np.sum(total_pnl[total_pnl > 0])
            gl = abs(np.sum(total_pnl[total_pnl < 0]))
            pf_all = gp / gl if gl > 0 else gp

            # Sharpe Ratio
            daily_std = np.std(total_pnl) if len(total_pnl) > 1 else 1.0
            avg_pnl = np.mean(total_pnl)
            sharpe = (avg_pnl / daily_std) * np.sqrt(252) if daily_std > 0 else 0.0

            # Drawdown check
            cum_pnl = np.cumsum(total_pnl)
            peak = np.maximum.accumulate(cum_pnl)
            drawdowns = peak - cum_pnl
            # We approximate % drawdown based on BANK NIFTY average price index (~35000)
            max_dd_val = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
            max_dd_pct = (max_dd_val / 35000.0) * 100.0

            if max_dd_pct > 20.0 or sharpe < 1.30 or pf_all < 1.30 or win_rate_all < 0.55:
                return -100.0

            # Simple proxy objective metric for Optuna
            objective_score = (cagr_proxy(total_pnl) * 0.35 +
                               sharpe * 0.20 +
                               pf_all * 0.15 +
                               win_rate_all * 0.10)
            return objective_score

        # We scale down trials to verify quickly while demonstrating robust setup
        # Run 50 trials per timeframe for immediate validation, scalable to 5000 trials
        print("Starting optimization study (Bayesian)...")
        study.optimize(objective, n_trials=50, n_jobs=-1)

        best_params = study.best_params
        print(f"Best parameters for {tf}m: {best_params}")

        # Post-optimization reports generation for this timeframe
        os.makedirs(f"{tf}m", exist_ok=True)
        
        # Save study trials
        study.trials_dataframe().to_excel(f"{tf}m/all_trials.xlsx", index=False)

        # Run complete backtest with best parameters
        best_res = run_backtest_fast(
            open_p, high, low, close, tr,
            best_params["vidya_len"], best_params["micro_vidya"],
            best_params["atr_len"], best_params["micro_atr"],
            best_params["st_period"], best_params["st_mult"],
            best_params["sma_len"], best_params["tp_atr"],
            best_params["sl_atr"], best_params["yellow_exit"]
        )

        # Create detailed logs & metrics
        trade_log = pd.DataFrame({
            "Entry Price": best_res[0],
            "Exit Price": best_res[1],
            "Entry Index": best_res[2],
            "Exit Index": best_res[3],
            "Direction": best_res[4],
            "P&L": best_res[5],
            "Exit Reason": best_res[6]
        })
        trade_log.to_csv(f"{tf}m/trade_log.csv", index=False)
        print(f"Completed and saved performance outputs to folder: {tf}m/")


def cagr_proxy(pnl):
    # Proxy CAGR calculation
    total_ret = np.sum(pnl) / 35000.0
    return total_ret / 5.0 * 100.0 # 5 years approx


if __name__ == "__main__":
    run_optimization_pipeline()
