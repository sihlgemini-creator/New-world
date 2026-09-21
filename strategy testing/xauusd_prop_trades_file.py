import pandas as pd
import numpy as np
import os
import time
import logging

# ==================================================================
# XAUUSD $5K PROP CHALLENGE - FULL TRADE FILE
# Every trade with ALL entry parameters, condition checks, SL, exit,
# running balance, distance to limits, and PASS/FAIL status.
# Configs: (0.10 lot, SL 10), (0.05 lot, SL 10), (0.10 lot, no SL)
# ==================================================================

import xauusd_hawkes_signal_optimization as opt
import xauusd_prop_simulation as psm

OUTPUT_DIR = psm.OUTPUT_DIR
HOLD = psm.HOLD
CONFIGS = [(0.10, 10), (0.05, 10), (0.10, None)]

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger("XAUUSDPropTrades")


def run_config(feat, buy, sell, th_mom, lot, sl_points):
    o = feat['open'].to_numpy(dtype=float)
    c = feat['close'].to_numpy(dtype=float)
    hi = feat['hawkes_intensity'].to_numpy(dtype=float)
    ni = feat['normalized_intensity'].to_numpy(dtype=float)
    sc = feat['intensity_score'].to_numpy(dtype=float)
    d1 = feat['intensity_change_1'].to_numpy(dtype=float)
    mom = feat['price_momentum'].to_numpy(dtype=float)
    ts = pd.to_datetime(feat.index)
    n = len(feat)
    oz = lot * 100.0
    sig = np.where(buy, 1, np.where(sell, -1, 0))
    rows = []
    balance = psm.START_BALANCE
    day_start_eq = psm.START_BALANCE
    cur_day = None
    status = 'RUNNING'
    trade_dates = set()

    for i in np.where(sig != 0)[0]:
        if status == 'PASSED':
            break
        side = sig[i]
        e_i = i + 1
        if e_i >= n:
            break
        d = ts[i].date()
        if d != cur_day:
            cur_day = d
            day_start_eq = balance
        trade_dates.add(d)
        day_floor = day_start_eq - psm.DAILY_DD
        total_floor = psm.START_BALANCE - psm.MAX_LOSS
        entry = o[e_i]
        sl_price = entry - side * sl_points if sl_points else np.nan

        # path with SL cap (close-based)
        min_float = np.inf
        breach = None
        for k in range(1, HOLD + 1):
            ci = e_i + k - 1
            if ci >= n:
                break
            fl = side * (c[ci] - entry) * oz
            if sl_points:
                fl = max(fl, -sl_points * oz)
            min_float = min(min_float, fl)
            eq = balance + fl
            if eq < day_floor:
                breach = f'DAILY DD BREACH (eq {eq:.2f} < floor {day_floor:.2f})'
                break
            if eq < total_floor:
                breach = f'MAX LOSS BREACH (eq {eq:.2f} < floor {total_floor:.2f})'
                break

        xi = e_i + HOLD
        raw_pnl = side * (c[xi] - entry) * oz if xi < n else np.nan
        sl_hit = bool(sl_points and not np.isnan(raw_pnl) and raw_pnl < -sl_points * oz)
        final_pnl = max(raw_pnl, -sl_points * oz) if (sl_points and not np.isnan(raw_pnl)) else raw_pnl
        exit_price = (entry - side * sl_points) if sl_hit else (c[xi] if xi < n else np.nan)
        bars = next((k for k in range(1, HOLD + 1)
                     if sl_points and (e_i + k - 1) < n and
                     side * (c[e_i + k - 1] - entry) * oz <= -sl_points * oz), HOLD) if sl_hit else HOLD

        balance_before = balance
        if not np.isnan(final_pnl):
            balance += final_pnl
        result = ('WIN' if final_pnl > 0 else 'LOSS' if final_pnl < 0
                  else 'FLAT' if final_pnl == 0 else 'N/A')
        if breach:
            status = 'FAILED'

        rows.append({
            'Trade #': len(rows) + 1,
            'Day': str(d),
            'Signal Time': ts[i],
            'Entry Time': ts[e_i],
            'Side': 'BUY' if side > 0 else 'SELL',
            'Lot': lot,
            '$/point': oz,
            # ---- ENTRY PARAMETERS / CONDITIONS ----
            'Hawkes Intensity': round(hi[i], 4),
            'Cond HI >2 and <4': 'PASS' if (2 < hi[i] < 4) else 'FAIL',
            'Intensity Score': int(sc[i]),
            'Cond SC = 3 or 4': 'PASS' if sc[i] in (3, 4) else 'FAIL',
            'Normalized Intensity': round(ni[i], 4),
            'Price Momentum %': round(mom[i] * 100, 4),
            'Cond |Mom| > 0.158%': 'PASS' if abs(mom[i]) > th_mom else 'FAIL',
            'Cond Mom Direction': 'PASS' if (side > 0) == (mom[i] > 0) else 'FAIL',
            'Intensity Change': round(d1[i], 4),
            'Signal Strength': round(float(opt.signal_strength(
                {'ni_band': None, 'hi_band': (2, 4), 'sc_band': (3, 4),
                 'th_ic': None, 'th_mom': None},
                np.array([ni[i]]), np.array([hi[i]]), np.array([sc[i]]),
                np.array([d1[i]]), np.array([mom[i]]),
                np.array([feat['intensity_acceleration'].iloc[i]]), side > 0)[0]), 1),
            # ---- TRADE ----
            'Entry Price': entry,
            'SL Price': sl_price,
            'Exit Price': exit_price,
            'Exit Reason': 'STOP LOSS' if sl_hit else ('Time exit +8' if not np.isnan(raw_pnl) else 'DATA ENDED'),
            'Bars Held': bars,
            'P&L ($)': round(final_pnl, 2) if not np.isnan(final_pnl) else np.nan,
            'Result': result,
            'Balance Before ($)': round(balance_before, 2),
            'Balance After ($)': round(balance, 2),
            'Target Progress %': round((balance - psm.START_BALANCE) / psm.PROFIT_TARGET * 100, 1),
            'Day Start Equity ($)': round(day_start_eq, 2),
            'Daily Floor ($)': round(day_floor, 2),
            'Daily Headroom Left ($)': round(min_float + balance_before - day_floor, 2),
            'Total Floor ($)': total_floor,
            'Total Headroom Left ($)': round(balance - total_floor, 2),
            'Limits Exceeded': 'NO' if not breach else 'YES',
            'Breach Detail': breach or '',
            'Challenge Status': status if status != 'RUNNING' else
                ('PASSED' if (balance >= psm.START_BALANCE + psm.PROFIT_TARGET
                              and len(trade_dates) >= psm.MIN_TRADING_DAYS) else 'RUNNING'),
        })
        if breach:
            break
        if balance >= psm.START_BALANCE + psm.PROFIT_TARGET and len(trade_dates) >= psm.MIN_TRADING_DAYS:
            status = 'PASSED'
            rows[-1]['Challenge Status'] = 'PASSED'

    return pd.DataFrame(rows), status, balance, len(trade_dates)


def main():
    t0 = time.time()
    df = opt.load_data()
    feat = opt.compute_features(df)
    buy, sell, th_mom = psm.build_trades(feat)

    summary_rows = []
    sheets = {}
    for lot, sl in CONFIGS:
        log, status, balance, n_days = run_config(feat, buy, sell, th_mom, lot, sl)
        name = f"{lot}L_SL{sl if sl else 'none'}"
        sheets[name] = log
        passed_trades = log[log['Challenge Status'] == 'PASSED']
        summary_rows.append({
            'Config': name,
            'Rule': '2 < HI < 4 AND SC in {3,4} AND |mom| > 0.158% -> BUY/SELL by momentum sign',
            'Entry': 'Next candle OPEN after signal candle close',
            'Exit': f'SL {sl} points or time exit +8 candles' if sl else 'Time exit +8 candles',
            'Final Status': status,
            'Final Balance ($)': round(balance, 2),
            'Total P&L ($)': round(balance - psm.START_BALANCE, 2),
            'Trades Taken': len(log),
            'Trading Days': n_days,
            'Passed On Trade #': int(passed_trades['Trade #'].iloc[0]) if len(passed_trades) else None,
            'Passed On Date': str(passed_trades['Signal Time'].iloc[0]) if len(passed_trades) else None,
            'Worst Daily Headroom Left ($)': log['Daily Headroom Left ($)'].min(),
            'Worst Total Headroom Left ($)': log['Total Headroom Left ($)'].min(),
            'Limits Exceeded': 'NO' if (log['Limits Exceeded'] == 'NO').all() else 'YES',
        })
        logger.info(f"{name}: {status} | balance {balance:.2f} | {len(log)} trades | {n_days} days")

    summary = pd.DataFrame(summary_rows)
    xlsx = os.path.join(OUTPUT_DIR, 'XAUUSD_5K_Prop_Trades_Full.xlsx')
    tmp = xlsx + '.tmp.xlsx'
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        summary.to_excel(writer, sheet_name='Summary', index=False)
        opt.style_sheet(writer, 'Summary')
        for name, log in sheets.items():
            log.to_excel(writer, sheet_name=name[:31], index=False)
            opt.style_sheet(writer, name[:31])
    if os.path.exists(xlsx):
        for attempt in range(5):
            try:
                os.remove(xlsx)
                break
            except PermissionError:
                time.sleep(2)
        else:
            raise PermissionError(f"Close {xlsx} and re-run.")
    os.rename(tmp, xlsx)
    csv_path = os.path.join(OUTPUT_DIR, 'XAUUSD_5K_Prop_Trades_0.10L_SL10.csv')
    sheets['0.1L_SL10'].to_csv(csv_path, index=False)
    logger.info(f"Saved: {xlsx} + {csv_path}")
    print(summary.to_string(index=False))
    logger.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
