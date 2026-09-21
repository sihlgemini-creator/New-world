import pandas as pd
import numpy as np
import os
import time
import logging

# ==================================================================
# XAUUSD Hawkes - $5K PROP CHALLENGE SIMULATION
# Account: $5,000 | Target +8% ($400) | Max Loss 10% ($500, static)
# Daily Drawdown 5% ($250 from day-start equity) | Min 3 trading days
# Fixed lot sizes 0.05 and 0.10 (configurable), optional stop-loss (points)
# Rule (strict bands as clarified): 2 < hawkes_intensity < 4,
#   intensity_score in {3,4}, |momentum| > threshold, direction = momentum sign
# ==================================================================

import xauusd_hawkes_signal_optimization as opt

OUTPUT_DIR = r'E:\strategy testing\XAUUSD_Hawkes_Prop_Simulation'
START_BALANCE = 5000.0
PROFIT_TARGET = 0.08 * START_BALANCE     # $400
MAX_LOSS = 0.10 * START_BALANCE          # $500 (static, from initial)
DAILY_DD = 0.05 * START_BALANCE          # $250
MIN_TRADING_DAYS = 3
HOLD = 8
LOT_SIZES = [0.05, 0.10]                 # fixed lots per trade
SL_POINTS_GRID = [None, 10, 15, 20, 30]  # None = no stop (time exit only)

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger("XAUUSDPropSim")


def build_trades(feat):
    """Strict rule: 2 < HI < 4, SC in {3,4}, |mom| > q70, direction = mom sign."""
    hi = feat['hawkes_intensity'].to_numpy(dtype=float)
    sc = feat['intensity_score'].to_numpy(dtype=float)
    mom = feat['price_momentum'].to_numpy(dtype=float)
    th_mom = feat['price_momentum'].abs().quantile(0.70)
    base = (hi > 2.0) & (hi < 4.0) & (sc >= 3) & (sc <= 4) & (np.abs(mom) > th_mom)
    buy = base & (mom > 0)
    sell = base & (mom < 0)
    return buy, sell, th_mom


def simulate(feat, buy, sell, lot, sl_points):
    o = feat['open'].to_numpy(dtype=float)
    h = feat['high'].to_numpy(dtype=float)
    l = feat['low'].to_numpy(dtype=float)
    c = feat['close'].to_numpy(dtype=float)
    ts = pd.to_datetime(feat.index)
    n = len(feat)
    oz = lot * 100.0
    sig = np.where(buy, 1, np.where(sell, -1, 0))
    rows = []
    balance = START_BALANCE
    day_start_eq = START_BALANCE
    cur_day = None
    status = 'ENDED_DATA'
    fail_reason = ''
    trade_dates = set()
    min_equity_total = START_BALANCE
    max_daily_used = 0.0
    pass_trade_no = None

    for i in np.where(sig != 0)[0]:
        if status in ('PASSED', 'FAILED'):
            break
        side = sig[i]
        e_i = i + 1
        if e_i >= n:
            break
        d = ts[i].date()
        if d != cur_day:
            cur_day = d
            day_start_eq = balance
        day_floor = day_start_eq - DAILY_DD
        total_floor = START_BALANCE - MAX_LOSS
        entry = o[e_i]
        trade_dates.add(d)

        # per-candle path (entry candle .. exit candle), loss capped at SL
        path = []
        stopped = False
        for k in range(1, HOLD + 1):
            ci = e_i + k - 1
            if ci >= n:
                break
            close_pnl = side * (c[ci] - entry) * oz
            if sl_points is not None:
                close_pnl = max(close_pnl, -sl_points * oz)
            path.append((ts[ci], close_pnl))
            # intra-trade limit checks (floating equity)
            eq = balance + close_pnl
            min_equity_total = min(min_equity_total, eq)
            max_daily_used = max(max_daily_used, day_start_eq - eq)
            if eq < day_floor:
                status = 'FAILED'
                fail_reason = f'DAILY DD 5% breach: equity {eq:.2f} < floor {day_floor:.2f}'
                stopped = True
                break
            if eq < total_floor:
                status = 'FAILED'
                fail_reason = f'MAX LOSS 10% breach: equity {eq:.2f} < floor {total_floor:.2f}'
                stopped = True
                break
        if stopped:
            final_pnl = path[-1][1]
            balance += final_pnl
            rows.append(dict(trade_no=len(rows) + 1, time=ts[i], side='BUY' if side > 0 else 'SELL',
                             entry=entry, pnl=round(final_pnl, 2), balance=round(balance, 2),
                             result='BREACH', exit='stopped at limit'))
            break

        # normal exit at close of candle T+8
        xi = e_i + HOLD
        final_pnl = side * (c[xi] - entry) * oz if xi < n else np.nan
        if np.isnan(final_pnl):
            rows.append(dict(trade_no=len(rows) + 1, time=ts[i], side='BUY' if side > 0 else 'SELL',
                             entry=entry, pnl=np.nan, balance=round(balance, 2),
                             result='NOT_AVAILABLE', exit='data ended'))
            break
        balance += final_pnl
        r = 'WIN' if final_pnl > 0 else ('LOSS' if final_pnl < 0 else 'FLAT')
        rows.append(dict(trade_no=len(rows) + 1, time=ts[i], side='BUY' if side > 0 else 'SELL',
                         entry=entry, pnl=round(final_pnl, 2), balance=round(balance, 2),
                         result=r, exit=f'close +{HOLD}'))
        min_equity_total = min(min_equity_total, balance)
        if balance >= START_BALANCE + PROFIT_TARGET and len(trade_dates) >= MIN_TRADING_DAYS:
            status = 'PASSED'
            pass_trade_no = len(rows)
        elif balance >= START_BALANCE + PROFIT_TARGET:
            pass  # target hit but need more trading days

    return dict(status=status, fail_reason=fail_reason, balance=balance,
                trade_log=pd.DataFrame(rows), n_trades=len(rows),
                n_days=len(trade_dates), min_equity=min_equity_total,
                max_daily_dd_used=round(max_daily_used, 2),
                max_total_dd_used=round(START_BALANCE - min_equity_total, 2),
                pass_trade_no=pass_trade_no)


def main():
    t0 = time.time()
    df = opt.load_data()
    feat = opt.compute_features(df)
    buy, sell, th_mom = build_trades(feat)
    n_sig = int((buy | sell).sum())
    logger.info(f"Strict rule signals: {n_sig} (2<HI<4, SC 3-4, |mom|>{th_mom:.6f})")

    results = []
    logs = {}
    for lot in LOT_SIZES:
        for sl in SL_POINTS_GRID:
            r = simulate(feat, buy, sell, lot, sl)
            logs[(lot, sl)] = r['trade_log']
            passed = r['status'] == 'PASSED'
            target_hit = r['balance'] >= START_BALANCE + PROFIT_TARGET
            results.append({
                'Lot Size': lot,
                'Stop Loss (points)': sl if sl is not None else 'NONE',
                '$ per point': lot * 100,
                'Result': r['status'],
                'Failed Reason': r['fail_reason'],
                'Final Balance ($)': round(r['balance'], 2),
                'Total P&L ($)': round(r['balance'] - START_BALANCE, 2),
                'Target 8% Hit': 'Yes' if target_hit else 'No',
                'Min Trading Days (3) Met': 'Yes' if r['n_days'] >= MIN_TRADING_DAYS else 'No',
                'Trades Taken': r['n_trades'],
                'Trading Days': r['n_days'],
                'Max Daily DD Used ($)': r['max_daily_dd_used'],
                'Daily Limit ($)': DAILY_DD,
                'Max Total DD Used ($)': r['max_total_dd_used'],
                'Total Limit ($)': MAX_LOSS,
                'Limits Exceeded': 'No' if r['status'] != 'FAILED' else 'Yes (challenge failed)',
            })
            logger.info(f"lot {lot} SL {sl}: {r['status']} | balance {r['balance']:.2f} | "
                        f"{r['n_trades']} trades | maxDailyDD {r['max_daily_dd_used']:.0f} | {r['fail_reason']}")

    res_df = pd.DataFrame(results)

    xlsx = os.path.join(OUTPUT_DIR, 'XAUUSD_5K_Prop_Simulation.xlsx')
    tmp = xlsx + '.tmp.xlsx'
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        res_df.to_excel(writer, sheet_name='Results', index=False)
        opt.style_sheet(writer, 'Results')
        for (lot, sl), log in logs.items():
            name = f"Trades_{lot}L_SL{sl if sl else 'none'}"[:31]
            log.to_excel(writer, sheet_name=name, index=False)
            opt.style_sheet(writer, name)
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

    csv_path = os.path.join(OUTPUT_DIR, 'XAUUSD_5K_Prop_Simulation.csv')
    res_df.to_csv(csv_path, index=False)
    logger.info(f"Saved: {xlsx} / {csv_path}")

    print("\n===== $5K PROP CHALLENGE SIMULATION =====")
    print(f"Rule: 2 < HI < 4, SC 3-4, |mom| > {th_mom * 100:.4f}% | Signals: {n_sig}")
    print(f"Limits: target +${PROFIT_TARGET:.0f} (8%), max loss ${MAX_LOSS:.0f} (10%), "
          f"daily ${DAILY_DD:.0f} (5%), min {MIN_TRADING_DAYS} days\n")
    print(res_df[['Lot Size', 'Stop Loss (points)', 'Result', 'Final Balance ($)',
                  'Trades Taken', 'Max Daily DD Used ($)', 'Max Total DD Used ($)',
                  'Failed Reason']].to_string(index=False))
    print("\n========================================\n")
    logger.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
