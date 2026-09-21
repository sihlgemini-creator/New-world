import pandas as pd
import numpy as np
import os
import time
import logging

# ==================================================================
# XAUUSD Hawkes - PROPER TRADES FILE
# One row per trade with full context:
#   signal time, exact conditions satisfied, entry (next candle open),
#   candle-by-candle path, exit (8-candle time exit), P&L, MFE/MAE,
#   and whether new signals appeared during the trade.
# Uses the best rule selected by xauusd_hawkes_signal_optimization.
# ==================================================================

import xauusd_hawkes_signal_optimization as opt

OUTPUT_DIR = opt.OUTPUT_DIR
HOLD = opt.EVAL_HORIZON          # 8 candles

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger("XAUUSDHawkesTrades")


def main():
    t0 = time.time()
    df = opt.load_data()
    feat = opt.compute_features(df)
    entry, buy_rets, buy_pnls, mfm_buy, mam_buy = opt.compute_outcomes(feat)

    # re-select the best rule exactly as the optimizer does
    ic_vals = sorted(feat['intensity_change_1'].abs().quantile(opt.IC_QUANTILES).tolist())
    mom_vals = sorted(feat['price_momentum'].abs().quantile(opt.MOM_QUANTILES).tolist())
    rules = opt.build_rules(ic_vals, mom_vals)
    res = opt.evaluate_rules(rules, feat, entry, buy_rets, buy_pnls, mfm_buy, mam_buy)
    eligible = res[res['Meets Min Sample']]
    best_row = eligible.iloc[0]
    best_rule = next(r for r in rules if r['rule_id'] == best_row['Rule ID'])
    logger.info(f"Rule: ID {best_rule['rule_id']} | {opt.rule_logic_text(best_rule)}")

    ni = feat['normalized_intensity'].to_numpy(dtype=float)
    hi = feat['hawkes_intensity'].to_numpy(dtype=float)
    sc = feat['intensity_score'].to_numpy(dtype=float)
    d1 = feat['intensity_change_1'].to_numpy(dtype=float)
    mom = feat['price_momentum'].to_numpy(dtype=float)
    accel = feat['intensity_acceleration'].to_numpy(dtype=float)
    bm, sm = opt.rule_masks(best_rule, ni, hi, sc, d1, mom)

    idx = feat.index.to_numpy()
    o = feat['open'].to_numpy(dtype=float)
    h = feat['high'].to_numpy(dtype=float)
    l = feat['low'].to_numpy(dtype=float)
    c = feat['close'].to_numpy(dtype=float)
    n = len(feat)
    oz = opt.LOT_SIZE_OZ * opt.NUM_LOTS

    ts = pd.to_datetime(idx)
    signal_mask = bm | sm
    signal_rows = np.where(signal_mask)[0]

    rows = []
    prev_exit_i = -1
    for tno, i in enumerate(signal_rows, start=1):
        side = 'BUY' if bm[i] else 'SELL'
        sign = 1.0 if side == 'BUY' else -1.0
        e_i = i + 1                              # entry candle
        x_i = i + 1 + HOLD                       # exit candle (close)
        e_price = o[e_i] if e_i < n else np.nan
        has_exit = x_i < n
        x_price = c[x_i] if has_exit else np.nan
        ret = sign * (x_price / e_price - 1.0) if has_exit else np.nan
        pnl = ret * e_price * oz - opt.TRANSACTION_COST_USD if has_exit else np.nan

        # path during trade (entry candle -> exit candle)
        path_hi = h[e_i:x_i + 1] if e_i < n else np.array([np.nan])
        path_lo = l[e_i:x_i + 1] if e_i < n else np.array([np.nan])
        mfe_pts = sign * (np.nanmax(path_hi) - e_price) if e_i < n else np.nan
        mae_pts = sign * (e_price - np.nanmin(path_lo)) if e_i < n else np.nan

        # what happened candle by candle (closes from entry candle)
        closes = [c[e_i + k] if e_i + k < n else np.nan for k in range(HOLD)]

        # new signals while this trade was open (entry candle .. exit-1 candle)
        win_bm = bm[e_i:max(e_i, x_i)] if e_i < n else np.array([], dtype=bool)
        win_sm = sm[e_i:max(e_i, x_i)] if e_i < n else np.array([], dtype=bool)
        new_same = int((win_bm if side == 'BUY' else win_sm).sum())
        new_opp = int((win_sm if side == 'BUY' else win_bm).sum())

        rows.append({
            'Trade #': tno,
            'Signal Time': ts[i],
            'Entry Time': ts[e_i] if e_i < n else None,
            'Exit Time': ts[x_i] if has_exit else None,
            'Side': side,
            'Signal Strength': round(float(opt.signal_strength(
                best_rule, np.array([ni[i]]), np.array([hi[i]]), np.array([sc[i]]),
                np.array([d1[i]]), np.array([mom[i]]), np.array([accel[i]]),
                side == 'BUY')[0]), 1),
            # ---- exact conditions satisfied at signal ----
            'Hawkes Intensity': round(hi[i], 4),
            'HI in 2-4': 2.0 <= hi[i] <= 4.0,
            'Intensity Score': sc[i],
            'SC in 3-4': 3 <= sc[i] <= 4,
            'Normalized Intensity': round(ni[i], 4),
            'Price Momentum %': round(mom[i] * 100, 4),
            'Momentum > 0.158%': abs(mom[i]) > best_rule['th_mom'],
            'Intensity Change': round(d1[i], 4),
            # ---- prices ----
            'Signal Open': o[i], 'Signal High': h[i], 'Signal Low': l[i], 'Signal Close': c[i],
            'Entry Price': e_price,
            'Exit Price': x_price,
            'Bars Held': HOLD if has_exit else 'OPEN/NOT_AVAILABLE',
            'Exit Reason': f'Time exit (close of candle +{HOLD})' if has_exit else 'NOT_AVAILABLE (data ended)',
            # ---- outcome ----
            'Return %': round(ret * 100, 4) if has_exit else np.nan,
            'P&L ($)': round(pnl, 2) if has_exit else np.nan,
            'Result': opt.classify(ret) if has_exit else 'NOT_AVAILABLE',
            'MFE (points)': round(mfe_pts, 2) if e_i < n else np.nan,
            'MFE ($)': round(mfe_pts * oz, 2) if e_i < n else np.nan,
            'MAE (points)': round(mae_pts, 2) if e_i < n else np.nan,
            'MAE ($)': round(mae_pts * oz, 2) if e_i < n else np.nan,
            # ---- in-trade events ----
            'Overlaps Previous Trade': 'Yes' if e_i <= prev_exit_i else 'No',
            'New Same-Side Signals In Trade': new_same,
            'New Opposite Signals In Trade': new_opp,
        })
        for k, cl in enumerate(closes, start=1):
            rows[-1][f'Close_{k}'] = cl
        if has_exit:
            prev_exit_i = x_i

    trades = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, 'XAUUSD_Hawkes_Trades.csv')
    trades.to_csv(csv_path, index=False)
    logger.info(f"CSV saved: {csv_path} ({len(trades)} trades)")

    # summary sheet
    done = trades.dropna(subset=['P&L ($)'])
    w = done[done['P&L ($)'] > 0]
    l = done[done['P&L ($)'] < 0]
    summary = pd.DataFrame([
        {'Metric': 'Rule', 'Value': opt.rule_logic_text(best_rule)},
        {'Metric': 'Total trades', 'Value': len(trades)},
        {'Metric': 'Closed trades', 'Value': len(done)},
        {'Metric': 'Wins / Losses', 'Value': f'{len(w)} / {len(l)}'},
        {'Metric': 'Win rate', 'Value': round(len(w) / (len(w) + len(l)), 4)},
        {'Metric': 'Total P&L ($)', 'Value': round(done['P&L ($)'].sum(), 2)},
        {'Metric': 'Avg P&L per trade ($)', 'Value': round(done['P&L ($)'].mean(), 2)},
        {'Metric': 'Avg win ($)', 'Value': round(w['P&L ($)'].mean(), 2)},
        {'Metric': 'Avg loss ($)', 'Value': round(l['P&L ($)'].mean(), 2)},
        {'Metric': 'Avg MFE (points)', 'Value': round(done['MFE (points)'].mean(), 2)},
        {'Metric': 'Avg MAE (points)', 'Value': round(done['MAE (points)'].mean(), 2)},
        {'Metric': 'Entry rule', 'Value': 'Signal at candle T close; entry at candle T+1 OPEN; '
                                          'exit at close of candle T+9 (= 8 candles held).'},
        {'Metric': 'New signals during trade', 'Value': 'Do NOT close the trade; each signal is an '
                                                        'independent 8-candle trade (may overlap).'},
    ])

    xlsx_path = os.path.join(OUTPUT_DIR, 'XAUUSD_Hawkes_Trades.xlsx')
    tmp = xlsx_path + '.tmp.xlsx'
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        trades.to_excel(writer, sheet_name='Trades', index=False)
        opt.style_sheet(writer, 'Trades')
        summary.to_excel(writer, sheet_name='Summary', index=False)
        opt.style_sheet(writer, 'Summary')
    if os.path.exists(xlsx_path):
        for attempt in range(5):
            try:
                os.remove(xlsx_path)
                break
            except PermissionError:
                logger.warning(f"[LOCK] {xlsx_path} open (attempt {attempt+1}/5)")
                time.sleep(2)
        else:
            raise PermissionError(f"Close {xlsx_path} and re-run.")
    os.rename(tmp, xlsx_path)
    logger.info(f"Excel saved: {xlsx_path}")
    logger.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
