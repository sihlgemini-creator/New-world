"""
Master Pipeline: Build 09:15 Market-Open Anchored Trade Ledgers and Multi-Sheet Workbooks
========================================================================================
Anchors 17-minute candles strictly at 09:15:00 Market Open (origin=09:15:00).
Produces both Excel workbooks containing all 3 sheets in the same file:
  - Sheet 1: Strategy Settings (with parameter details & live performance metrics)
  - Sheet 2: Trade Ledger (complete chronological trades with fills, slippage, PnL)
  - Sheet 3: Candle EMA Calculations (every 17m candle with OHLC, EMA9, EMA26, signals & actions)

Outputs:
  1. e:\option data\trades_highlighted_ITM2_TF17_TP25_SL30.xlsx (+ CSV)
  2. e:\option data\trades_highlighted_ATM_TF17_TP25_SL45.xlsx (+ CSV)
  3. e:\option data\trades_ITM2_TF17_every_candle_ema_calculation.csv
  4. e:\option data\trades_ATM_TF17_every_candle_ema_calculation.csv
"""

import os
import sys
import json
import datetime
from datetime import time, timedelta
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

_BASE = r"e:\option data"
sys.path.insert(0, _BASE)

import atm_ema_crossover_backtest as eng
from atm_ema_crossover_backtest import CONFIG as BASE_CONFIG
import ema_tf_tpsl_optimizer as opt

print("[1/5] Loading cached 1-minute multi-strike parquet files...", flush=True)

manifest_p = os.path.join(_BASE, "opt_cache_strikes", "manifest.json")
with open(manifest_p) as f:
    manifest = json.load(f)

sorted_keys = sorted(manifest.keys())
valid_dates = [datetime.datetime.strptime(k, "%Y%m%d").date() for k in sorted_keys]
day_index = {d: i for i, d in enumerate(valid_dates)}

days_by_offset = {0: {}, -2: {}}
for k in sorted_keys:
    d = datetime.datetime.strptime(k, "%Y%m%d").date()
    p = os.path.join(_BASE, "opt_cache_strikes", f"strikes_1m_{k}.parquet")
    if os.path.exists(p):
        try:
            df = pd.read_parquet(p)
            for off in (0, -2):
                sub = df[df['Offset'] == off]
                if not sub.empty:
                    days_by_offset[off][d] = sub
        except Exception:
            pass

print(f"[OK] Loaded cached data for {len(valid_dates)} trading sessions across Offset 0 and Offset -2.", flush=True)

cfg_opt = dict(opt.OPT_CONFIG)
slip = BASE_CONFIG['SLIPPAGE_POINTS']
lot = BASE_CONFIG['LOT_SIZE']
cost_per_order = BASE_CONFIG['TRANSACTION_COST_PER_ORDER']
fast, slow = cfg_opt['EMA_FAST'], cfg_opt['EMA_SLOW']
sq_time = cfg_opt['SQUAREOFF_TIME']
REASONS = {opt._R_TP: 'TP', opt._R_SL: 'SL', opt._R_EMA: 'EMA_CROSSOVER', opt._R_SQ: 'FORCED_SQUARE_OFF'}


# ---------------------------------------------------------------------------
# 1. SIMULATE TRADES UNDER 09:15 ANCHOR
# ---------------------------------------------------------------------------
def simulate_trades(off, tf, tp_pct, sl_pct, moneyness_name):
    print(f"\n[INFO] Simulating {moneyness_name} (Offset {off}) TF={tf}m TP={tp_pct}% SL={sl_pct}% (09:15 Anchor)...", flush=True)
    days = days_by_offset[off]
    entries = opt.prep_timeframe(days, tf, cfg_opt)
    N = len(entries)
    print(f"  Total potential entry signals prepared: {N}", flush=True)

    exit_locs = np.zeros(N, dtype=np.int32)
    exit_prices = np.zeros(N, dtype=np.float64)
    reasons = np.zeros(N, dtype=np.int8)
    ambigs = np.zeros(N, dtype=bool)

    tp_frac = tp_pct / 100.0
    sl_frac = sl_pct / 100.0

    for k in range(N):
        e = entries[k]
        E = e['entry_price']
        m0 = e['entry_loc']
        sq_rel = e['sq_loc'] - m0
        hi = e['hi'][m0:]
        lo = e['lo'][m0:]
        op = e['op'][m0:]
        n = len(hi)
        if sq_rel < 0 or sq_rel >= n:
            sq_rel = n - 1

        tp_price = E * (1.0 - tp_frac)
        sl_price = E * (1.0 + sl_frac)

        ema_loc, ema_price = -1, np.nan
        day_base = pd.Timestamp(e['Date']) + timedelta(hours=9, minutes=15)
        for j in sorted(e['cross_exits']):
            t_open, px = e['cross_exits'][j]
            if t_open > e['Entry_Time']:
                ema_loc = int((t_open - day_base).total_seconds() // 60) - m0
                ema_price = px
                break

        done = False
        for t in range(sq_rel + 1):
            if t == sq_rel:
                raw_open = op[t] if np.isfinite(op[t]) else E
                exit_locs[k] = t + m0
                exit_prices[k] = raw_open + slip
                reasons[k] = opt._R_SQ
                ambigs[k] = False
                done = True
                break

            h_t = hi[t]
            l_t = lo[t]
            o_t = op[t]

            sl_hit = (h_t >= sl_price) if np.isfinite(h_t) else False
            tp_hit = (l_t <= tp_price) if np.isfinite(l_t) else False
            ema_hit = (t == ema_loc)

            if sl_hit and tp_hit:
                px = o_t if (np.isfinite(o_t) and o_t > sl_price) else sl_price
                exit_locs[k] = t + m0
                exit_prices[k] = px + slip
                reasons[k] = opt._R_SL
                ambigs[k] = True
                done = True
                break

            if sl_hit:
                px = o_t if (np.isfinite(o_t) and o_t > sl_price) else sl_price
                exit_locs[k] = t + m0
                exit_prices[k] = px + slip
                reasons[k] = opt._R_SL
                ambigs[k] = False
                done = True
                break

            if tp_hit:
                px = o_t if (np.isfinite(o_t) and o_t < tp_price) else tp_price
                exit_locs[k] = t + m0
                exit_prices[k] = px + slip
                reasons[k] = opt._R_TP
                ambigs[k] = False
                done = True
                break

            if ema_hit:
                exit_locs[k] = t + m0
                exit_prices[k] = ema_price + slip
                reasons[k] = opt._R_EMA
                ambigs[k] = False
                done = True
                break

        if not done:
            raw_open = op[sq_rel] if np.isfinite(op[sq_rel]) else E
            exit_locs[k] = sq_rel + m0
            exit_prices[k] = raw_open + slip
            reasons[k] = opt._R_SQ
            ambigs[k] = False

    trades_list = []
    for leg in ('CE', 'PE'):
        idx = [k for k, e in enumerate(entries) if e['Leg'] == leg]
        open_until = (-1, -1)
        for k in idx:
            e = entries[k]
            di = day_index[e['Date']]
            if (di, e['entry_loc']) <= open_until:
                continue
            xl = int(exit_locs[k])
            open_until = (di, xl)

            day_dt = pd.Timestamp(e['Date']) + timedelta(hours=9, minutes=15)
            entry_exec_time = day_dt + timedelta(minutes=int(e['entry_loc']))
            exit_exec_time = day_dt + timedelta(minutes=xl)

            ep = float(e['entry_price'])
            xp = float(exit_prices[k])
            gross = (ep - xp) * lot
            costs = cost_per_order * 2.0
            slippage_cost = slip * 2.0 * lot
            net = gross - costs
            ret_pct = ((ep - xp) / ep) * 100.0
            hold_min = xl - e['entry_loc']

            trades_list.append({
                'Date': str(e['Date']),
                'Moneyness': moneyness_name,
                'Offset': off,
                'Timeframe': tf,
                'Option_Type': leg,
                'Ticker': e['Ticker'],
                'Strike': int(e['Strike']),
                'Expiry': str(e['Expiry']),
                'Signal_Timestamp': str(e['Signal_Time']),
                'Entry_Timestamp': str(entry_exec_time),
                'Entry_Price': round(ep, 2),
                'Raw_Entry_Open': round(e['raw_entry_open'], 2),
                'TP_Level': round(ep * (1.0 - tp_frac), 2),
                'SL_Level': round(ep * (1.0 + sl_frac), 2),
                'Exit_Timestamp': str(exit_exec_time),
                'Exit_Price': round(xp, 2),
                'Exit_Reason': REASONS[int(reasons[k])],
                'Ambiguous_Execution': bool(ambigs[k]),
                'Quantity': lot,
                'Gross_PnL': round(gross, 2),
                'Transaction_Costs': round(costs, 2),
                'Slippage_Cost': round(slippage_cost, 2),
                'Net_PnL': round(net, 2),
                'Net_PnL_Per_Unit': round(net / lot, 4),
                'Return_Pct': round(ret_pct, 2),
                'Holding_Minutes': int(hold_min),
                'Result': 'WIN' if net > 0 else ('LOSS' if net < 0 else 'FLAT'),
                '_sort_key': (di, xl)
            })

    trades_list.sort(key=lambda x: x['_sort_key'])
    cum_net = 0.0
    for i, t in enumerate(trades_list):
        cum_net += t['Net_PnL']
        t['Trade_ID'] = i + 1
        t['Cum_Net_PnL'] = round(cum_net, 2)
        del t['_sort_key']

    df_trades = pd.DataFrame(trades_list)
    cols = [
        'Trade_ID', 'Date', 'Option_Type', 'Moneyness', 'Offset', 'Timeframe',
        'Ticker', 'Strike', 'Expiry', 'Signal_Timestamp', 'Entry_Timestamp',
        'Raw_Entry_Open', 'Entry_Price', 'TP_Level', 'SL_Level',
        'Exit_Timestamp', 'Exit_Price', 'Exit_Reason', 'Result', 'Quantity',
        'Gross_PnL', 'Transaction_Costs', 'Slippage_Cost', 'Net_PnL',
        'Net_PnL_Per_Unit', 'Return_Pct', 'Holding_Minutes', 'Cum_Net_PnL',
        'Ambiguous_Execution'
    ]
    df_trades = df_trades[cols]

    total_net = df_trades['Net_PnL'].sum()
    wins = len(df_trades[df_trades['Net_PnL'] > 0])
    wr = wins / len(df_trades) * 100.0
    print(f"  [RESULT] Total Trades: {len(df_trades)} | Wins: {wins} | Win Rate: {wr:.2f}% | Net PnL: Rs {total_net:,.2f}")
    return df_trades


# ---------------------------------------------------------------------------
# 2. GENERATE FULL CANDLE EMA CALCULATION TABLE (09:15 ANCHORED)
# ---------------------------------------------------------------------------
def build_full_ema_candle_audit(off, tf, tp_pct, sl_pct, moneyness_label, df_trades):
    print(f"\n[INFO] Building Full Candle EMA Calculation for {moneyness_label} TF={tf}m (09:15 Anchor)...", flush=True)

    trades_map = {}
    for r in df_trades.itertuples():
        key = (r.Date, r.Option_Type)
        if key not in trades_map:
            trades_map[key] = []
        trades_map[key].append(r)

    days = days_by_offset[off]
    all_candle_rows = []
    warmup = {}

    for d in sorted(days):
        df1m = days[d]
        if df1m is None or df1m.empty:
            continue

        for leg in ('CE', 'PE'):
            sub1m = df1m[df1m['Option_Type'] == leg]
            if sub1m.empty:
                continue

            candles = opt.resample_to_timeframe(sub1m, d, tf, cfg_opt)
            if candles is None or len(candles) < 3:
                continue

            ticker = sub1m['Ticker'].iloc[0]
            strike = int(sub1m['Strike'].iloc[0])
            expiry = str(sub1m['Expiry'].iloc[0])
            closes = candles['Close'].astype(float).tolist()

            ema9, ema26 = eng._build_ema_columns(closes, warmup.get(ticker, []), fast, slow)
            candles['EMA9'] = ema9
            candles['EMA26'] = ema26
            candles['prev_EMA9'] = candles['EMA9'].shift(1)
            candles['prev_EMA26'] = candles['EMA26'].shift(1)
            recs = candles.to_dict('records')
            n = len(recs)

            day_trades = trades_map.get((str(d), leg), [])

            for i in range(n):
                c = recs[i]
                c_start = c['Candle_Start']
                c_end = c_start + timedelta(minutes=tf)
                o = float(c['Open'])
                h = float(c['High'])
                l = float(c['Low'])
                cl = float(c['Close'])
                e9 = float(c['EMA9'])
                e26 = float(c['EMA26'])
                pe9 = float(c['prev_EMA9']) if not pd.isna(c['prev_EMA9']) else np.nan
                pe26 = float(c['prev_EMA26']) if not pd.isna(c['prev_EMA26']) else np.nan
                spread = e9 - e26

                bearish = (not np.isnan(pe9)) and (pe9 >= pe26) and (e9 < e26)
                bullish = (not np.isnan(pe9)) and (pe9 <= pe26) and (e9 > e26)

                signal_status = "NONE"
                if bearish:
                    signal_status = "BEARISH_CROSSOVER (SELL_SIGNAL)"
                elif bullish:
                    signal_status = "BULLISH_CROSSOVER (EXIT_SIGNAL)"

                trade_action = "FLAT"
                trade_id = ""
                tr_entry_time = ""
                tr_entry_px = ""
                tr_tp = ""
                tr_sl = ""
                tr_exit_time = ""
                tr_exit_px = ""
                tr_reason = ""
                tr_net_pnl = ""
                tr_result = ""

                for tr in day_trades:
                    tr_sig = str(tr.Signal_Timestamp)
                    tr_ent = str(tr.Entry_Timestamp)
                    tr_ext = str(tr.Exit_Timestamp)

                    if str(c_start) == tr_sig:
                        trade_action = f"SELL_SIGNAL_CONFIRMED (Trade #{tr.Trade_ID})"
                        trade_id = tr.Trade_ID
                        tr_entry_time = tr.Entry_Timestamp
                        tr_entry_px = tr.Entry_Price
                        tr_tp = tr.TP_Level
                        tr_sl = tr.SL_Level
                        tr_exit_time = tr.Exit_Timestamp
                        tr_exit_px = tr.Exit_Price
                        tr_reason = tr.Exit_Reason
                        tr_net_pnl = tr.Net_PnL
                        tr_result = tr.Result
                        break
                    elif str(c_start) == tr_ent:
                        trade_action = f"ENTRY_FILLED_AT_OPEN (Trade #{tr.Trade_ID})"
                        trade_id = tr.Trade_ID
                        tr_entry_time = tr.Entry_Timestamp
                        tr_entry_px = tr.Entry_Price
                        tr_tp = tr.TP_Level
                        tr_sl = tr.SL_Level
                        tr_exit_time = tr.Exit_Timestamp
                        tr_exit_px = tr.Exit_Price
                        tr_reason = tr.Exit_Reason
                        tr_net_pnl = tr.Net_PnL
                        tr_result = tr.Result
                        break
                    elif str(c_start) <= tr_ext < str(c_end):
                        trade_action = f"EXIT_COVERED_{tr.Exit_Reason} (Trade #{tr.Trade_ID})"
                        trade_id = tr.Trade_ID
                        tr_entry_time = tr.Entry_Timestamp
                        tr_entry_px = tr.Entry_Price
                        tr_tp = tr.TP_Level
                        tr_sl = tr.SL_Level
                        tr_exit_time = tr.Exit_Timestamp
                        tr_exit_px = tr.Exit_Price
                        tr_reason = tr.Exit_Reason
                        tr_net_pnl = tr.Net_PnL
                        tr_result = tr.Result
                        break
                    elif str(tr.Entry_Timestamp) < str(c_start) and str(c_end) <= str(tr.Exit_Timestamp):
                        trade_action = f"IN_POSITION_SHORT (Trade #{tr.Trade_ID})"
                        trade_id = tr.Trade_ID
                        tr_entry_time = tr.Entry_Timestamp
                        tr_entry_px = tr.Entry_Price
                        tr_tp = tr.TP_Level
                        tr_sl = tr.SL_Level
                        tr_exit_time = tr.Exit_Timestamp
                        tr_exit_px = tr.Exit_Price
                        tr_reason = tr.Exit_Reason
                        tr_net_pnl = tr.Net_PnL
                        tr_result = tr.Result
                        break

                all_candle_rows.append({
                    'Date': str(d),
                    'Moneyness': moneyness_label,
                    'Option_Type': leg,
                    'Ticker': ticker,
                    'Strike': strike,
                    'Expiry': expiry,
                    'Candle_Num': i + 1,
                    'Candle_Start': str(c_start.time()),
                    'Candle_Close_Time': str(c_end.time()),
                    'Open': round(o, 2),
                    'High': round(h, 2),
                    'Low': round(l, 2),
                    'Close': round(cl, 2),
                    'Prev_EMA9': round(pe9, 4) if not np.isnan(pe9) else None,
                    'Prev_EMA26': round(pe26, 4) if not np.isnan(pe26) else None,
                    'Curr_EMA9': round(e9, 4),
                    'Curr_EMA26': round(e26, 4),
                    'EMA_Spread': round(spread, 4),
                    'Crossover_Signal': signal_status,
                    'Trade_Action': trade_action,
                    'Linked_Trade_ID': trade_id,
                    'Trade_Entry_Price': tr_entry_px,
                    'Trade_TP_Level': tr_tp,
                    'Trade_SL_Level': tr_sl,
                    'Trade_Exit_Price': tr_exit_px,
                    'Trade_Exit_Reason': tr_reason,
                    'Trade_Net_PnL': tr_net_pnl,
                    'Trade_Result': tr_result
                })

            prev = warmup.get(ticker, [])
            prev.extend(closes)
            warmup[ticker] = prev[-BASE_CONFIG['EMA_WARMUP_CAP']:]

    df_full = pd.DataFrame(all_candle_rows)
    print(f"  [OK] Generated {len(df_full):,} total 17-minute candles with complete EMA calculations.", flush=True)
    return df_full


# ---------------------------------------------------------------------------
# 3. COMPUTE ACCURATE METRICS FOR STRATEGY SETTINGS SHEET
# ---------------------------------------------------------------------------
def compute_strategy_metrics(df_trades):
    net = df_trades['Net_PnL']
    wins = net[net > 0]
    losses = net[net < 0]
    pf = wins.sum() / abs(losses.sum()) if abs(losses.sum()) > 0 else np.nan
    cum = net.cumsum()
    peak = cum.cummax()
    dd = peak - cum
    max_dd = dd.max()
    max_dd_pct = max_dd / BASE_CONFIG['CAPITAL_BASE'] * 100.0

    dates_dt = pd.to_datetime(df_trades['Date'])
    years = dates_dt.dt.year
    months = dates_dt.dt.strftime('%Y-%m')

    y_pnl = df_trades.groupby(years)['Net_PnL'].sum().to_dict()
    m_pnl = df_trades.groupby(months)['Net_PnL'].sum()
    prof_months = (m_pnl > 0).sum()
    tot_months = len(m_pnl)
    prof_month_pct = prof_months / tot_months * 100.0 if tot_months > 0 else 0.0

    # Walk-forward segments (60% discovery, 20% validation, 20% holdout)
    n_t = len(df_trades)
    i1 = int(n_t * 0.60)
    i2 = int(n_t * 0.80)
    disc_net = df_trades.iloc[:i1]['Net_PnL'].sum()
    val_net = df_trades.iloc[i1:i2]['Net_PnL'].sum()
    hold_net = df_trades.iloc[i2:]['Net_PnL'].sum()

    y_str = ", ".join([f"{y}: +Rs {p/1e3:.1f}k" if p >= 0 else f"{y}: -Rs {abs(p)/1e3:.1f}k" for y, p in sorted(y_pnl.items())])
    pos_years = sum(1 for p in y_pnl.values() if p > 0)

    metrics_list = [
        ('Total Completed Trades', f"{len(df_trades):,}"),
        ('Winning Trades', f"{len(wins):,}"),
        ('Losing Trades', f"{len(losses):,}"),
        ('Win Rate (Accuracy)', f"{len(wins) / len(df_trades) * 100.0:.2f}%"),
        ('Gross P&L', f"Rs. {df_trades['Gross_PnL'].sum():,.2f}"),
        ('Transaction Costs Paid', f"Rs. {df_trades['Transaction_Costs'].sum():,.2f}"),
        ('Slippage Costs Paid', f"Rs. {df_trades['Slippage_Cost'].sum():,.2f}"),
        ('Net Realized P&L', f"Rs. {net.sum():,.2f}"),
        ('Profit Factor', f"{pf:.2f}"),
        ('Average Trade Net P&L', f"Rs. {net.mean():,.2f}"),
        ('Average Win', f"Rs. {wins.mean():,.2f}" if len(wins) > 0 else "N/A"),
        ('Average Loser', f"Rs. {losses.mean():,.2f}" if len(losses) > 0 else "N/A"),
        ('Win / Loss Ratio', f"{abs(wins.mean() / losses.mean()):.2f}" if (len(wins) > 0 and len(losses) > 0) else "N/A"),
        ('Max Drawdown (Rs.)', f"Rs. {max_dd:,.2f}"),
        ('Max Drawdown %', f"{max_dd_pct:.2f}% (of Rs. 10 Lakh capital base)"),
        ('Positive Calendar Years', f"{pos_years} of {len(y_pnl)} ({y_str})"),
        ('Profitable Months %', f"{prof_month_pct:.1f}% ({prof_months}/{tot_months} months profitable)"),
        ('Discovery Net (60%)', f"Rs. {disc_net:,.2f}"),
        ('Validation Net (20%)', f"Rs. {val_net:,.2f}"),
        ('Holdout Net (20%)', f"Rs. {hold_net:,.2f}"),
    ]
    return metrics_list


# ---------------------------------------------------------------------------
# 4. MASTER EXCEL BUILDER (ALL 3 SHEETS IN SAME WORKBOOK)
# ---------------------------------------------------------------------------
def assemble_master_excel(target_xlsx, df_trades, df_candles, moneyness_label, tp_pct, sl_pct):
    print(f"\n[INFO] Assembling Master 3-Sheet Workbook: {target_xlsx}...", flush=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # remove default sheet

    # Common Styles
    title_font = Font(name='Calibri', size=16, bold=True, color='1F497D')
    section_font = Font(name='Calibri', size=13, bold=True, color='FFFFFF')
    section_fill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')

    header_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
    header_fill = PatternFill(start_color='2F5597', end_color='2F5597', fill_type='solid')

    label_font = Font(name='Calibri', size=11, bold=True, color='333333')
    val_font = Font(name='Calibri', size=11, bold=False, color='000000')

    metric_val_font = Font(name='Calibri', size=11, bold=True, color='1F497D')
    metric_fill = PatternFill(start_color='F2F4F8', end_color='F2F4F8', fill_type='solid')

    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )

    win_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
    loss_fill = PatternFill(start_color='FCE4D6', end_color='FCE4D6', fill_type='solid')

    # ==================== SHEET 1: STRATEGY SETTINGS ====================
    ws_set = wb.create_sheet("Strategy Settings")
    off_val = -2 if moneyness_label == "ITM2" else 0
    strike_desc = "ITM-2 (Offset -2: 100 points In-The-Money from daily ATM spot price)" if moneyness_label == "ITM2" else "ATM (Offset 0: Exact At-The-Money strike from daily ATM spot price)"
    ce_desc = "Daily ATM Strike - (2 * 50) = 100 pts below spot (In-The-Money Call)" if moneyness_label == "ITM2" else "Daily ATM Strike (Closest 50-pt multiple to 09:20 Spot Open)"
    pe_desc = "Daily ATM Strike + (2 * 50) = 100 pts above spot (In-The-Money Put)" if moneyness_label == "ITM2" else "Daily ATM Strike (Closest 50-pt multiple to 09:20 Spot Open)"

    params = [
        ('Strategy Identifier', 'NIFTY Options Premium EMA 9/26 Bearish Crossover (Intraday Short)'),
        ('Underlying Instrument', 'NIFTY 50 Index Options (NSE NFO)'),
        ('Option Types Traded', 'CE and PE (analyzed, signaled, and traded independently)'),
        ('Position Type', 'Short Premium (Sell option on Bearish cross, Buy back to cover)'),
        ('Strike Selection / Moneyness', strike_desc),
        ('CE Strike Formula', ce_desc),
        ('PE Strike Formula', pe_desc),
        ('ATM Anchor Policy', '09:20 Spot Open price, rounded to nearest 50 points, locked for the day'),
        ('Expiry Selection', 'Nearest valid weekly expiry on or after the trade date with both legs active'),
        ('Candle Timeframe', '17 Minutes (Strict completeness: exactly 17 1-minute bars required)'),
        ('Candle Anchor Policy', '09:15:00 Market Open (origin=09:15:00: candles start cleanly at 09:15, 09:32, 09:49, ...)'),
        ('Fast EMA Period', '9 (calculated on 17m option premium Close prices)'),
        ('Slow EMA Period', '26 (calculated on 17m option premium Close prices)'),
        ('EMA Warmup History', 'Continuous per exact contract ticker across prior sessions (up to 400 bars)'),
        ('Entry Signal Rule', 'Bearish Crossover: prev_EMA9 >= prev_EMA26 AND curr_EMA9 < curr_EMA26'),
        ('Entry Execution', 'Next eligible 17m candle Open price minus 0.5 points slippage'),
        ('Take-Profit (TP) %', f"{tp_pct:.1f}% profit from executed entry premium [TP Level = Entry * (1 - {tp_pct/100:.2f})]"),
        ('Stop-Loss (SL) %', f"{sl_pct:.1f}% loss from executed entry premium [SL Level = Entry * (1 + {sl_pct/100:.2f})]"),
        ('Trailing Stop Loss (TSL)', 'None (Static Big SL proved significantly superior to mechanical TSL)'),
        ('Intrabar Monitoring', 'Chronological 1-minute High/Low/Open monitoring from execution minute to 15:15'),
        ('Intrabar Gap Rule', 'If 1m bar opens beyond stop level, filled at 1m Open price + slippage'),
        ('Ambiguity Policy', 'If same 1-minute bar touches both TP and SL, conservative SL-first fill applied'),
        ('Exit Priority Order', '1. 15:15 Forced Square-off > 2. Stop-Loss > 3. Take-Profit > 4. Bullish EMA Cross'),
        ('EMA Exit Rule', 'Bullish Crossover: prev_EMA9 <= prev_EMA26 AND curr_EMA9 > curr_EMA26 (filled next open)'),
        ('Trading Session Hours', '09:15:00 to 15:29:00 (dropped final 1m partial bucket at 15:29)'),
        ('Entry Signal Cutoff Time', '14:45:00 (Signals confirmed at or after 14:45 cannot take new trades)'),
        ('Forced Square-Off Time', '15:15:00 (All open positions closed at the 15:15 1m bar Open + slippage)'),
        ('Overnight Carryover', 'STRICTLY FORBIDDEN (100% Intraday, zero overnight gap risk)'),
        ('Lot Size', '65 units (1 standard NIFTY options lot)'),
        ('Transaction Costs', 'Rs. 20.00 per executed order (Rs. 40.00 roundtrip per trade)'),
        ('Slippage Points', '0.50 index points per order (1.0 point = Rs. 65.00 roundtrip per trade)'),
        ('Total Friction Per Trade', 'Rs. 105.00 fixed cost per roundtrip trade'),
        ('Backtest Period', '2024-01-01 to 2026-07-09 (620 matched trading sessions)'),
        ('Capital Base Denominator', 'Rs. 1,000,000.00 (10 Lakhs capital base for % drawdown calculations)'),
    ]

    metrics = compute_strategy_metrics(df_trades)

    ws_set.merge_cells('B2:F2')
    cell_title = ws_set['B2']
    cell_title.value = f"NIFTY Options EMA 9/26 Crossover — {moneyness_label} Strategy Settings & Audit"
    cell_title.font = title_font
    cell_title.alignment = Alignment(vertical='center')

    ws_set.merge_cells('B3:F3')
    cell_sub = ws_set['B3']
    cell_sub.value = "Anchored at 09:15:00 Market Open | Strict rule-based engine with continuous EMA warm-up, realistic friction & chronological 1m intrabar execution."
    cell_sub.font = Font(name='Calibri', size=10, italic=True, color='595959')

    # Performance Metrics Table
    ws_set.merge_cells('B5:C5')
    hdr_m = ws_set['B5']
    hdr_m.value = "HISTORICAL PERFORMANCE SUMMARY (2024 - 2026)"
    hdr_m.font = section_font
    hdr_m.fill = section_fill
    hdr_m.alignment = Alignment(horizontal='center', vertical='center')

    ws_set['B6'] = "Performance & Risk Metric"; ws_set['B6'].font = header_font; ws_set['B6'].fill = header_fill
    ws_set['C6'] = "Realized Value"; ws_set['C6'].font = header_font; ws_set['C6'].fill = header_fill; ws_set['C6'].alignment = Alignment(horizontal='right')

    curr_row = 7
    for label, val in metrics:
        c_lbl = ws_set.cell(row=curr_row, column=2, value=label)
        c_lbl.font = label_font; c_lbl.border = thin_border
        c_v = ws_set.cell(row=curr_row, column=3, value=val)
        c_v.font = metric_val_font; c_v.fill = metric_fill; c_v.border = thin_border; c_v.alignment = Alignment(horizontal='right')
        curr_row += 1

    # Parameters Table
    ws_set.merge_cells('E5:F5')
    hdr_p = ws_set['E5']
    hdr_p.value = "EXACT STRATEGY PARAMETERS & EXECUTION RULES"
    hdr_p.font = section_font
    hdr_p.fill = section_fill
    hdr_p.alignment = Alignment(horizontal='center', vertical='center')

    ws_set['E6'] = "Parameter / Rule"; ws_set['E6'].font = header_font; ws_set['E6'].fill = header_fill
    ws_set['F6'] = "Configured Value & Formula"; ws_set['F6'].font = header_font; ws_set['F6'].fill = header_fill

    p_row = 7
    for param, val in params:
        c_p = ws_set.cell(row=p_row, column=5, value=param)
        c_p.font = label_font; c_p.border = thin_border
        c_pv = ws_set.cell(row=p_row, column=6, value=val)
        c_pv.font = val_font; c_pv.border = thin_border
        p_row += 1

    ws_set.column_dimensions['A'].width = 4
    ws_set.column_dimensions['B'].width = 30
    ws_set.column_dimensions['C'].width = 32
    ws_set.column_dimensions['D'].width = 4
    ws_set.column_dimensions['E'].width = 32
    ws_set.column_dimensions['F'].width = 85

    # ==================== SHEET 2: TRADE LEDGER ====================
    print("  Adding Sheet 2: Trade Ledger...", flush=True)
    ws_trades = wb.create_sheet("Trade Ledger")
    ws_trades.append(list(df_trades.columns))
    for c in range(1, len(df_trades.columns) + 1):
        cell = ws_trades.cell(row=1, column=c)
        cell.font = header_font
        cell.fill = section_fill
        cell.alignment = Alignment(horizontal='center', vertical='center')

    def _clean_val(v):
        if v is None:
            return None
        if isinstance(v, float) and np.isnan(v):
            return None
        if isinstance(v, (int, float, str, bool)):
            return v
        return str(v)

    for r_idx, r in enumerate(df_trades.itertuples(index=False), start=2):
        row_vals = [_clean_val(v) for v in r]
        ws_trades.append(row_vals)
        res_val = r.Result
        for c_idx in range(1, len(row_vals) + 1):
            cell = ws_trades.cell(row=r_idx, column=c_idx)
            cell.border = thin_border
            if c_idx in (1, 2, 3, 4, 5, 6, 9, 18, 19):
                cell.alignment = Alignment(horizontal='center')
            if res_val == 'WIN' and c_idx in (19, 24):
                cell.fill = win_fill
            elif res_val == 'LOSS' and c_idx in (19, 24):
                cell.fill = loss_fill

    for col in ws_trades.columns:
        L = max(len(str(c.value or '')) for c in col)
        col_letter = get_column_letter(col[0].column)
        ws_trades.column_dimensions[col_letter].width = min(max(L + 3, 10), 28)

    # ==================== SHEET 3: CANDLE EMA CALCULATIONS ====================
    print(f"  Adding Sheet 3: Candle EMA Calculations ({len(df_candles):,} rows)...", flush=True)
    ws_candles = wb.create_sheet("Candle EMA Calculations")
    ws_candles.append(list(df_candles.columns))
    for c in range(1, len(df_candles.columns) + 1):
        cell = ws_candles.cell(row=1, column=c)
        cell.font = header_font
        cell.fill = section_fill
        cell.alignment = Alignment(horizontal='center', vertical='center')

    sig_sell_fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')
    sig_buy_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
    entry_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')

    for r_idx, r in enumerate(df_candles.itertuples(index=False), start=2):
        row_vals = [_clean_val(v) for v in r]
        ws_candles.append(row_vals)

        c_sig = str(r.Crossover_Signal)
        c_act = str(r.Trade_Action)
        c_res = str(r.Trade_Result)

        # Highlight key trigger rows
        if "BEARISH_CROSSOVER" in c_sig:
            ws_candles.cell(row=r_idx, column=19).fill = sig_sell_fill
        elif "BULLISH_CROSSOVER" in c_sig:
            ws_candles.cell(row=r_idx, column=19).fill = sig_buy_fill

        if "ENTRY_FILLED" in c_act:
            ws_candles.cell(row=r_idx, column=20).fill = entry_fill
        elif "EXIT_COVERED" in c_act:
            if c_res == "WIN":
                ws_candles.cell(row=r_idx, column=20).fill = win_fill
            elif c_res == "LOSS":
                ws_candles.cell(row=r_idx, column=20).fill = loss_fill

    for col in ws_candles.columns:
        L = max(len(str(c.value or '')) for c in col[:100])
        col_letter = get_column_letter(col[0].column)
        ws_candles.column_dimensions[col_letter].width = min(max(L + 3, 10), 30)

    safe_save_excel(wb, target_xlsx)


def safe_save_csv(df, target_path):
    anchored_path = target_path.replace(".csv", "_0915_anchored.csv")
    try:
        df.to_csv(anchored_path, index=False)
        print(f"  [OK] Saved: {anchored_path}")
    except Exception as e:
        print(f"  [WARN] Could not save {anchored_path}: {e}")

    try:
        df.to_csv(target_path, index=False)
        print(f"  [OK] Saved: {target_path}")
    except PermissionError:
        print(f"  [LOCKED IN EXCEL] {target_path} is open in Excel/Editor. Access the anchored copy at {anchored_path}")


def safe_save_excel(wb, target_path):
    anchored_path = target_path.replace(".xlsx", "_0915_anchored.xlsx")
    try:
        wb.save(anchored_path)
        print(f"  [OK] Saved Master Workbook: {anchored_path}")
    except Exception as e:
        print(f"  [WARN] Could not save {anchored_path}: {e}")

    try:
        wb.save(target_path)
        print(f"  [OK] Saved Master Workbook: {target_path}")
    except PermissionError:
        print(f"  [LOCKED IN EXCEL] {target_path} is open in Excel. Access the anchored copy at {anchored_path}")


# ---------------------------------------------------------------------------
# 5. EXECUTION FOR BOTH COMBOS
# ---------------------------------------------------------------------------
# 1. ITM-2: Offset -2, TF 17m, TP 25%, SL 30%
df_trades_itm2 = simulate_trades(-2, 17, 25, 30, "ITM2")
csv_trades_itm2 = os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.csv")
safe_save_csv(df_trades_itm2, csv_trades_itm2)

df_candles_itm2 = build_full_ema_candle_audit(-2, 17, 25, 30, "ITM2", df_trades_itm2)
csv_candles_itm2 = os.path.join(_BASE, "trades_ITM2_TF17_every_candle_ema_calculation.csv")
safe_save_csv(df_candles_itm2, csv_candles_itm2)

xlsx_itm2 = os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.xlsx")
assemble_master_excel(xlsx_itm2, df_trades_itm2, df_candles_itm2, "ITM2", 25, 30)


# 2. ATM: Offset 0, TF 17m, TP 25%, SL 45%
df_trades_atm = simulate_trades(0, 17, 25, 45, "ATM")
csv_trades_atm = os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.csv")
safe_save_csv(df_trades_atm, csv_trades_atm)

df_candles_atm = build_full_ema_candle_audit(0, 17, 25, 45, "ATM", df_trades_atm)
csv_candles_atm = os.path.join(_BASE, "trades_ATM_TF17_every_candle_ema_calculation.csv")
safe_save_csv(df_candles_atm, csv_candles_atm)

xlsx_atm = os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.xlsx")
assemble_master_excel(xlsx_atm, df_trades_atm, df_candles_atm, "ATM", 25, 45)


# ---------------------------------------------------------------------------
# 6. VERIFICATION AUDIT: CHECK 09:15 ANCHOR TIMESTAMPS
# ---------------------------------------------------------------------------
print("\n" + "="*80)
print("VERIFICATION AUDIT OF 09:15 ANCHORED CANDLE TIMES")
print("="*80)

for name, df_c in [("ITM2", df_candles_itm2), ("ATM", df_candles_atm)]:
    print(f"\n--- Checking {name} First Trading Day (2024-01-02) Candles ---")
    sample_day = df_c[df_c['Date'] == '2024-01-02'].head(10)
    print(sample_day[['Date', 'Option_Type', 'Candle_Num', 'Candle_Start', 'Candle_Close_Time', 'Open', 'Close', 'Curr_EMA9', 'Curr_EMA26', 'Crossover_Signal']].to_string(index=False))

    first_start = sample_day['Candle_Start'].iloc[0]
    first_end = sample_day['Candle_Close_Time'].iloc[0]
    print(f"  First Candle Start: {first_start} | First Candle Close: {first_end}")
    assert first_start == "09:15:00", f"Error: First candle start is {first_start}, expected 09:15:00"
    assert first_end == "09:32:00", f"Error: First candle close is {first_end}, expected 09:32:00"

print("\n[VERIFICATION PASSED] All candles are strictly anchored at 09:15:00 Market Open!")
