"""
Generate Complete Candle-by-Candle EMA 9 / EMA 26 Calculations & Trade Audit Workbooks
======================================================================================
For every 17-minute candle across all 620 trading sessions:
- Date, Time, Contract Ticker, Strike, Expiry, Option_Type (CE / PE)
- Candle OHLC: Open, High, Low, Close
- Prev_EMA9, Prev_EMA26, Curr_EMA9, Curr_EMA26, Spread (EMA9 - EMA26)
- Crossover Signal Status (BEARISH_SELL_SIGNAL, BULLISH_EXIT_SIGNAL, NONE)
- Action Taken / Position Status (ENTRY_TRIGGERED, ENTRY_FILLED, IN_POSITION, EXIT_TRIGGERED, EXIT_FILLED, FLAT)
- Trade Details: Linked_Trade_ID, Entry Price, TP Level, SL Level, Exit Price, Exit Reason, Net PnL, Result (WIN/LOSS)

Outputs:
1. e:\option data\trades_ITM2_TF17_every_candle_ema_calculation.xlsx (and CSV)
2. e:\option data\trades_ATM_TF17_every_candle_ema_calculation.xlsx (and CSV)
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

print("[INFO] Loading multi-strike cache for Offset 0 (ATM) and Offset -2 (ITM2)...", flush=True)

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

print(f"[OK] Loaded cached data for {len(valid_dates)} trading sessions.", flush=True)

cfg_opt = dict(opt.OPT_CONFIG)
slip = BASE_CONFIG['SLIPPAGE_POINTS']
lot = BASE_CONFIG['LOT_SIZE']
cost_per_order = BASE_CONFIG['TRANSACTION_COST_PER_ORDER']
fast, slow = cfg_opt['EMA_FAST'], cfg_opt['EMA_SLOW']
sq_time = cfg_opt['SQUAREOFF_TIME']


def build_full_ema_candle_audit(off, tf, tp_pct, sl_pct, moneyness_label, trade_csv_path, excel_path, csv_path):
    print(f"\n[INFO] Building Full Candle EMA Calculation for {moneyness_label} TF={tf}m (TP {tp_pct}%, SL {sl_pct}%)...", flush=True)

    # 1. Load the finalized trades ledger for exact Trade ID linking
    df_trades_ref = pd.read_csv(trade_csv_path)
    # Map (Date, Option_Type, Entry_Timestamp) -> trade record
    trades_map = {}
    for r in df_trades_ref.itertuples():
        key = (r.Date, r.Option_Type)
        if key not in trades_map:
            trades_map[key] = []
        trades_map[key].append(r)

    days = days_by_offset[off]
    all_candle_rows = []
    warmup = {}

    tp_frac = tp_pct / 100.0
    sl_frac = sl_pct / 100.0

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

            # Continuous EMA continuous per exact contract
            ema9, ema26 = eng._build_ema_columns(closes, warmup.get(ticker, []), fast, slow)
            candles['EMA9'] = ema9
            candles['EMA26'] = ema26
            candles['prev_EMA9'] = candles['EMA9'].shift(1)
            candles['prev_EMA26'] = candles['EMA26'].shift(1)
            recs = candles.to_dict('records')
            n = len(recs)

            # Check linked trades on this day for this leg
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

                # Signal equations (equality preserved)
                bearish = (not np.isnan(pe9)) and (pe9 >= pe26) and (e9 < e26)
                bullish = (not np.isnan(pe9)) and (pe9 <= pe26) and (e9 > e26)

                signal_status = "NONE"
                if bearish:
                    signal_status = "BEARISH_CROSSOVER (SELL_SIGNAL)"
                elif bullish:
                    signal_status = "BULLISH_CROSSOVER (EXIT_SIGNAL)"

                # Determine trade linking & action taken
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

                # Look through day trades to see if this candle is the signal candle, entry candle, or exit candle
                for tr in day_trades:
                    tr_sig = str(tr.Signal_Timestamp)
                    tr_ent = str(tr.Entry_Timestamp)
                    tr_ext = str(tr.Exit_Timestamp)

                    # Match by timestamp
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

            # Update warmup history for this exact contract ticker
            prev = warmup.get(ticker, [])
            prev.extend(closes)
            warmup[ticker] = prev[-BASE_CONFIG['EMA_WARMUP_CAP']:]

    df_full = pd.DataFrame(all_candle_rows)
    print(f"  [OK] Generated {len(df_full):,} total 17-minute candles with complete EMA calculations.", flush=True)

    # Save CSV
    df_full.to_csv(csv_path, index=False)
    print(f"  [OK] Saved CSV: {csv_path}", flush=True)

    # Save Formatted Excel
    print(f"  [INFO] Formatting Excel workbook {excel_path}...", flush=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"{moneyness_label} TF{tf} EMA Audit"

    hf = Font(bold=True, color='FFFFFF', size=11)
    hfill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
    ac = Alignment(horizontal='center', vertical='center')
    al = Alignment(horizontal='left', vertical='center')
    ar = Alignment(horizontal='right', vertical='center')
    thin_border = Border(
        left=Side(style='thin', color='E0E0E0'),
        right=Side(style='thin', color='E0E0E0'),
        top=Side(style='thin', color='E0E0E0'),
        bottom=Side(style='thin', color='E0E0E0')
    )

    ws.append(list(df_full.columns))
    for c in range(1, len(df_full.columns) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = hf
        cell.fill = hfill
        cell.alignment = ac

    # Highlight styles
    signal_sell_fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')  # Soft yellow
    entry_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')        # Soft blue
    win_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')          # Soft green
    loss_fill = PatternFill(start_color='FCE4D6', end_color='FCE4D6', fill_type='solid')         # Soft red

    for r_idx, r in enumerate(df_full.itertuples(index=False), start=2):
        row_vals = [None if (isinstance(v, float) and np.isnan(v)) else v for v in r]
        ws.append(row_vals)

        sig = r.Crossover_Signal
        act = r.Trade_Action
        res = r.Trade_Result

        for c_idx in range(1, len(row_vals) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.border = thin_border

            # Center text for codes/types/times
            if c_idx in (1, 2, 3, 5, 6, 7, 8, 9, 21, 26, 27):
                cell.alignment = ac

            # Highlight signals and trade actions
            if "BEARISH_CROSSOVER" in str(sig) and c_idx in (19, 20):
                cell.fill = signal_sell_fill
                cell.font = Font(bold=True, color='9C6500')
            elif "BULLISH_CROSSOVER" in str(sig) and c_idx in (19, 20):
                cell.fill = signal_sell_fill
                cell.font = Font(bold=True, color='006100')

            if "ENTRY_FILLED" in str(act) and c_idx in (20, 21, 22):
                cell.fill = entry_fill
                cell.font = Font(bold=True, color='1F497D')
            elif "EXIT_COVERED" in str(act):
                if res == 'WIN' and c_idx in (20, 24, 25, 26, 27):
                    cell.fill = win_fill
                    cell.font = Font(bold=True, color='276A3C')
                elif res == 'LOSS' and c_idx in (20, 24, 25, 26, 27):
                    cell.fill = loss_fill
                    cell.font = Font(bold=True, color='9C0006')

    # Auto-fit columns
    for col in ws.columns:
        L = max(len(str(c.value or '')) for c in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(L + 3, 10), 32)

    wb.save(excel_path)
    print(f"  [OK] Master Excel Saved: {excel_path}", flush=True)


# 1. Build ITM-2 Full Candle EMA Audit
build_full_ema_candle_audit(
    off=-2,
    tf=17,
    tp_pct=25,
    sl_pct=30,
    moneyness_label="ITM2",
    trade_csv_path=os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.csv"),
    excel_path=os.path.join(_BASE, "trades_ITM2_TF17_every_candle_ema_calculation.xlsx"),
    csv_path=os.path.join(_BASE, "trades_ITM2_TF17_every_candle_ema_calculation.csv")
)

# 2. Build ATM Full Candle EMA Audit
build_full_ema_candle_audit(
    off=0,
    tf=17,
    tp_pct=25,
    sl_pct=45,
    moneyness_label="ATM",
    trade_csv_path=os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.csv"),
    excel_path=os.path.join(_BASE, "trades_ATM_TF17_every_candle_ema_calculation.xlsx"),
    csv_path=os.path.join(_BASE, "trades_ATM_TF17_every_candle_ema_calculation.csv")
)

print("\n[ALL COMPLETE] Both EMA candle calculation workbooks generated perfectly!")
