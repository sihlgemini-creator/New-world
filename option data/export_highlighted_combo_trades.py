"""
Export Detailed Trade Ledgers for the Two User-Highlighted Combos:
1. ATM (Offset 0): Timeframe 17m, TP 25%, SL 45% (Net PnL ₹90,976.55, Win Rate 58.61%)
2. ITM-2 (Offset -2): Timeframe 17m, TP 25%, SL 30% (Net PnL ₹150,260.33, Win Rate 52.71%)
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

print("[INFO] Loading cached strike data for Offset 0 and Offset -2...", flush=True)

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

print("[OK] Cached 1-minute data loaded.", flush=True)

cfg_opt = dict(opt.OPT_CONFIG)
slip = BASE_CONFIG['SLIPPAGE_POINTS']
lot = BASE_CONFIG['LOT_SIZE']
cost_per_order = BASE_CONFIG['TRANSACTION_COST_PER_ORDER']
REASONS = {opt._R_TP: 'TP', opt._R_SL: 'SL', opt._R_EMA: 'EMA_CROSSOVER', opt._R_SQ: 'FORCED_SQUARE_OFF'}


def build_detailed_trade_ledger(off, tf, tp_pct, sl_pct, moneyness_name):
    print(f"\n[INFO] Simulating {moneyness_name} TF={tf}m TP={tp_pct}% SL={sl_pct}%...", flush=True)
    days = days_by_offset[off]
    entries = opt.prep_timeframe(days, tf, cfg_opt)
    N = len(entries)
    print(f"  Prepared {N} total entry opportunities.", flush=True)

    # Precompute exit for this exact TP & SL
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

        # EMA exit
        ema_loc, ema_price = -1, np.nan
        day_base = pd.Timestamp(e['Date']) + timedelta(hours=9, minutes=15)
        for j in sorted(e['cross_exits']):
            t_open, px = e['cross_exits'][j]
            if t_open > e['Entry_Time']:
                ema_loc = int((t_open - day_base).total_seconds() // 60) - m0
                ema_price = px
                break

        # Check chronological 1m bars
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

    # Simulate position state machine independently per leg (CE / PE)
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

    # Sort combined trades chronologically by exit time
    trades_list.sort(key=lambda x: x['_sort_key'])
    cum_net = 0.0
    for i, t in enumerate(trades_list):
        cum_net += t['Net_PnL']
        t['Trade_ID'] = i + 1
        t['Cum_Net_PnL'] = round(cum_net, 2)
        del t['_sort_key']

    df_trades = pd.DataFrame(trades_list)
    # Reorder columns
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
    print(f"  [VERIFICATION] Total Trades: {len(df_trades)} | Wins: {wins} | Win Rate: {wr:.2f}% | Net PnL: Rs {total_net:,.2f}")
    return df_trades


# Generate both trade ledgers
df_atm = build_detailed_trade_ledger(0, 17, 25, 45, "ATM")
df_itm2 = build_detailed_trade_ledger(-2, 17, 25, 30, "ITM2")

# Save dedicated CSV files
csv_atm = os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.csv")
csv_itm2 = os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.csv")
for p, df in [(csv_atm, df_atm), (csv_itm2, df_itm2)]:
    try:
        df.to_csv(p, index=False)
        print(f"[OK] Saved {p}")
    except PermissionError:
        alt_p = p.replace(".csv", "_0915_anchored.csv")
        df.to_csv(alt_p, index=False)
        print(f"[LOCKED] {p} is currently open in Excel. Saved to {alt_p}")


# Save dedicated Excel files
def save_pretty_excel(df, path, sheet_name="Trade Ledger"):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name

    hf = Font(bold=True, color='FFFFFF', size=11)
    hfill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
    ac = Alignment(horizontal='center', vertical='center')
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )

    ws.append(list(df.columns))
    for c in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = hf
        cell.fill = hfill
        cell.alignment = ac

    win_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid') # soft green
    loss_fill = PatternFill(start_color='FCE4D6', end_color='FCE4D6', fill_type='solid') # soft red

    for r_idx, r in enumerate(df.itertuples(index=False), start=2):
        row_vals = [None if (isinstance(v, float) and np.isnan(v)) else v for v in r]
        ws.append(row_vals)
        res_val = r.Result
        for c_idx in range(1, len(row_vals) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.border = thin_border
            if c_idx in (1, 2, 3, 4, 5, 6, 9, 18, 19):
                cell.alignment = Alignment(horizontal='center')
            if res_val == 'WIN' and c_idx in (19, 24):
                cell.fill = win_fill
            elif res_val == 'LOSS' and c_idx in (19, 24):
                cell.fill = loss_fill

    for col in ws.columns:
        L = max(len(str(c.value or '')) for c in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(L + 3, 10), 28)

    wb.save(path)
    print(f"[OK] Saved {path}")

xlsx_atm = os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.xlsx")
xlsx_itm2 = os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.xlsx")
save_pretty_excel(df_atm, xlsx_atm, "ATM TF17 TP25 SL45")
save_pretty_excel(df_itm2, xlsx_itm2, "ITM2 TF17 TP25 SL30")


# Generate a Comprehensive Side-by-Side Comparison Excel Workbook
def build_comparison_workbook(df1, name1, df2, name2, out_path):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    hf = Font(bold=True, color='FFFFFF', size=11)
    hfill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
    ac = Alignment(horizontal='center', vertical='center')
    al = Alignment(horizontal='left', vertical='center')

    # Sheet 1: Executive Comparison
    ws_comp = wb.create_sheet("Executive Comparison")
    ws_comp.append(["Metric", name1, name2, "Difference / Winner"])
    for c in range(1, 5):
        ws_comp.cell(row=1, column=c).font = hf
        ws_comp.cell(row=1, column=c).fill = hfill
        ws_comp.cell(row=1, column=c).alignment = ac

    def calc_stats(df):
        net = df['Net_PnL']
        wins = net[net > 0]
        losses = net[net < 0]
        pf = wins.sum() / abs(losses.sum()) if abs(losses.sum()) > 0 else np.nan
        cum = net.cumsum()
        peak = cum.cummax()
        dd = peak - cum
        max_dd = dd.max()
        max_dd_pct = max_dd / BASE_CONFIG['CAPITAL_BASE'] * 100.0

        daily = df.groupby('Date')['Net_PnL'].sum()
        sharpe = (daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0

        return {
            'Trades': len(df),
            'Wins': len(wins),
            'Losses': len(losses),
            'Win Rate %': round(len(wins) / len(df) * 100.0, 2),
            'Gross PnL (Rs.)': round(df['Gross_PnL'].sum(), 2),
            'Total Costs (Rs.)': round(df['Transaction_Costs'].sum(), 2),
            'Slippage Cost (Rs.)': round(df['Slippage_Cost'].sum(), 2),
            'Net PnL (Rs.)': round(net.sum(), 2),
            'Profit Factor': round(pf, 2),
            'Avg Trade PnL (Rs.)': round(net.mean(), 2),
            'Avg Win (Rs.)': round(wins.mean(), 2),
            'Avg Loss (Rs.)': round(losses.mean(), 2),
            'Win/Loss Ratio': round(abs(wins.mean() / losses.mean()), 2),
            'Max Drawdown (Rs.)': round(max_dd, 2),
            'Max DD %': round(max_dd_pct, 2),
            'Annualized Sharpe': round(sharpe, 2),
            'Avg Holding Min': round(df['Holding_Minutes'].mean(), 1),
            'Median Holding Min': round(df['Holding_Minutes'].median(), 1),
            'TP Exits': int((df['Exit_Reason'] == 'TP').sum()),
            'SL Exits': int((df['Exit_Reason'] == 'SL').sum()),
            'EMA Exits': int((df['Exit_Reason'] == 'EMA_CROSSOVER').sum()),
            'SquareOff Exits': int((df['Exit_Reason'] == 'FORCED_SQUARE_OFF').sum()),
        }

    s1 = calc_stats(df1)
    s2 = calc_stats(df2)

    for k in s1:
        v1 = s1[k]
        v2 = s2[k]
        diff_str = ""
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            if k == 'Net PnL (Rs.)':
                diff_str = f"+Rs {v2 - v1:,.2f} (ITM2 +{((v2-v1)/v1)*100:.1f}%)"
            elif k == 'Win Rate %':
                diff_str = f"{v1:.2f}% (ATM higher by +{v1-v2:.2f}%)"
            elif k == 'Max DD %':
                diff_str = f"ATM lower DD ({v1:.2f}% vs {v2:.2f}%)"
        ws_comp.append([k, v1, v2, diff_str])

    # Sheet 2: Yearly Breakdown
    ws_yr = wb.create_sheet("Yearly Breakdown")
    ws_yr.append(["Year", f"{name1} Net PnL", f"{name1} Trades", f"{name1} Win Rate",
                  f"{name2} Net PnL", f"{name2} Trades", f"{name2} Win Rate", "Outperformance"])
    for c in range(1, 9):
        ws_yr.cell(row=1, column=c).font = hf
        ws_yr.cell(row=1, column=c).fill = hfill
        ws_yr.cell(row=1, column=c).alignment = ac

    df1['Year'] = pd.to_datetime(df1['Date']).dt.year
    df2['Year'] = pd.to_datetime(df2['Date']).dt.year
    years = sorted(set(df1['Year'].unique()) | set(df2['Year'].unique()))

    for y in years:
        sub1 = df1[df1['Year'] == y]
        sub2 = df2[df2['Year'] == y]
        net1 = sub1['Net_PnL'].sum() if not sub1.empty else 0.0
        net2 = sub2['Net_PnL'].sum() if not sub2.empty else 0.0
        wr1 = len(sub1[sub1['Net_PnL'] > 0]) / len(sub1) * 100 if len(sub1) else 0.0
        wr2 = len(sub2[sub2['Net_PnL'] > 0]) / len(sub2) * 100 if len(sub2) else 0.0
        ws_yr.append([y, round(net1, 2), len(sub1), f"{wr1:.1f}%",
                      round(net2, 2), len(sub2), f"{wr2:.1f}%",
                      f"ITM2 +Rs {net2 - net1:,.2f}"])

    # Sheet 3: Monthly Breakdown
    ws_mo = wb.create_sheet("Monthly Breakdown")
    ws_mo.append(["Month", f"{name1} Net PnL", f"{name2} Net PnL", "Difference"])
    for c in range(1, 5):
        ws_mo.cell(row=1, column=c).font = hf
        ws_mo.cell(row=1, column=c).fill = hfill
        ws_mo.cell(row=1, column=c).alignment = ac

    df1['Month'] = pd.to_datetime(df1['Date']).dt.strftime('%Y-%m')
    df2['Month'] = pd.to_datetime(df2['Date']).dt.strftime('%Y-%m')
    months = sorted(set(df1['Month'].unique()) | set(df2['Month'].unique()))

    for m in months:
        m1 = df1[df1['Month'] == m]['Net_PnL'].sum()
        m2 = df2[df2['Month'] == m]['Net_PnL'].sum()
        ws_mo.append([m, round(m1, 2), round(m2, 2), round(m2 - m1, 2)])

    # Append the raw ledgers as well
    def append_ledger(ws_target, df_src):
        ws_target.append(list(df_src.columns))
        for c in range(1, len(df_src.columns) + 1):
            cell = ws_target.cell(row=1, column=c)
            cell.font = hf; cell.fill = hfill; cell.alignment = ac
        for r in df_src.itertuples(index=False):
            ws_target.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r])

    ws_l1 = wb.create_sheet(f"Ledger {name1}")
    append_ledger(ws_l1, df1.drop(columns=['Year', 'Month'], errors='ignore'))
    ws_l2 = wb.create_sheet(f"Ledger {name2}")
    append_ledger(ws_l2, df2.drop(columns=['Year', 'Month'], errors='ignore'))

    for ws in wb.worksheets:
        for col in ws.columns:
            L = max(len(str(c.value or '')) for c in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max(L + 3, 10), 28)

    wb.save(out_path)
    print(f"[OK] Master Comparison Workbook saved to {out_path}")

comp_xlsx = os.path.join(_BASE, "highlighted_combos_comparison.xlsx")
build_comparison_workbook(df_atm, "ATM TF17 TP25 SL45", df_itm2, "ITM2 TF17 TP25 SL30", comp_xlsx)

print("\n[COMPLETE] All trade files generated successfully!")
