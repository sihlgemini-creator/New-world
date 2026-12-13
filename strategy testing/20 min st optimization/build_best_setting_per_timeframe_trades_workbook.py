#!/usr/bin/env python3
"""
build_best_setting_per_timeframe_trades_workbook.py
---------------------------------------------------
Builds the complete trade-by-trade Excel workbook for the single BEST Supertrend
setting of EACH timeframe (3M to 15M).

For each timeframe's best setting, includes:
1. Original 20M Signal Time
2. Supertrend Confirmation Time
3. NEW Confirmation Time (Spread Execution Time after decay)
4. Initial Spread Open, Decay Target, Entry Spread Price, Minutes to Trigger
5. Raw Exit Time (from '20 min raw signals.xlsx')
6. Raw Exit Signal Direction, Signal Name, Exit Spot Price
7. Entry Spot Price, Trade Duration (Hours)
8. PnL Points & Outcome (WIN / LOSS)

Output:
- fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx
- fvg_best_settings_per_timeframe_executed_trades.csv
"""

import pickle
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

# Ensure local imports work
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from algotest_delta_selector.expiry_utils import get_expiry_date

# Paths
DUCKDB_DIR = SCRIPT_DIR / "duckdb_greeks"
RAW_SIGNALS_FILE = SCRIPT_DIR / "20 min raw signals.xlsx"
TRADES_XLSX = SCRIPT_DIR / "fvg_trades_selected_supertrend_settings_2021_2026.xlsx"
CACHE_FILE = SCRIPT_DIR / "st_cache" / "signals_lookup_cache.pkl"

OUT_XLSX = SCRIPT_DIR / "fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx"
OUT_CSV = SCRIPT_DIR / "fvg_best_settings_per_timeframe_executed_trades.csv"

# The Single Best Setting for Each Timeframe
BEST_PER_TIMEFRAME = [
    {
        'tf': '3M',
        'setting': '3M ATR15 M4.75 W4',
        'decay': 3,
        'window': 75,
        'profile': 'Top Overall (Max Points & Expectancy)'
    },
    {
        'tf': '4M',
        'setting': '4M ATR13 M4.50 W7',
        'decay': 3,
        'window': 75,
        'profile': 'Best 4M Configuration'
    },
    {
        'tf': '5M',
        'setting': '5M ATR5 M4.50 W5',
        'decay': 3,
        'window': 75,
        'profile': 'Best 5M Configuration'
    },
    {
        'tf': '7M',
        'setting': '7M ATR13 M3.50 W5',
        'decay': 3,
        'window': 75,
        'profile': 'Highest Win Rate (51.91%) & High PF (2.49)'
    },
    {
        'tf': '8M',
        'setting': '8M ATR11 M3.00 W3',
        'decay': 2,
        'window': 75,
        'profile': 'Highest Execution Rate (66.56%)'
    },
    {
        'tf': '9M',
        'setting': '9M ATR7 M2.75 W8',
        'decay': 3,
        'window': 75,
        'profile': 'Best 9M Configuration'
    },
    {
        'tf': '10M',
        'setting': '10M ATR9 M2.50 W4',
        'decay': 3,
        'window': 75,
        'profile': 'Top Higher Timeframe (+43,733 pts)'
    },
    {
        'tf': '11M',
        'setting': '11M ATR15 M2.50 W4',
        'decay': 2,
        'window': 60,
        'profile': 'Best 11M (High Activity & 60m Speed)'
    },
    {
        'tf': '13M',
        'setting': '13M ATR20 M2.00 W2',
        'decay': 3,
        'window': 75,
        'profile': 'Best 13M Configuration'
    },
    {
        'tf': '15M',
        'setting': '15M ATR30 M2.25 W5',
        'decay': 3,
        'window': 75,
        'profile': 'Best 15M Configuration (+40,600 pts)'
    }
]

from optimize_spread_decay_and_windows import load_raw_signals, load_all_setting_trades, process_unique_signals_duckdb

def get_or_create_signals_lookup(unique_sigs, raw_sell, raw_buy):
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        print(f"Loading precomputed DuckDB lookup from cache: {CACHE_FILE.name} ...")
        with open(CACHE_FILE, 'rb') as f:
            return pickle.load(f)
    print("No cache found. Running DuckDB signal extraction...")
    signals_lookup = process_unique_signals_duckdb(unique_sigs, raw_sell, raw_buy)
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(signals_lookup, f)
    print(f"Cached lookup to {CACHE_FILE.name}")
    return signals_lookup


def main():
    print("=" * 85)
    print("BUILDING BEST SETTINGS PER TIMEFRAME TRADES WORKBOOK WITH RAW EXITS")
    print("=" * 85)
    
    raw_sell, raw_buy = load_raw_signals()
    setting_sheets, settings_data, unique_sigs = load_all_setting_trades()
    signals_lookup = get_or_create_signals_lookup(unique_sigs, raw_sell, raw_buy)
    
    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # Remove default sheet
    
    # Styles
    font_title = Font(name="Calibri", size=13, bold=True, color="1B365D")
    font_sub = Font(name="Calibri", size=10, italic=True, color="555555")
    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True)
    font_reg = Font(name="Calibri", size=10)
    font_win = Font(name="Calibri", size=10, bold=True, color="006100")
    font_loss = Font(name="Calibri", size=10, bold=True, color="9C0006")
    
    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_green_soft = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fill_red_soft = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
    fill_gold = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    
    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    
    # -------------------------------------------------------------
    # TAB 1: SUMMARY OF BEST SETTING FOR EACH TIMEFRAME
    # -------------------------------------------------------------
    ws_sum = wb.create_sheet(title="Best_Settings_Per_Timeframe")
    ws_sum.views.sheetView[0].showGridLines = True
    
    ws_sum.cell(row=1, column=1, value="BEST SUPERTREND SETTING & SPREAD DECAY CONFIGURATION FOR EACH TIMEFRAME").font = font_title
    ws_sum.cell(row=2, column=1, value="Full-History Evaluated (2021-2026) | Optimized for Max PnL & High Win Rate | Reversal Exits via 20 min raw signals.xlsx").font = font_sub
    
    sum_headers = [
        "Timeframe", "Best Supertrend Setting", "Optimal Decay", "Optimal Window",
        "Total Signals", "Executed Trades", "Execution Rate %", "Avg Trigger Min",
        "Win Trades", "Loss Trades", "Win Rate %", "Total PnL Points", "Avg PnL Points", "Profit Factor", "Strategy Profile"
    ]
    
    h_r = 4
    ws_sum.row_dimensions[h_r].height = 28
    for c_idx, h in enumerate(sum_headers, 1):
        cell = ws_sum.cell(row=h_r, column=c_idx, value=h)
        cell.font = font_head
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
        
    all_executed_trades = []
    
    for r_idx, item in enumerate(BEST_PER_TIMEFRAME, 1):
        s_name = item['setting']
        d = item['decay']
        w = item['window']
        tf = item['tf']
        df_trades = settings_data[s_name]
        
        trig_rows = []
        for _, r in df_trades.iterrows():
            c_str = str(r['Confirmation Time']).strip()
            s_dir = str(r['Signal Direction']).strip().upper()
            sig = signals_lookup.get((c_str, s_dir), {})
            trigs = sig.get('triggers', {})
            t_d = trigs.get(d)
            if t_d and t_d['triggered'] and t_d['minutes'] <= w:
                trig_rows.append({
                    'pnl': sig.get('spot_pnl', 0.0),
                    'mins': t_d['minutes']
                })
                
        n_tot = len(df_trades)
        n_exec = len(trig_rows)
        exec_rate = (n_exec / n_tot * 100) if n_tot > 0 else 0.0
        avg_min = np.mean([x['mins'] for x in trig_rows]) if trig_rows else 0.0
        pnls = [x['pnl'] for x in trig_rows if x['pnl'] is not None]
        wins = sum(1 for p in pnls if p > 0)
        losses = sum(1 for p in pnls if p < 0)
        wr = (wins / len(pnls) * 100) if pnls else 0.0
        tot_p = sum(pnls)
        avg_p = np.mean(pnls) if pnls else 0.0
        gw = sum(p for p in pnls if p > 0)
        gl = abs(sum(p for p in pnls if p < 0))
        pf = (gw / gl) if gl > 0 else 99.0
        
        row_num = h_r + r_idx
        ws_sum.row_dimensions[row_num].height = 22
        is_top = (s_name == '3M ATR15 M4.75 W4')
        z_fill = fill_gold if is_top else (fill_zebra if r_idx % 2 == 1 else PatternFill(fill_type=None))
        
        vals = [
            tf,
            s_name,
            f"{d} Rs",
            f"{w} min",
            n_tot,
            n_exec,
            f"{exec_rate:.2f}%",
            f"{avg_min:.1f}",
            wins,
            losses,
            f"{wr:.2f}%",
            f"{tot_p:+,.1f}",
            f"{avg_p:+.2f}",
            f"{pf:.2f}",
            item['profile']
        ]
        
        for c_idx, v in enumerate(vals, 1):
            cell = ws_sum.cell(row=row_num, column=c_idx, value=v)
            cell.font = font_bold if is_top else font_reg
            cell.border = thin_border
            if z_fill.fill_type:
                cell.fill = z_fill
            cell.alignment = Alignment(horizontal="left" if c_idx in [2, 15] else "center", vertical="center")

    for col in ws_sum.columns:
        col_letter = get_column_letter(col[0].column)
        max_l = max(len(str(c.value or '')) for c in col)
        ws_sum.column_dimensions[col_letter].width = max(max_l + 3, 12)
        
    # -------------------------------------------------------------
    # TABS 2 TO 11: INDIVIDUAL TIMEFRAME BEST SETTING TRADE LOGS
    # -------------------------------------------------------------
    trade_headers = [
        ("Trade_ID", "Trade #", "center"),
        ("Signal_Direction", "Signal Direction (Col D)", "center"),
        ("Original_20M_Start", "20M Signal Start Time", "center"),
        ("Supertrend_Conf_Time", "Supertrend Conf Time (Col E)", "center"),
        ("New_Confirm_Time", "New Confirm Time (Col T)", "center"),
        ("Initial_Spread_S0", "Initial Spread S0", "center"),
        ("Trigger_Target_Price", "Trigger Target (S0-D)", "center"),
        ("Trigger_Time", "Trigger Minute Time", "center"),
        ("Minutes_To_Trigger", "Minutes to Trigger", "center"),
        ("Entry_Spread_Price", "Entry Spread Price", "center"),
        ("Spread_Decay_Captured", "Decay Captured (Rs)", "center"),
        ("Raw_Exit_Time", "Raw Exit Time", "center"),
        ("Exit_Signal_Direction", "Exit Direction", "center"),
        ("Exit_Raw_Signal", "Exit Raw Signal Name", "center"),
        ("Entry_Spot_Price", "Entry Spot Price", "center"),
        ("Raw_Exit_Price", "Raw Exit Spot Price", "center"),
        ("Duration_Hours", "Duration (Hours)", "center"),
        ("PnL_Points", "PnL Points", "center"),
        ("Outcome", "Trade Outcome", "center")
    ]
    
    for item in BEST_PER_TIMEFRAME:
        tf = item['tf']
        s_name = item['setting']
        d = item['decay']
        w = item['window']
        
        sheet_title = f"{tf} {s_name.replace(tf + ' ', '')}"[:31]
        ws_t = wb.create_sheet(title=sheet_title)
        ws_t.views.sheetView[0].showGridLines = True
        
        ws_t.cell(row=1, column=1, value=f"{tf} BEST SETTING: {s_name} (Spread Decay: {d} Rs | Window: {w} min)").font = font_title
        ws_t.cell(row=2, column=1, value=f"New Confirmation Time (Spread Execution) vs 20M Raw Reversal Exit | {item['profile']}").font = font_sub
        
        t_head_r = 4
        ws_t.row_dimensions[t_head_r].height = 26
        for c_idx, (_, h_text, _) in enumerate(trade_headers, 1):
            cell = ws_t.cell(row=t_head_r, column=c_idx, value=h_text)
            cell.font = font_head
            cell.fill = fill_blue
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
            
        df_trades = settings_data[s_name]
        trade_idx = 1
        
        for _, r in df_trades.iterrows():
            c_str = str(r['Confirmation Time']).strip()
            s_dir = str(r['Signal Direction']).strip().upper()
            sig = signals_lookup.get((c_str, s_dir), {})
            trigs = sig.get('triggers', {})
            t_d = trigs.get(d)
            
            if t_d and t_d['triggered'] and t_d['minutes'] <= w:
                s0 = sig.get('initial_spread_open', 0.0)
                exec_p = t_d['exec_price']
                decay_cap = round(s0 - exec_p, 2) if (s0 and exec_p is not None) else d
                pnl = sig.get('spot_pnl', 0.0)
                outcome = "WIN" if (pnl is not None and pnl > 0) else ("LOSS" if (pnl is not None and pnl < 0) else "BE")
                
                conf_dt = r['Confirmation_DT']
                exit_dt = sig.get('exit_dt')
                dur_h = round((exit_dt - conf_dt).total_seconds() / 3600.0, 1) if (exit_dt and conf_dt) else "-"
                
                t_row_num = t_head_r + trade_idx
                ws_t.row_dimensions[t_row_num].height = 19
                
                vals = [
                    trade_idx,
                    s_dir,
                    str(r['20M Signal Start Time']),
                    c_str,
                    str(t_d['exec_ts']),  # New confirmation / execution time
                    f"{s0:.2f}" if s0 else "-",
                    f"{(s0 - d):.2f}" if s0 else "-",
                    str(t_d['trig_ts']),
                    f"{t_d['minutes']:.1f}",
                    f"{exec_p:.2f}" if exec_p is not None else "-",
                    f"{decay_cap:+.2f}",
                    str(exit_dt) if exit_dt else "-",
                    "SELL" if s_dir == "BUY" else "BUY",
                    str(sig.get('exit_sig', 'Reversal')),
                    f"{float(r['Confirmation Spot Close']):.2f}" if pd.notnull(r['Confirmation Spot Close']) else "-",
                    f"{sig.get('exit_spot', 0.0):.2f}" if sig.get('exit_spot') else "-",
                    dur_h,
                    f"{pnl:+,.1f}" if pnl is not None else "-",
                    outcome
                ]
                
                is_win = (outcome == "WIN")
                is_loss = (outcome == "LOSS")
                
                for c_idx, v in enumerate(vals, 1):
                    cell = ws_t.cell(row=t_row_num, column=c_idx, value=v)
                    cell.border = thin_border
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    if c_idx == 18:  # PnL Points
                        cell.font = font_win if is_win else (font_loss if is_loss else font_reg)
                        cell.fill = fill_green_soft if is_win else (fill_red_soft if is_loss else PatternFill(fill_type=None))
                    elif c_idx == 19:  # Outcome
                        cell.font = font_win if is_win else (font_loss if is_loss else font_reg)
                    else:
                        cell.font = font_reg
                        if trade_idx % 2 == 1:
                            cell.fill = fill_zebra
                            
                # Also save to flat CSV records
                all_executed_trades.append({
                    'Timeframe': tf,
                    'Setting': s_name,
                    'Trade_ID': trade_idx,
                    'Signal_Direction': s_dir,
                    '20M_Signal_Start_Time': r['20M Signal Start Time'],
                    'Supertrend_Confirmation_Time': c_str,
                    'New_Confirmation_Time': t_d['exec_ts'],
                    'Initial_Spread_Open': s0,
                    'Trigger_Target_Price': s0 - d if s0 else None,
                    'Trigger_Time': t_d['trig_ts'],
                    'Minutes_To_Trigger': t_d['minutes'],
                    'Entry_Spread_Price': exec_p,
                    'Spread_Decay_Captured': decay_cap,
                    'Raw_Exit_Time': exit_dt,
                    'Exit_Signal_Direction': "SELL" if s_dir == "BUY" else "BUY",
                    'Exit_Raw_Signal_Name': sig.get('exit_sig'),
                    'Entry_Spot_Price': r['Confirmation Spot Close'],
                    'Raw_Exit_Spot_Price': sig.get('exit_spot'),
                    'Duration_Hours': dur_h,
                    'PnL_Points': pnl,
                    'Outcome': outcome
                })
                
                trade_idx += 1
                
        for col in ws_t.columns:
            col_letter = get_column_letter(col[0].column)
            max_l = max(len(str(c.value or '')) for c in col)
            ws_t.column_dimensions[col_letter].width = max(max_l + 3, 12)
            
    # Save Workbook and CSV
    wb.save(OUT_XLSX)
    print(f"\nSaved Best Settings Workbook: {OUT_XLSX.name}")
    
    df_all_exec = pd.DataFrame(all_executed_trades)
    df_all_exec.to_csv(OUT_CSV, index=False)
    print(f"Saved Flat CSV of all executed trades: {OUT_CSV.name} ({len(df_all_exec):,} total trades)")
    print("\nALL TASKS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
