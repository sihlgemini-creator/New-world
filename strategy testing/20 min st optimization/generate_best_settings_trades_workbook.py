#!/usr/bin/env python3
"""
generate_best_settings_trades_workbook.py
-----------------------------------------
Extracts and builds the exact executed trade logs for the top recommended
Supertrend + Spread Decay configurations:
1. 3M ATR 15 Mult 4.75 Wait 4 (3 Rs Decay, 60 Min Window) - Top Overall
2. 3M ATR 15 Mult 4.75 Wait 4 (3 Rs Decay, 75 Min Window) - Max Points
3. 10M ATR 9 Mult 2.50 Wait 4 (3 Rs Decay, 60 Min Window) - Top 10M Setting
4. 7M ATR 13 Mult 3.50 Wait 5 (3 Rs Decay, 60 Min Window) - Top Win Rate (52.1%)

Output:
fvg_best_settings_executed_trades_2021_2026.xlsx
"""

import sys
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import numpy as np
from pathlib import Path

# Load existing signals lookup or re-extract from our optimization cache
WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
TRADES_XLSX = WORKSPACE_DIR / "fvg_trades_selected_supertrend_settings_2021_2026.xlsx"
RAW_SIGNALS_FILE = WORKSPACE_DIR / "20 min raw signals.xlsx"
OUT_XLSX = WORKSPACE_DIR / "fvg_best_settings_executed_trades_2021_2026.xlsx"

# Re-run or pull precomputed signals lookup
from optimize_spread_decay_and_windows import load_raw_signals, load_all_setting_trades, process_unique_signals_duckdb

def main():
    print("=" * 80)
    print("GENERATING RECOMMENDED SETTINGS EXECUTED TRADES WORKBOOK")
    print("=" * 80)
    
    raw_sell, raw_buy = load_raw_signals()
    setting_sheets, settings_data, unique_sigs = load_all_setting_trades()
    signals_lookup = process_unique_signals_duckdb(unique_sigs, raw_sell, raw_buy)
    
    TARGET_CONFIGS = [
        {
            'sheet_title': '3M ATR15 M4.75 W4 (3Rs 60m)',
            'setting_name': '3M ATR15 M4.75 W4',
            'decay_target': 3,
            'wait_window': 60,
            'desc': 'Top Overall Recommendation: Highest Expectancy (+45.3 pts/trade), 51.55% WR, PF 2.51'
        },
        {
            'sheet_title': '3M ATR15 M4.75 W4 (3Rs 75m)',
            'setting_name': '3M ATR15 M4.75 W4',
            'decay_target': 3,
            'wait_window': 75,
            'desc': 'Maximum Total Profit (+45,940 pts), 51.11% WR, PF 2.45'
        },
        {
            'sheet_title': '10M ATR9 M2.50 W4 (3Rs 60m)',
            'setting_name': '10M ATR9 M2.50 W4',
            'decay_target': 3,
            'wait_window': 60,
            'desc': 'Top Higher-Timeframe Setting: +42,327 pts, 51.02% WR, PF 2.42'
        },
        {
            'sheet_title': '7M ATR13 M3.50 W5 (3Rs 60m)',
            'setting_name': '7M ATR13 M3.50 W5',
            'decay_target': 3,
            'wait_window': 60,
            'desc': 'Highest Win Rate Setting: 52.08% Win Rate, +41,360 pts, PF 2.52'
        }
    ]
    
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    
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
    
    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    
    # -------------------------------------------------------------
    # TAB 1: EXECUTIVE RECOMMENDATION SUMMARY
    # -------------------------------------------------------------
    ws_rec = wb.create_sheet(title="Recommendation_Summary")
    ws_rec.views.sheetView[0].showGridLines = True
    
    ws_rec.cell(row=1, column=1, value="RECOMMENDED SUPERTREND + SPREAD DECAY CONFIGURATIONS").font = font_title
    ws_rec.cell(row=2, column=1, value="Full-History Validated (2021-2026) | 0.35 & 0.15 Delta Credit Spreads | 20M Reversal Raw Signal Exits").font = font_sub
    
    rec_headers = [
        "Rank", "Strategy Profile", "Supertrend Setting", "Spread Decay", "Wait Window",
        "Total Signals", "Executed Trades", "Execution Rate %", "Avg Trigger Min",
        "Win Trades", "Loss Trades", "Win Rate %", "Total PnL Points", "Avg PnL Points", "Profit Factor"
    ]
    
    h_r = 4
    ws_rec.row_dimensions[h_r].height = 28
    for c_idx, h in enumerate(rec_headers, 1):
        cell = ws_rec.cell(row=h_r, column=c_idx, value=h)
        cell.font = font_head
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
        
    for r_idx, cfg in enumerate(TARGET_CONFIGS, 1):
        s_name = cfg['setting_name']
        d = cfg['decay_target']
        w = cfg['wait_window']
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
        ws_rec.row_dimensions[row_num].height = 22
        vals = [
            r_idx,
            cfg['desc'].split(':')[0],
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
            f"{pf:.2f}"
        ]
        
        for c_idx, v in enumerate(vals, 1):
            cell = ws_rec.cell(row=row_num, column=c_idx, value=v)
            cell.font = font_bold if r_idx == 1 else font_reg
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="left" if c_idx in [2, 3] else "center", vertical="center")
            if r_idx == 1:
                cell.fill = fill_green_soft
                
    for col in ws_rec.columns:
        col_letter = get_column_letter(col[0].column)
        max_l = max(len(str(c.value or '')) for c in col)
        ws_rec.column_dimensions[col_letter].width = max(max_l + 3, 12)
        
    # -------------------------------------------------------------
    # TABS 2 TO 5: DEDICATED EXECUTED TRADE LOGS
    # -------------------------------------------------------------
    trade_cols = [
        ("Trade_Num", "Trade #", "center"),
        ("Signal_Direction", "Direction", "center"),
        ("Confirmation_Time", "Confirmation Time", "center"),
        ("Initial_Spread_Open", "Initial Spread S0", "center"),
        ("Target_Price", "Trigger Target (S0-D)", "center"),
        ("Trigger_Time", "Trigger Time", "center"),
        ("Minutes_To_Trigger", "Trigger Mins", "center"),
        ("Execution_Time", "Entry Execution Time", "center"),
        ("Execution_Spread", "Entry Spread Price", "center"),
        ("Raw_Exit_Time", "Raw Exit Time", "center"),
        ("Raw_Exit_Signal", "Exit Signal Name", "center"),
        ("Confirmation_Spot", "Entry Spot", "center"),
        ("Raw_Exit_Spot", "Exit Spot", "center"),
        ("Spot_PnL_Points", "PnL Points", "center"),
        ("Outcome", "Outcome", "center")
    ]
    
    for cfg in TARGET_CONFIGS:
        sheet_title = cfg['sheet_title'][:31]
        ws_t = wb.create_sheet(title=sheet_title)
        ws_t.views.sheetView[0].showGridLines = True
        
        ws_t.cell(row=1, column=1, value=f"EXECUTED TRADES — {cfg['setting_name']} ({cfg['decay_target']} Rs Decay @ {cfg['wait_window']}m Window)").font = font_title
        ws_t.cell(row=2, column=1, value=f"{cfg['desc']} | Only Executed/Triggered Trades Included").font = font_sub
        
        t_head_r = 4
        ws_t.row_dimensions[t_head_r].height = 26
        for c_idx, (_, h_text, _) in enumerate(trade_cols, 1):
            cell = ws_t.cell(row=t_head_r, column=c_idx, value=h_text)
            cell.font = font_head
            cell.fill = fill_blue
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
            
        df_trades = settings_data[cfg['setting_name']]
        d = cfg['decay_target']
        w = cfg['wait_window']
        
        exec_trade_idx = 1
        for _, r in df_trades.iterrows():
            c_str = str(r['Confirmation Time']).strip()
            s_dir = str(r['Signal Direction']).strip().upper()
            sig = signals_lookup.get((c_str, s_dir), {})
            trigs = sig.get('triggers', {})
            t_d = trigs.get(d)
            
            if t_d and t_d['triggered'] and t_d['minutes'] <= w:
                s0 = sig.get('initial_spread_open', 0.0)
                pnl = sig.get('spot_pnl', 0.0)
                outcome = "WIN" if (pnl is not None and pnl > 0) else ("LOSS" if (pnl is not None and pnl < 0) else "BE")
                
                t_row_num = t_head_r + exec_trade_idx
                ws_t.row_dimensions[t_row_num].height = 19
                
                vals = [
                    exec_trade_idx,
                    s_dir,
                    c_str,
                    f"{s0:.2f}" if s0 else "-",
                    f"{(s0 - d):.2f}" if s0 else "-",
                    str(t_d['trig_ts']),
                    f"{t_d['minutes']:.1f}",
                    str(t_d['exec_ts']),
                    f"{t_d['exec_price']:.2f}" if t_d['exec_price'] is not None else "-",
                    str(sig.get('exit_dt', '-')),
                    str(sig.get('exit_sig', 'Reversal')),
                    f"{float(r['Confirmation Spot Close']):.2f}" if pd.notnull(r['Confirmation Spot Close']) else "-",
                    f"{sig.get('exit_spot', 0.0):.2f}" if sig.get('exit_spot') else "-",
                    f"{pnl:+,.1f}" if pnl is not None else "-",
                    outcome
                ]
                
                is_win = (outcome == "WIN")
                is_loss = (outcome == "LOSS")
                
                for c_idx, v in enumerate(vals, 1):
                    cell = ws_t.cell(row=t_row_num, column=c_idx, value=v)
                    cell.border = thin_border
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    if c_idx == 14:  # PnL Points
                        cell.font = font_win if is_win else (font_loss if is_loss else font_reg)
                        cell.fill = fill_green_soft if is_win else (fill_red_soft if is_loss else PatternFill(fill_type=None))
                    elif c_idx == 15:  # Outcome
                        cell.font = font_win if is_win else (font_loss if is_loss else font_reg)
                    else:
                        cell.font = font_reg
                        if exec_trade_idx % 2 == 1:
                            cell.fill = fill_zebra
                            
                exec_trade_idx += 1
                
        for col in ws_t.columns:
            col_letter = get_column_letter(col[0].column)
            max_l = max(len(str(c.value or '')) for c in col)
            ws_t.column_dimensions[col_letter].width = max(max_l + 3, 12)
            
    wb.save(OUT_XLSX)
    print(f"\nSuccessfully generated trade workbook: {OUT_XLSX.name}")

if __name__ == "__main__":
    main()
