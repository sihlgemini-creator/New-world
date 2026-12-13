#!/usr/bin/env python3
"""
merge_hawkes_on_updated_best_settings.py
----------------------------------------
Merges Hawkes 15M features into the updated best-settings trades workbook
(now populated with full August, September, October, and November 2026 options data).

Uses the exact -1 candle rule:
    target_ts = floor_15min(EntryTimestamp) - 15min
    clamped to 09:30:00 of that trading day.

Generates:
1. 'fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx'
   (11 sheets: Summary + 10 setting sheets with all trade columns + Hawkes 15M features)
2. 'fvg_best_timeframe_hawkes_optimization.xlsx'
   (Executive Dashboard + 10 dedicated setting sheets with ranked 17-parameter Hawkes sweeps and 1-click filter flags)
3. 'fvg_best_timeframe_hawkes_optimization_summary.csv'
"""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
TRADES_FILE = WORKSPACE_DIR / "fvg_best_settings_per_timeframe_trades_with_raw_exit.xlsx"
HAWKES_FILE = WORKSPACE_DIR / "backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST_Dashboard.xlsx"

OUT_MERGED_FILE = WORKSPACE_DIR / "fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx"
OUT_OPT_FILE = WORKSPACE_DIR / "fvg_best_timeframe_hawkes_optimization_nov2026.xlsx"
OUT_CSV_SUMMARY = WORKSPACE_DIR / "fvg_best_timeframe_hawkes_optimization_summary_nov2026.csv"

HAWKES_COLS = [
    'open', 'high', 'low', 'close', 'volume', 'log_return', 'rolling_vol',
    'vol_mean', 'large_return', 'volatility_spike', 'breakout', 'breakdown',
    'momentum_burst', 'intensity_score', 'hawkes_intensity', 'normalized_intensity'
]

CANDIDATE_RULES = [
    ('Baseline (No Filter)', lambda df: df),
    ('High Accuracy: Int >= 8.5 | Score >= 4', lambda df: df[(df['Hawkes_hawkes_intensity'] >= 8.5) | (df['Hawkes_intensity_score'] >= 4)]),
    ('Ultra Accuracy: Hawkes Int >= 9.0', lambda df: df[df['Hawkes_hawkes_intensity'] >= 9.0]),
    ('High Accuracy: Hawkes Int >= 8.5', lambda df: df[df['Hawkes_hawkes_intensity'] >= 8.5]),
    ('High Conviction: Intensity Score >= 4', lambda df: df[df['Hawkes_intensity_score'] >= 4]),
    ('Balanced: Score >= 3 OR Norm >= 0.50', lambda df: df[(df['Hawkes_intensity_score'] >= 3) | (df['Hawkes_normalized_intensity'] >= 0.50)]),
    ('Balanced: Int >= 7.0 OR Score >= 3', lambda df: df[(df['Hawkes_hawkes_intensity'] >= 7.0) | (df['Hawkes_intensity_score'] >= 3)]),
    ('Momentum: Intensity Score >= 3', lambda df: df[df['Hawkes_intensity_score'] >= 3]),
    ('Order Flow: Hawkes Int >= 7.0', lambda df: df[df['Hawkes_hawkes_intensity'] >= 7.0]),
    ('Order Flow: Hawkes Int >= 6.0', lambda df: df[df['Hawkes_hawkes_intensity'] >= 6.0]),
    ('Norm Intensity >= 0.50', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.50]),
    ('Norm Intensity >= 0.40', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.40]),
    ('Trend Aligned (Breakout/Down == 1)', lambda df: df[((df['Signal Direction (Col D)'] == 'BUY') & (df['Hawkes_breakout'] == 1)) | ((df['Signal Direction (Col D)'] == 'SELL') & (df['Hawkes_breakdown'] == 1))]),
    ('Directional Contra Filtered', lambda df: df[~(((df['Signal Direction (Col D)'] == 'BUY') & (df['Hawkes_breakdown'] == 1)) | ((df['Signal Direction (Col D)'] == 'SELL') & (df['Hawkes_breakout'] == 1)))]),
    ('Volatility Surge (Vol Spike == 1)', lambda df: df[df['Hawkes_volatility_spike'] == 1]),
    ('Noise Exclusion: Exclude Score 1 & 2', lambda df: df[~df['Hawkes_intensity_score'].isin([1, 2])]),
    ('Noise Exclusion: Norm >= 0.25', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.25])
]


def step1_merge_hawkes():
    print("=" * 80)
    print("STEP 1: MERGING HAWKES 15M MODEL VALUES INTO UPDATED TRADES WORKBOOK")
    print("=" * 80)
    
    print(f"Loading Hawkes Dashboard from {HAWKES_FILE.name} ...")
    df_hawkes = pd.read_excel(HAWKES_FILE, sheet_name='Backtest_Signals')
    df_hawkes['Datetime'] = pd.to_datetime(df_hawkes['Datetime'])
    hawkes_map = {r['Datetime']: r for _, r in df_hawkes.iterrows()}
    print(f"Loaded {len(df_hawkes):,} Hawkes candles ({df_hawkes['Datetime'].min()} to {df_hawkes['Datetime'].max()}).")
    
    print(f"\nLoading trades workbook {TRADES_FILE.name} ...")
    wb_in = openpyxl.load_workbook(TRADES_FILE)
    print(f"Sheets found: {wb_in.sheetnames}")
    
    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)
    
    font_header_base = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_header_hawkes = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_reg = Font(name="Calibri", size=11)
    font_bold = Font(name="Calibri", size=11, bold=True)
    
    fill_base_head = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_hawkes_head = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
    
    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    
    total_trades_all = 0
    total_matched_all = 0
    
    for sheet_name in wb_in.sheetnames:
        ws_in = wb_in[sheet_name]
        
        if sheet_name == "Best_Settings_Per_Timeframe":
            ws_out = wb_out.create_sheet(title="Comparison_Summary")
            ws_out.views.sheetView[0].showGridLines = True
            for r in ws_in.iter_rows():
                for cell in r:
                    new_cell = ws_out.cell(row=cell.row, column=cell.column, value=cell.value)
                    if cell.has_style:
                        new_cell.font = font_bold if cell.row <= 4 else font_reg
                        new_cell.border = thin_border
            for col in ws_out.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                col_letter = get_column_letter(col[0].column)
                ws_out.column_dimensions[col_letter].width = max(max_len + 3, 12)
            continue
            
        print(f"Processing Setting Sheet: '{sheet_name}' ...")
        ws_out = wb_out.create_sheet(title=sheet_name[:31])
        ws_out.views.sheetView[0].showGridLines = True
        ws_out.freeze_panes = "F5"
        
        # Row 1-3: Titles
        for r_i in range(1, 4):
            for c_i in range(1, 10):
                ws_out.cell(row=r_i, column=c_i, value=ws_in.cell(row=r_i, column=c_i).value)
        ws_out.cell(row=1, column=1).font = Font(name="Calibri", size=13, bold=True, color="1B365D")
        ws_out.cell(row=2, column=1).font = Font(name="Calibri", size=10, italic=True, color="555555")
        
        # Header row is Row 4
        header_vals = [cell.value for cell in ws_in[4]]
        try:
            entry_col_idx = header_vals.index('New Confirm Time (Col T)') + 1
        except ValueError:
            entry_col_idx = 5
            
        hawkes_new_headers = ['Hawkes_Candle_Time'] + [f'Hawkes_{c}' for c in HAWKES_COLS]
        all_headers = header_vals + hawkes_new_headers
        
        for c_i, h in enumerate(all_headers, 1):
            c = ws_out.cell(row=4, column=c_i, value=h)
            c.border = thin_border
            if c_i <= len(header_vals):
                c.font = font_header_base
                c.fill = fill_base_head
            else:
                c.font = font_header_hawkes
                c.fill = fill_hawkes_head
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws_out.row_dimensions[4].height = 28
        
        sheet_trades = 0
        sheet_matches = 0
        
        for r_i in range(5, ws_in.max_row + 1):
            sheet_trades += 1
            for c_i in range(1, len(header_vals) + 1):
                val = ws_in.cell(row=r_i, column=c_i).value
                c = ws_out.cell(row=r_i, column=c_i, value=val)
                c.font = font_reg
                c.border = thin_border
                c.alignment = Alignment(horizontal="center", vertical="center")
                if r_i % 2 == 1:
                    c.fill = fill_zebra
                    
            entry_cell_val = ws_in.cell(row=r_i, column=entry_col_idx).value
            h_vals = [None] * len(hawkes_new_headers)
            
            if entry_cell_val is not None:
                try:
                    entry_ts = pd.to_datetime(entry_cell_val)
                    floor_ts = entry_ts.floor('15min')
                    target_ts = floor_ts - timedelta(minutes=15)
                    day_0930 = pd.Timestamp.combine(entry_ts.date(), pd.Timestamp('09:30:00').time())
                    if target_ts < day_0930:
                        target_ts = day_0930
                        
                    h_row = hawkes_map.get(target_ts)
                    if h_row is not None:
                        sheet_matches += 1
                        h_vals = [str(target_ts)] + [h_row[c] for c in HAWKES_COLS]
                    else:
                        h_vals = [str(target_ts)] + [None] * len(HAWKES_COLS)
                except Exception:
                    pass
                    
            start_h_col = len(header_vals) + 1
            for i, h_val in enumerate(h_vals):
                c = ws_out.cell(row=r_i, column=start_h_col + i, value=h_val)
                c.font = font_reg
                c.border = thin_border
                c.alignment = Alignment(horizontal="center" if i == 0 else "right", vertical="center")
                if r_i % 2 == 1:
                    c.fill = fill_zebra
            ws_out.row_dimensions[r_i].height = 19
            
        for col in ws_out.columns:
            max_len = max(len(str(cell.value or '')) for cell in col[:min(len(col), 50)])
            col_letter = get_column_letter(col[0].column)
            ws_out.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 26)
            
        total_trades_all += sheet_trades
        total_matched_all += sheet_matches
        pct_m = (sheet_matches / sheet_trades * 100) if sheet_trades > 0 else 0
        print(f"  -> {sheet_name}: {sheet_trades} trades | {sheet_matches} matched ({pct_m:.1f}%)")
        
    wb_out.save(OUT_MERGED_FILE)
    print(f"\nSaved Updated Merged Workbook: {OUT_MERGED_FILE.name}")
    print(f"Total Trades Merged: {total_trades_all:,} | Matched: {total_matched_all:,}")


def evaluate_sub(sub_df, base_n):
    n = len(sub_df)
    if n == 0:
        return 0, "0.0%", "0.00%", 0.0, 0.0, 0.0
    wins = (sub_df['Trade Outcome'] == 'WIN').sum()
    wr = (wins / n) * 100
    pnl = sub_df['PnL_num'].sum()
    avg_p = sub_df['PnL_num'].mean()
    loss = abs(sub_df[sub_df['PnL_num'] < 0]['PnL_num'].sum())
    pf = round(sub_df[sub_df['PnL_num'] > 0]['PnL_num'].sum() / loss, 2) if loss > 0 else 99.0
    return n, f"{n/base_n*100:.1f}%", f"{wr:.2f}%", round(pnl, 1), round(avg_p, 2), pf


def step2_optimize_hawkes():
    print("\n" + "=" * 80)
    print("STEP 2: HAWKES PARAMETER OPTIMIZATION ACROSS ALL TIMEFRAMES TILL NOV 2026")
    print("=" * 80)
    
    xl = pd.ExcelFile(OUT_MERGED_FILE)
    sheet_names = [s for s in xl.sheet_names if s != 'Comparison_Summary']
    
    wb_opt = openpyxl.Workbook()
    wb_opt.remove(wb_opt.active)
    
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")
    font_subtitle = Font(name="Calibri", size=10, italic=True, color="555555")
    font_sec = Font(name="Calibri", size=12, bold=True, color="1B365D")
    font_head = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_reg = Font(name="Calibri", size=11)
    font_win = Font(name="Calibri", size=11, bold=True, color="006100")
    font_loss = Font(name="Calibri", size=11, bold=True, color="9C0006")
    
    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_teal = PatternFill(start_color="008080", end_color="008080", fill_type="solid")
    fill_green_soft = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fill_red_soft = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    fill_gold = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
    fill_hawkes_head = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    
    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    
    ws_dash = wb_opt.create_sheet(title="Executive_Summary_Dashboard")
    ws_dash.views.sheetView[0].showGridLines = True
    
    ws_dash.cell(row=1, column=1, value="HAWKES 15M MODEL OPTIMIZATION DASHBOARD (2021-NOV 2026)").font = font_title
    ws_dash.cell(row=2, column=1, value="Full-History Validated (2021 to Nov 2026) | -1 Hawkes Candle | Filter Impact on PnL Points & Win Rate").font = font_subtitle
    
    dash_headers = [
        "Timeframe", "Setting",
        "Base Trades", "Base WR %", "Base PnL", "Base Avg PnL", "Base PF",
        "High Acc Trades", "High Acc Retention", "High Acc WR %", "High Acc PnL", "High Acc Avg PnL", "High Acc PF", "WR Delta",
        "Balanced Trades", "Balanced Retention", "Balanced WR %", "Balanced PnL", "Balanced Avg PnL", "Balanced PF"
    ]
    
    dash_h_r = 4
    ws_dash.row_dimensions[dash_h_r].height = 28
    for c_i, h in enumerate(dash_headers, 1):
        c = ws_dash.cell(row=dash_h_r, column=c_i, value=h)
        c.font = font_head
        c.fill = fill_navy
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = thin_border
        
    summary_rows_csv = []
    
    for idx, sheet_name in enumerate(sheet_names, 1):
        df_sheet = pd.read_excel(OUT_MERGED_FILE, sheet_name=sheet_name, header=3)
        df_sheet['PnL_num'] = pd.to_numeric(df_sheet['PnL Points'].astype(str).str.replace('+', '').str.replace(',', ''), errors='coerce').fillna(0.0)
        base_n = len(df_sheet)
        
        grid_results = []
        for rule_name, rule_fn in CANDIDATE_RULES:
            sub = rule_fn(df_sheet)
            n, ret_pct, wr_pct, tot_pnl, avg_pnl, pf = evaluate_sub(sub, base_n)
            grid_results.append({
                'Rule_Name': rule_name,
                'Trades': n,
                'Retention': ret_pct,
                'Win_Rate_Pct': wr_pct,
                'Total_PnL': tot_pnl,
                'Avg_PnL': avg_pnl,
                'Profit_Factor': pf
            })
            
        df_grid = pd.DataFrame(grid_results)
        
        base_m = df_grid[df_grid['Rule_Name'] == 'Baseline (No Filter)'].iloc[0]
        high_acc_m = df_grid[df_grid['Rule_Name'] == 'High Accuracy: Int >= 8.5 | Score >= 4'].iloc[0]
        bal_m = df_grid[df_grid['Rule_Name'] == 'Balanced: Score >= 3 OR Norm >= 0.50'].iloc[0]
        
        base_wr_num = float(base_m['Win_Rate_Pct'].replace('%', ''))
        high_wr_num = float(high_acc_m['Win_Rate_Pct'].replace('%', ''))
        wr_delta = round(high_wr_num - base_wr_num, 2)
        
        dash_row_num = dash_h_r + idx
        ws_dash.row_dimensions[dash_row_num].height = 22
        z_fill = fill_zebra if idx % 2 == 1 else PatternFill(fill_type=None)
        
        dash_vals = [
            sheet_name.split(' ')[0],
            sheet_name,
            base_m['Trades'], base_m['Win_Rate_Pct'], f"{base_m['Total_PnL']:+,.1f}", f"{base_m['Avg_PnL']:+.2f}", f"{base_m['Profit_Factor']:.2f}",
            high_acc_m['Trades'], high_acc_m['Retention'], high_acc_m['Win_Rate_Pct'], f"{high_acc_m['Total_PnL']:+,.1f}", f"{high_acc_m['Avg_PnL']:+.2f}", f"{high_acc_m['Profit_Factor']:.2f}",
            f"{wr_delta:+.2f}%",
            bal_m['Trades'], bal_m['Retention'], bal_m['Win_Rate_Pct'], f"{bal_m['Total_PnL']:+,.1f}", f"{bal_m['Avg_PnL']:+.2f}", f"{bal_m['Profit_Factor']:.2f}"
        ]
        
        for c_i, v in enumerate(dash_vals, 1):
            c = ws_dash.cell(row=dash_row_num, column=c_i, value=v)
            c.font = font_bold if c_i in [1, 2, 10, 14] else font_reg
            c.border = thin_border
            if z_fill.fill_type:
                c.fill = z_fill
            if c_i == 14:
                c.font = font_win if wr_delta > 0 else font_loss
                c.fill = fill_green_soft if wr_delta > 0 else fill_red_soft
            c.alignment = Alignment(horizontal="left" if c_i == 2 else "center", vertical="center")
            
        summary_rows_csv.append({
            'Timeframe': sheet_name.split(' ')[0],
            'Setting': sheet_name,
            'Base_Trades': base_m['Trades'],
            'Base_Win_Rate': base_m['Win_Rate_Pct'],
            'Base_Total_PnL': base_m['Total_PnL'],
            'Base_Avg_PnL': base_m['Avg_PnL'],
            'Base_PF': base_m['Profit_Factor'],
            'HighAcc_Trades': high_acc_m['Trades'],
            'HighAcc_Retention': high_acc_m['Retention'],
            'HighAcc_Win_Rate': high_acc_m['Win_Rate_Pct'],
            'HighAcc_Total_PnL': high_acc_m['Total_PnL'],
            'HighAcc_Avg_PnL': high_acc_m['Avg_PnL'],
            'HighAcc_PF': high_acc_m['Profit_Factor'],
            'Win_Rate_Delta': wr_delta,
            'Balanced_Trades': bal_m['Trades'],
            'Balanced_Retention': bal_m['Retention'],
            'Balanced_Win_Rate': bal_m['Win_Rate_Pct'],
            'Balanced_Total_PnL': bal_m['Total_PnL'],
            'Balanced_Avg_PnL': bal_m['Avg_PnL'],
            'Balanced_PF': bal_m['Profit_Factor']
        })
        
        # Setting Sheet
        ws_s = wb_opt.create_sheet(title=sheet_name[:31])
        ws_s.views.sheetView[0].showGridLines = True
        
        ws_s.cell(row=1, column=1, value=f"HAWKES 15M MODEL OPTIMIZATION — {sheet_name}").font = font_title
        ws_s.cell(row=2, column=1, value="Section 1: 17 Hawkes Model Configurations Sweep | Section 2: Full Trade Log with 1-Click Filter Gates").font = font_subtitle
        
        ws_s.cell(row=4, column=1, value="SECTION 1: PARAMETRIC HAWKES MODEL CONFIGURATION SWEEP").font = font_sec
        grid_headers = ["Hawkes Model Configuration", "Executed Trades", "Retention %", "Win Rate %", "Total PnL Points", "Avg PnL Points", "Profit Factor", "Evaluation Profile"]
        
        s1_h_r = 5
        ws_s.row_dimensions[s1_h_r].height = 26
        for c_i, h in enumerate(grid_headers, 1):
            c = ws_s.cell(row=s1_h_r, column=c_i, value=h)
            c.font = font_head
            c.fill = fill_blue
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = thin_border
            
        df_grid['wr_num'] = df_grid['Win_Rate_Pct'].apply(lambda x: float(x.replace('%', '')))
        df_grid_sorted = df_grid.sort_values(by=['wr_num', 'Total_PnL'], ascending=[False, False]).reset_index(drop=True)
        
        for g_i, r in df_grid_sorted.iterrows():
            r_num = s1_h_r + 1 + g_i
            ws_s.row_dimensions[r_num].height = 20
            is_baseline = (r['Rule_Name'] == 'Baseline (No Filter)')
            is_best_wr = (g_i == 0)
            
            profile = "⭐ Best Win Rate" if is_best_wr else ("Baseline Reference" if is_baseline else "Filter Tier")
            
            g_vals = [
                r['Rule_Name'], r['Trades'], r['Retention'], r['Win_Rate_Pct'],
                f"{r['Total_PnL']:+,.1f}", f"{r['Avg_PnL']:+.2f}", f"{r['Profit_Factor']:.2f}", profile
            ]
            
            for c_i, v in enumerate(g_vals, 1):
                c = ws_s.cell(row=r_num, column=c_i, value=v)
                c.border = thin_border
                c.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center")
                if is_best_wr:
                    c.font = font_win
                    c.fill = fill_gold
                elif is_baseline:
                    c.font = font_bold
                    c.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
                else:
                    c.font = font_reg
                    if g_i % 2 == 1:
                        c.fill = fill_zebra
                        
        # Section 2: All trades with gates
        s2_start_r = s1_h_r + len(df_grid_sorted) + 3
        ws_s.cell(row=s2_start_r, column=1, value="SECTION 2: ALL TRADES WITH HAWKES 1-CLICK GATE COLUMNS").font = font_sec
        ws_s.cell(row=s2_start_r + 1, column=1, value="Filter on Pass_High_Accuracy == 'PASS' to isolate high-conviction trades").font = font_subtitle
        
        df_sheet['Pass_High_Accuracy'] = ((df_sheet['Hawkes_hawkes_intensity'] >= 8.5) | (df_sheet['Hawkes_intensity_score'] >= 4)).map({True: 'PASS', False: 'REJECT'})
        df_sheet['Pass_Balanced'] = ((df_sheet['Hawkes_intensity_score'] >= 3) | (df_sheet['Hawkes_normalized_intensity'] >= 0.50)).map({True: 'PASS', False: 'REJECT'})
        df_sheet['Pass_Score_Gte_3'] = (df_sheet['Hawkes_intensity_score'] >= 3).map({True: 'PASS', False: 'REJECT'})
        df_sheet['Pass_Trend_Aligned'] = (((df_sheet['Signal Direction (Col D)'] == 'BUY') & (df_sheet['Hawkes_breakout'] == 1)) | ((df_sheet['Signal Direction (Col D)'] == 'SELL') & (df_sheet['Hawkes_breakdown'] == 1))).map({True: 'PASS', False: 'REJECT'})
        
        export_trade_cols = [
            'Trade #', 'Signal Direction (Col D)', 'Supertrend Conf Time (Col E)', 'New Confirm Time (Col T)',
            'Initial Spread S0', 'Trigger Target (S0-D)', 'Entry Spread Price', 'Raw Exit Time', 'Exit Direction',
            'Exit Raw Signal Name', 'Entry Spot Price', 'Raw Exit Spot Price', 'PnL Points', 'Trade Outcome',
            'Hawkes_Candle_Time', 'Hawkes_intensity_score', 'Hawkes_hawkes_intensity', 'Hawkes_normalized_intensity',
            'Hawkes_breakout', 'Hawkes_breakdown', 'Hawkes_momentum_burst',
            'Pass_High_Accuracy', 'Pass_Balanced', 'Pass_Score_Gte_3', 'Pass_Trend_Aligned'
        ]
        # Filter available
        export_trade_cols = [c for c in export_trade_cols if c in df_sheet.columns]
        
        s2_h_r = s2_start_r + 3
        ws_s.row_dimensions[s2_h_r].height = 26
        for c_i, h in enumerate(export_trade_cols, 1):
            c = ws_s.cell(row=s2_h_r, column=c_i, value=h)
            c.font = font_head
            c.fill = fill_teal if 'Pass_' in h else (fill_hawkes_head if 'Hawkes_' in h else fill_blue)
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = thin_border
            
        for t_i, r in df_sheet.iterrows():
            r_num = s2_h_r + 1 + t_i
            ws_s.row_dimensions[r_num].height = 19
            outcome_val = str(r['Trade Outcome'])
            is_win = (outcome_val == 'WIN')
            
            for c_i, col_name in enumerate(export_trade_cols, 1):
                val = r[col_name]
                if isinstance(val, (datetime, pd.Timestamp)):
                    disp_val = str(val)
                elif isinstance(val, (float, np.floating)):
                    disp_val = round(val, 2)
                else:
                    disp_val = val
                    
                c = ws_s.cell(row=r_num, column=c_i, value=disp_val)
                c.border = thin_border
                c.alignment = Alignment(horizontal="center", vertical="center")
                
                if col_name in ['PnL Points', 'Trade Outcome']:
                    c.font = font_win if is_win else font_loss
                    if col_name == 'PnL Points':
                        c.fill = fill_green_soft if is_win else fill_red_soft
                elif 'Pass_' in col_name:
                    if disp_val == 'PASS':
                        c.font = font_win
                        c.fill = fill_green_soft
                    else:
                        c.font = font_reg
                else:
                    c.font = font_reg
                    if t_i % 2 == 1:
                        c.fill = fill_zebra
                        
        for col in ws_s.columns:
            max_len = max(len(str(cell.value or '')) for cell in col[:min(len(col), 50)])
            col_letter = get_column_letter(col[0].column)
            ws_s.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 25)
            
        print(f"Setting Sheet '{sheet_name}' processed successfully.")

    for col in ws_dash.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_dash.column_dimensions[col_letter].width = max(max_len + 3, 12)
        
    wb_opt.save(OUT_OPT_FILE)
    print(f"\nSaved Updated Optimization Workbook: {OUT_OPT_FILE.name}")
    
    df_sum_csv = pd.DataFrame(summary_rows_csv)
    df_sum_csv.to_csv(OUT_CSV_SUMMARY, index=False)
    print(f"Saved CSV Summary: {OUT_CSV_SUMMARY.name}")
    print("\nALL TASKS COMPLETED SUCCESSFULLY!")


def main():
    t0 = time.time()
    step1_merge_hawkes()
    step2_optimize_hawkes()
    el = time.time() - t0
    print(f"\nPipeline Finished in {el:.1f}s ({el/60.0:.2f} mins)!")


if __name__ == "__main__":
    main()
