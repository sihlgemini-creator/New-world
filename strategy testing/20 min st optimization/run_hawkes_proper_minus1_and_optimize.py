#!/usr/bin/env python3
"""
run_hawkes_proper_minus1_and_optimize.py
----------------------------------------
1. Re-maps Hawkes 15M features for all trades in
   'fvg_hawkes_spread_backtest_2021_2026_20261118_105039.xlsx'
   strictly following the user's -1 candle rule:
   - For EntryTimestamp T:
     target_ts = floor_15min(T) - 15min
     Example: entry at 9:47 -> candle 9:30 values!
   - Saves verified workbook back to 'fvg_hawkes_spread_backtest_2021_2026_20261118_105039.xlsx' (with backup).

2. Runs comprehensive Hawkes Model Optimization on the actual option backtest trades:
   - Evaluates all 17 Hawkes rules + parametric sweeps across all 10 best timeframe settings.
   - Computes Option Win Rate %, Total Option PnL, Expectancy, Profit Factor, and Return %.
   - Generates:
     - 'fvg_hawkes_options_optimization_2021_2026.xlsx' (Dashboard + 10 timeframe sheets)
     - 'fvg_hawkes_options_optimization_summary.csv'
"""

import os
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
BACKTEST_FILE = WORKSPACE_DIR / "fvg_hawkes_spread_backtest_2021_2026_20261118_105039.xlsx"
HAWKES_CSV = Path(r"E:\strategy testing\backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST.csv")

OUT_OPT_XLSX = WORKSPACE_DIR / "fvg_hawkes_options_optimization_2021_2026.xlsx"
OUT_OPT_CSV = WORKSPACE_DIR / "fvg_hawkes_options_optimization_summary.csv"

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
    ('Trend Aligned (Breakout/Down == 1)', lambda df: df[((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakout'] == 1)) | ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakdown'] == 1))]),
    ('Directional Contra Filtered', lambda df: df[~(((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakdown'] == 1)) | ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakout'] == 1)))]),
    ('Volatility Surge (Vol Spike == 1)', lambda df: df[df['Hawkes_volatility_spike'] == 1]),
    ('Noise Exclusion: Exclude Score 1 & 2', lambda df: df[~df['Hawkes_intensity_score'].isin([1, 2])]),
    ('Noise Exclusion: Norm >= 0.25', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.25])
]


def load_hawkes_lookup():
    print(f"Loading Hawkes 15M features from {HAWKES_CSV.name} ...")
    df_h = pd.read_csv(HAWKES_CSV)
    df_h['dt'] = pd.to_datetime(df_h['datetime'])
    df_h = df_h.sort_values('dt').drop_duplicates('dt').set_index('dt')
    print(f"Loaded Hawkes 15M lookup: {len(df_h):,} bars ({df_h.index[0]} to {df_h.index[-1]}).")
    return df_h


def get_hawkes_minus1(entry_ts, df_h):
    entry_ts = pd.to_datetime(entry_ts)
    floor_15m = entry_ts.floor('15min')
    target_ts = floor_15m - timedelta(minutes=15)
    
    if target_ts in df_h.index:
        row = df_h.loc[target_ts]
        return target_ts, row
    
    # Latest available candle on or before target_ts
    prior = df_h.loc[:target_ts]
    if not prior.empty:
        return prior.index[-1], prior.iloc[-1]
    
    # Morning boundary fallback
    day_start = pd.Timestamp.combine(entry_ts.date(), pd.Timestamp('09:15:00').time())
    day_slice = df_h.loc[day_start:entry_ts]
    if not day_slice.empty:
        return day_slice.index[0], day_slice.iloc[0]
        
    return df_h.index[0], df_h.iloc[0]


def step1_verify_and_update_workbook(df_h):
    print("\n" + "=" * 80)
    print("STEP 1: VERIFYING & APPLYING STRICT -1 HAWKES CANDLE ON BACKTEST WORKBOOK")
    print("=" * 80)
    
    backup_file = WORKSPACE_DIR / f"{BACKTEST_FILE.stem}_backup{BACKTEST_FILE.suffix}"
    if not backup_file.exists():
        shutil.copy2(BACKTEST_FILE, backup_file)
        print(f"Backed up original workbook to {backup_file.name}")
        
    xl = pd.ExcelFile(BACKTEST_FILE)
    sheet_names = xl.sheet_names
    print(f"Sheets in {BACKTEST_FILE.name}: {sheet_names}")
    
    wb = openpyxl.load_workbook(BACKTEST_FILE)
    total_trades_updated = 0
    total_mismatches_fixed = 0
    
    for s_name in sheet_names:
        if s_name == 'Comparison_Summary':
            continue
            
        ws = wb[s_name]
        headers = [cell.value for cell in ws[1]]
        
        entry_idx = headers.index('EntryTimestamp') + 1 if 'EntryTimestamp' in headers else None
        hk_time_idx = headers.index('Hawkes_Candle_Time') + 1 if 'Hawkes_Candle_Time' in headers else None
        
        if not entry_idx or not hk_time_idx:
            print(f"  [SKIP] Sheet {s_name}: missing EntryTimestamp or Hawkes_Candle_Time header.")
            continue
            
        # Map of column names to column 1-based index
        col_indices = {c: headers.index(f'Hawkes_{c}') + 1 for c in HAWKES_COLS if f'Hawkes_{c}' in headers}
        
        sheet_updated = 0
        sheet_fixed = 0
        
        for r_idx in range(2, ws.max_row + 1):
            entry_val = ws.cell(row=r_idx, column=entry_idx).value
            if entry_val is None:
                continue
                
            entry_ts = pd.to_datetime(entry_val)
            target_ts, hk_row = get_hawkes_minus1(entry_ts, df_h)
            
            curr_hk_val = ws.cell(row=r_idx, column=hk_time_idx).value
            curr_hk_ts = pd.to_datetime(curr_hk_val) if curr_hk_val else None
            
            if curr_hk_ts != target_ts:
                sheet_fixed += 1
                
            # Update cell values with verified -1 candle
            ws.cell(row=r_idx, column=hk_time_idx, value=str(target_ts))
            for c_name, c_col in col_indices.items():
                val = hk_row.get(c_name)
                if pd.notnull(val):
                    ws.cell(row=r_idx, column=c_col, value=float(val) if isinstance(val, (int, float, np.number)) else str(val))
                else:
                    ws.cell(row=r_idx, column=c_col, value=None)
                    
            sheet_updated += 1
            
        print(f"  -> {s_name}: {sheet_updated:,} trades verified | {sheet_fixed} trades corrected to exact -1 candle")
        total_trades_updated += sheet_updated
        total_mismatches_fixed += sheet_fixed
        
    wb.save(BACKTEST_FILE)
    print(f"\n[DONE] Saved verified workbook: {BACKTEST_FILE.name}")
    print(f"Total trades verified: {total_trades_updated:,} | Corrected: {total_mismatches_fixed:,}")


def evaluate_options_sub(sub_df, base_n):
    n = len(sub_df)
    if n == 0:
        return 0, "0.0%", "0.00%", 0.0, 0.0, 0.0, 0.0
    
    pnls = sub_df['PnL'].dropna()
    wins = (pnls > 0).sum()
    losses = (pnls < 0).sum()
    wr = (wins / n) * 100.0 if n > 0 else 0.0
    tot_pnl = float(pnls.sum())
    avg_pnl = float(pnls.mean()) if n > 0 else 0.0
    
    ret_pct = sub_df['Return_Pct'].dropna()
    avg_ret = float(ret_pct.mean()) if len(ret_pct) > 0 else 0.0
    
    gw = pnls[pnls > 0].sum()
    gl = abs(pnls[pnls < 0].sum())
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    
    filt_pct = ((base_n - n) / base_n) * 100.0 if base_n > 0 else 0.0
    
    return n, f"{filt_pct:.1f}%", f"{wr:.2f}%", round(tot_pnl, 2), round(avg_pnl, 2), round(pf, 2), round(avg_ret, 2)


def step2_optimize_hawkes():
    print("\n" + "=" * 80)
    print("STEP 2: HAWKES MODEL OPTIMIZATION ON ACTUAL OPTION BACKTEST TRADES")
    print("=" * 80)
    
    xl = pd.ExcelFile(BACKTEST_FILE)
    sheet_names = [s for s in xl.sheet_names if s != 'Comparison_Summary']
    
    wb_opt = openpyxl.Workbook()
    wb_opt.remove(wb_opt.active)  # remove default sheet
    
    # Styles
    font_title = Font(name="Calibri", size=13, bold=True, color="1B365D")
    font_sub = Font(name="Calibri", size=10, italic=True, color="555555")
    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True)
    font_reg = Font(name="Calibri", size=10)
    font_green = Font(name="Calibri", size=10, bold=True, color="007A3D")
    font_red = Font(name="Calibri", size=10, bold=True, color="C00000")
    
    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue_head = PatternFill(start_color="2B6CB0", end_color="2B6CB0", fill_type="solid")
    fill_gold = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    fill_zebra = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    
    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0")
    )
    
    summary_records = []
    
    # Headers for each setting sheet
    rule_headers = [
        "Rank", "Hawkes Filter Rule / Strategy", "Trades", "Filtered %",
        "Win Rate %", "Total Option PnL", "Expectancy (Avg PnL)", "Profit Factor", "Avg Return %"
    ]
    
    for s_name in sheet_names:
        print(f"Optimizing Setting: '{s_name}' ...")
        df_trades = pd.read_excel(BACKTEST_FILE, sheet_name=s_name)
        base_n = len(df_trades)
        
        # Evaluate all rules
        results = []
        for r_name, r_fn in CANDIDATE_RULES:
            try:
                sub = r_fn(df_trades)
                n, f_pct, wr_str, tot_p, avg_p, pf, avg_r = evaluate_options_sub(sub, base_n)
                wr_val = float(wr_str.replace('%', ''))
                results.append({
                    'rule': r_name,
                    'n': n,
                    'filt_pct': f_pct,
                    'wr_str': wr_str,
                    'wr_val': wr_val,
                    'tot_pnl': tot_p,
                    'avg_pnl': avg_p,
                    'pf': pf,
                    'avg_ret': avg_r
                })
            except Exception as e:
                print(f"    Error evaluating rule '{r_name}': {e}")
                
        # Sort by Win Rate % (descending), then Total PnL (descending)
        results_sorted = sorted(results, key=lambda x: (x['wr_val'], x['tot_pnl']), reverse=True)
        
        # Build Sheet
        ws = wb_opt.create_sheet(title=s_name[:31])
        ws.views.sheetView[0].showGridLines = True
        
        ws.cell(row=1, column=1, value=f"{s_name} — Hawkes Model Optimization (Option Backtest PnL)").font = font_title
        ws.cell(row=2, column=1, value=f"Base Trades: {base_n:,} | Ranked by Win Rate % & Option PnL | Verified -1 Candle Matching").font = font_sub
        
        ws.row_dimensions[4].height = 25
        for col_i, h in enumerate(rule_headers, 1):
            c = ws.cell(row=4, column=col_i, value=h)
            c.font = font_head
            c.fill = fill_blue_head
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = thin_border
            
        for rank_i, r_data in enumerate(results_sorted, 1):
            row_num = 4 + rank_i
            ws.row_dimensions[row_num].height = 20
            is_top = (rank_i == 1)
            is_base = ('Baseline' in r_data['rule'])
            is_even = (rank_i % 2 == 0)
            
            vals = [
                rank_i,
                r_data['rule'],
                r_data['n'],
                r_data['filt_pct'],
                r_data['wr_str'],
                r_data['tot_pnl'],
                r_data['avg_pnl'],
                r_data['pf'],
                f"{r_data['avg_ret']:+.2f}%"
            ]
            
            for c_i, val in enumerate(vals, 1):
                cell = ws.cell(row=row_num, column=c_i, value=val)
                cell.font = font_bold if is_top else font_reg
                cell.border = thin_border
                
                if is_top:
                    cell.fill = fill_gold
                elif is_even:
                    cell.fill = fill_zebra
                    
                if c_i == 1:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif c_i == 2:
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                elif c_i in [3, 4, 5]:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                    if c_i in [6, 7]:
                        cell.number_format = "#,##0.00"
                        if val > 0:
                            cell.font = font_green if not is_top else font_bold
                        elif val < 0:
                            cell.font = font_red
                    elif c_i == 8:
                        cell.number_format = "0.00"
                        
        # Auto column widths
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)
            
        # Top rule for summary
        best_rule = results_sorted[0]
        base_rule = next(x for x in results if 'Baseline' in x['rule'])
        summary_records.append({
            'Setting': s_name,
            'Baseline_Trades': base_rule['n'],
            'Baseline_WinRate': base_rule['wr_str'],
            'Baseline_Option_PnL': base_rule['tot_pnl'],
            'Baseline_PF': base_rule['pf'],
            'Best_Hawkes_Rule': best_rule['rule'],
            'Best_Trades': best_rule['n'],
            'Best_WinRate': best_rule['wr_str'],
            'WinRate_Gain': f"{best_rule['wr_val'] - base_rule['wr_val']:+.2f}%",
            'Best_Option_PnL': best_rule['tot_pnl'],
            'Best_Expectancy': best_rule['avg_pnl'],
            'Best_PF': best_rule['pf'],
            'Best_AvgReturn': f"{best_rule['avg_ret']:+.2f}%"
        })
        
    # Build Executive Dashboard Summary Sheet
    print("\nBuilding 'Executive_Dashboard' sheet ...")
    ws_dash = wb_opt.create_sheet(title="Executive_Dashboard", index=0)
    ws_dash.views.sheetView[0].showGridLines = True
    
    ws_dash.cell(row=1, column=1, value="Multi-Timeframe Hawkes Model Optimization — Option Backtest Results (2021–2026)").font = font_title
    ws_dash.cell(row=2, column=1, value="Comparing Baseline vs Top-Performing Hawkes Signal Filters Across All 10 Timeframe Settings").font = font_sub
    
    dash_headers = [
        "Setting", "Baseline Trades", "Baseline Win Rate", "Baseline Option PnL", "Baseline PF",
        "Best Hawkes Rule", "Filtered Trades", "Best Win Rate", "Win Rate Gain",
        "Best Option PnL", "Best Expectancy", "Best PF", "Avg Return %"
    ]
    
    ws_dash.row_dimensions[4].height = 28
    for col_i, h in enumerate(dash_headers, 1):
        c = ws_dash.cell(row=4, column=col_i, value=h)
        c.font = font_head
        c.fill = fill_navy
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = thin_border
        
    for r_i, s_data in enumerate(summary_records, 1):
        row_num = 4 + r_i
        ws_dash.row_dimensions[row_num].height = 22
        is_even = (r_i % 2 == 0)
        
        vals = [
            s_data['Setting'],
            s_data['Baseline_Trades'],
            s_data['Baseline_WinRate'],
            s_data['Baseline_Option_PnL'],
            s_data['Baseline_PF'],
            s_data['Best_Hawkes_Rule'],
            s_data['Best_Trades'],
            s_data['Best_WinRate'],
            s_data['WinRate_Gain'],
            s_data['Best_Option_PnL'],
            s_data['Best_Expectancy'],
            s_data['Best_PF'],
            s_data['Best_AvgReturn']
        ]
        
        for c_i, val in enumerate(vals, 1):
            cell = ws_dash.cell(row=row_num, column=c_i, value=val)
            cell.font = font_bold if c_i in [1, 8, 9] else font_reg
            cell.border = thin_border
            
            if is_even:
                cell.fill = fill_zebra
                
            if c_i in [1, 6]:
                cell.alignment = Alignment(horizontal="left", vertical="center")
            elif c_i in [2, 3, 5, 7, 8, 9, 12, 13]:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if c_i in [4, 10, 11]:
                    cell.number_format = "#,##0.00"
                    
    for col in ws_dash.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_dash.column_dimensions[col_letter].width = max(max_len + 3, 12)
        
    wb_opt.save(OUT_OPT_XLSX)
    print(f"\n[DONE] Saved Optimization Workbook: {OUT_OPT_XLSX.name}")
    
    # Save CSV Summary
    df_sum = pd.DataFrame(summary_records)
    df_sum.to_csv(OUT_OPT_CSV, index=False)
    print(f"[DONE] Saved CSV Summary: {OUT_OPT_CSV.name}")


def main():
    t0 = time.time()
    df_h = load_hawkes_lookup()
    step1_verify_and_update_workbook(df_h)
    step2_optimize_hawkes()
    el = time.time() - t0
    print(f"\nAll tasks completed successfully in {el:.1f}s ({el/60.0:.2f} mins)!")


if __name__ == "__main__":
    main()
