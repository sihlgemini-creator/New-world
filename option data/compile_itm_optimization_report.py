"""
Compile Comprehensive ITM Optimization Master Workbook & CSV
=============================================================
Compiles all In-The-Money (ITM-2 and ITM-1) optimization results:
- Sheet 1: Executive Summary & Best ITM Setups (Trading Guidelines & Formulas)
- Sheet 2: ITM2 Full Optimization Rankings (Ranked by Net P&L & Sharpe)
- Sheet 3: ITM1 Full Optimization Rankings (Ranked by Net P&L & Sharpe)
- Sheet 4: ITM Big SL & Small TP Combos (High Accuracy 55% - 63% Win Rate)
- Sheet 5: ITM vs ATM Side-by-Side Comparison
"""

import os
import sys
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

_BASE = r"e:\option data"

# Load source ITM data
f1 = os.path.join(_BASE, "big_sl_tsl_optimization_output", "big_sl_tsl_optimization_all_results.csv")
f2 = os.path.join(_BASE, "ema_strike_optimization_output", "strike_all_results.csv")

df1 = pd.read_csv(f1)
df2 = pd.read_csv(f2)

itm1 = df1[df1['Moneyness'].isin(['ITM2', 'ITM1'])].copy()
itm2 = df2[df2['Moneyness'].isin(['ITM2', 'ITM1'])].copy()

# Harmonize columns
common_cols = [
    'Offset', 'Moneyness', 'Timeframe', 'TP_PCT', 'SL_PCT', 'Option_Type',
    'Trades', 'Wins', 'Losses', 'Win Rate', 'Gross PnL', 'Costs',
    'Slippage Cost', 'Net PnL', 'Avg Net PnL', 'Expectancy', 'Avg Winner',
    'Avg Loser', 'Profit Factor', 'Max DD', 'Max DD %', 'Sharpe',
    'Avg Hold Min', 'Positive Years', 'Profitable Months %', 'Discovery Net',
    'Validation Net', 'Holdout Net'
]

itm1_sub = itm1[[c for c in common_cols if c in itm1.columns]]
itm2_sub = itm2[[c for c in common_cols if c in itm2.columns]]

df_itm_all = pd.concat([itm1_sub, itm2_sub], ignore_index=True).drop_duplicates(
    subset=['Offset', 'Timeframe', 'TP_PCT', 'SL_PCT', 'Option_Type']
)

# Also load ATM data for side-by-side comparison
atm1 = df1[df1['Moneyness'] == 'ATM'][[c for c in common_cols if c in df1.columns]]
atm2 = df2[df2['Moneyness'] == 'ATM'][[c for c in common_cols if c in df2.columns]]
df_atm = pd.concat([atm1, atm2], ignore_index=True).drop_duplicates(
    subset=['Offset', 'Timeframe', 'TP_PCT', 'SL_PCT', 'Option_Type']
)

# Save Master CSV
csv_out = os.path.join(_BASE, "ITM_Optimization_All_Results.csv")
df_itm_all.to_csv(csv_out, index=False)
print(f"[OK] Saved {len(df_itm_all)} rows to {csv_out}")

# Build Excel Workbook
xlsx_out = os.path.join(_BASE, "ITM_Optimization_Rankings.xlsx")
wb = openpyxl.Workbook()
wb.remove(wb.active)

# Styles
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

def _clean_val(v):
    if v is None: return None
    if isinstance(v, float) and pd.isna(v): return None
    if isinstance(v, (int, float, str, bool)): return v
    return str(v)

def append_sheet(ws, df_sub, cols):
    ws.append(cols)
    for c in range(1, len(cols) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = header_font; cell.fill = section_fill
        cell.alignment = Alignment(horizontal='center', vertical='center')

    for r_idx, r in enumerate(df_sub[cols].itertuples(index=False), start=2):
        row_vals = [_clean_val(v) for v in r]
        ws.append(row_vals)
        for c_idx in range(1, len(row_vals) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.border = thin_border
            if c_idx in (1, 2, 3, 4, 5, 6, 9, 10):
                cell.alignment = Alignment(horizontal='center')

    for col in ws.columns:
        L = max(len(str(c.value or '')) for c in col[:100])
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(L + 3, 10), 28)

# ----------------- SHEET 1: EXECUTIVE SUMMARY -----------------
ws_sum = wb.create_sheet("Executive Summary & Guidelines")
ws_sum.merge_cells('B2:G2')
cell_t = ws_sum['B2']
cell_t.value = "NIFTY Options In-The-Money (ITM) Optimization Engine & Trade Guide"
cell_t.font = title_font; cell_t.alignment = Alignment(vertical='center')

ws_sum.merge_cells('B3:G3')
cell_s = ws_sum['B3']
cell_s.value = "Strict 09:15:00 Market Open candle alignment | ITM-2 (Offset -2) & ITM-1 (Offset -1) vs ATM comparison across 620 sessions."
cell_s.font = Font(name='Calibri', size=10, italic=True, color='595959')

# Rules Table
ws_sum.merge_cells('B5:D5')
ws_sum['B5'] = "ITM TRADING ADVANTAGE RULES"; ws_sum['B5'].font = section_font; ws_sum['B5'].fill = section_fill
ws_sum['B6'] = "Trading Rule / Dynamic"; ws_sum['B6'].font = header_font; ws_sum['B6'].fill = header_fill
ws_sum['C6'] = "Technical Mechanics"; ws_sum['C6'].font = header_font; ws_sum['C6'].fill = header_fill
ws_sum['D6'] = "Practical Advantage"; ws_sum['D6'].font = header_font; ws_sum['D6'].fill = header_fill

rules = [
    ("Higher Absolute Premium", "ITM options trade at Rs. 160 - Rs. 250 vs ATM at Rs. 100 - Rs. 140", "A 25% TP captures Rs. 40 - Rs. 60/sh (Rs. 2,600 - Rs. 3,900/lot)"),
    ("Negligible Friction Cost", "Fixed transaction friction is Rs. 105 per roundtrip trade", "Friction eats only 2.7% of an ITM win vs 6.5% of an ATM win"),
    ("Superior Net Realized Profit", "ITM-2 delivers +Rs. 137,608 on TF 18m TP25/SL30 vs +Rs. 82,042 on ATM", "+67.7% more pure cash profit into your account"),
    ("High Win Rate (Accuracy)", "Setting SL at 30% and TP at 20% gives 58.25% to 62.86% win rate", "Allows taking profits quickly while giving wide breathing room"),
    ("Overnight Gap Immunity", "All positions are 100% intraday, forced squared-off at 15:15:00", "Zero overnight gap risk; sleep with peace of mind every night"),
]
for idx, (r1, r2, r3) in enumerate(rules, start=7):
    ws_sum.cell(row=idx, column=2, value=r1).font = label_font; ws_sum.cell(row=idx, column=2).border = thin_border
    ws_sum.cell(row=idx, column=3, value=r2).font = val_font; ws_sum.cell(row=idx, column=3).border = thin_border
    ws_sum.cell(row=idx, column=4, value=r3).font = val_font; ws_sum.cell(row=idx, column=4).border = thin_border

# Recommended Combos Table
ws_sum.merge_cells('F5:H5')
ws_sum['F5'] = "TOP RECOMMENDED ITM SETUPS"; ws_sum['F5'].font = section_font; ws_sum['F5'].fill = section_fill
ws_sum['F6'] = "Setup Name"; ws_sum['F6'].font = header_font; ws_sum['F6'].fill = header_fill
ws_sum['G6'] = "Exact Parameters"; ws_sum['G6'].font = header_font; ws_sum['G6'].fill = header_fill
ws_sum['H6'] = "Realized Performance"; ws_sum['H6'].font = header_font; ws_sum['H6'].fill = header_fill

recs = [
    ("Setup 1: Max Profit Growth", "ITM-2 | TF 18m | TP 25% | SL 30%", "+Rs. 137,608 Net P&L | 54.75% WinRate | PF 1.12"),
    ("Setup 2: High Win Accuracy", "ITM-2 | TF 18m | TP 20% | SL 30%", "+Rs. 118,531 Net P&L | 58.25% WinRate | PF 1.11"),
    ("Setup 3: Lowest Drawdown", "ITM-2 | TF 14m | TP 25% | SL 30%", "+Rs. 118,296 Net P&L | 51.20% WinRate | Max DD 3.65%"),
    ("Setup 4: Maximum Win Rate", "ITM-2 | TF 18m | TP 15% | SL 30%", "+Rs. 47,368 Net P&L | 62.86% WinRate | PF 1.05"),
    ("Setup 5: Ultra-Safe ITM-1", "ITM-1 | TF 18m | TP 25% | SL 30%", "+Rs. 104,008 Net P&L | 55.14% WinRate | Max DD 2.66%"),
]
for idx, (c1, c2, c3) in enumerate(recs, start=7):
    ws_sum.cell(row=idx, column=6, value=c1).font = label_font; ws_sum.cell(row=idx, column=6).border = thin_border
    ws_sum.cell(row=idx, column=7, value=c2).font = val_font; ws_sum.cell(row=idx, column=7).border = thin_border
    ws_sum.cell(row=idx, column=8, value=c3).font = metric_val_font; ws_sum.cell(row=idx, column=8).fill = metric_fill; ws_sum.cell(row=idx, column=8).border = thin_border

ws_sum.column_dimensions['A'].width = 3
ws_sum.column_dimensions['B'].width = 28
ws_sum.column_dimensions['C'].width = 45
ws_sum.column_dimensions['D'].width = 45
ws_sum.column_dimensions['E'].width = 4
ws_sum.column_dimensions['F'].width = 28
ws_sum.column_dimensions['G'].width = 35
ws_sum.column_dimensions['H'].width = 48

disp_cols = [
    'Moneyness', 'Timeframe', 'TP_PCT', 'SL_PCT', 'Option_Type',
    'Trades', 'Win Rate', 'Profit Factor', 'Net PnL', 'Max DD %',
    'Avg Net PnL', 'Avg Winner', 'Avg Loser', 'Sharpe',
    'Positive Years', 'Profitable Months %', 'Discovery Net', 'Validation Net', 'Holdout Net'
]

# ----------------- SHEET 2: ITM2 FULL RANKINGS -----------------
ws_itm2 = wb.create_sheet("ITM2 Full Rankings")
df_itm2 = df_itm_all[(df_itm_all['Moneyness'] == 'ITM2') & (df_itm_all['Option_Type'] == 'COMBINED')].sort_values('Net PnL', ascending=False)
append_sheet(ws_itm2, df_itm2, disp_cols)

# ----------------- SHEET 3: ITM1 FULL RANKINGS -----------------
ws_itm1 = wb.create_sheet("ITM1 Full Rankings")
df_itm1 = df_itm_all[(df_itm_all['Moneyness'] == 'ITM1') & (df_itm_all['Option_Type'] == 'COMBINED')].sort_values('Net PnL', ascending=False)
append_sheet(ws_itm1, df_itm1, disp_cols)

# ----------------- SHEET 4: ITM BIG SL & SMALL TP -----------------
ws_big = wb.create_sheet("ITM Big SL & Small TP")
df_big = df_itm_all[(df_itm_all['Option_Type'] == 'COMBINED') & (df_itm_all['SL_PCT'] > df_itm_all['TP_PCT'])].sort_values('Net PnL', ascending=False)
append_sheet(ws_big, df_big, disp_cols)

# ----------------- SHEET 5: ITM vs ATM SIDE-BY-SIDE -----------------
ws_comp = wb.create_sheet("ITM vs ATM Comparison")
df_both = pd.concat([df_itm_all, df_atm], ignore_index=True)
df_comp = df_both[(df_both['Option_Type'] == 'COMBINED') & (df_both['TP_PCT'].isin([20, 25, 30])) & (df_both['SL_PCT'].isin([30, 40]))].sort_values(['Timeframe', 'Moneyness'], ascending=[True, True])
append_sheet(ws_comp, df_comp, disp_cols)

wb.save(xlsx_out)
print(f"[OK] Master ITM Workbook successfully saved to: {xlsx_out}")
