#!/usr/bin/env python3
"""
build_proper_settings_workbooks.py
-----------------------------------
Creates two clean, beautifully formatted Excel workbooks with:
Different Settings in Different Sheets:

Workbook 1: fvg_trades_proper_by_setting_2021_2026.xlsx (All trades, proper columns)
Workbook 2: fvg_executed_trades_proper_by_setting_2021_2026.xlsx (Only executed/triggered trades)

Columns prioritized cleanly:
1. Trade_ID
2. Signal_Direction (Col D)
3. Confirmation_Time (Col E)
4. Entry_Execution_Time (Col T)
5. Entry_Spread_Price
6. Raw_Exit_Time
7. Exit_Signal_Direction
8. Exit_Raw_Signal
9. Raw_Exit_Price
10. Duration_To_Raw_Exit_Hours
11. Expiry
12. Spread_Type
13. Sell_Strike
14. Sell_Delta
15. Buy_Strike
16. Buy_Delta
17. Initial_Spread_Open
18. Trigger_Time
19. Time_To_Trigger_Minutes
20. Execution_Status
"""

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import numpy as np
from pathlib import Path

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
CSV_PATH = WORKSPACE_DIR / "fvg_trades_with_3point_spread_triggers.csv"
OUT_ALL_XLSX = WORKSPACE_DIR / "fvg_trades_proper_by_setting_2021_2026.xlsx"
OUT_EXEC_XLSX = WORKSPACE_DIR / "fvg_executed_trades_proper_by_setting_2021_2026.xlsx"

SETTINGS_MAP = {
    'ST_ATR7_M2.25_W3': 'ATR 7 Mult 2.25 Wait 3',
    'ST_ATR11_M3.75_W5': 'ATR 11 Mult 3.75 Wait 5',
    'ST_ATR13_M3.75_W3': 'ATR 13 Mult 3.75 Wait 3',
    'ST_ATR14_M1.75_W4': 'ATR 14 Mult 1.75 Wait 4',
    'ST_ATR14_M2.5_W5': 'ATR 14 Mult 2.50 Wait 5',
    'ST_ATR14_M3.25_W6': 'ATR 14 Mult 3.25 Wait 6',
    'ST_ATR17_M2.25_W4': 'ATR 17 Mult 2.25 Wait 4',
    'ST_ATR20_M3.5_W5': 'ATR 20 Mult 3.50 Wait 5',
    'ST_ATR21_M3.25_W5': 'ATR 21 Mult 3.25 Wait 5'
}

PROPER_COLUMNS = [
    ('Trade_ID', 'Trade ID'),
    ('Signal_Direction', 'Signal Direction (Col D)'),
    ('Confirmation_Time', 'Confirmation Time (Col E)'),
    ('Execution_Time', 'Entry Execution Time (Col T)'),
    ('Execution_Spread_Open', 'Entry Spread Price'),
    ('Raw_Exit_Time', 'Raw Exit Time'),
    ('Exit_Signal_Direction', 'Exit Direction'),
    ('Exit_Raw_Signal', 'Exit Raw Signal'),
    ('Raw_Exit_Price', 'Raw Exit Spot Price'),
    ('Duration_To_Raw_Exit_Hours', 'Trade Duration (Hours)'),
    ('Expiry', 'Weekly Expiry'),
    ('Spread_Type', 'Spread Type'),
    ('Sell_Strike', 'Sell Strike (~0.35d)'),
    ('Sell_Delta', 'Sell Delta'),
    ('Buy_Strike', 'Buy Strike (~0.15d)'),
    ('Buy_Delta', 'Buy Delta'),
    ('Initial_Spread_Open', 'Initial Spread Open'),
    ('Trigger_Time', '3pt Trigger Time'),
    ('Time_To_Trigger_Minutes', 'Minutes to Trigger'),
    ('Execution_Status', 'Execution Status')
]


def build_workbook(df: pd.DataFrame, out_path: Path, title_desc: str, only_triggered: bool = False):
    print(f"\nBuilding workbook: {out_path.name} ({'TRIGGERED ONLY' if only_triggered else 'ALL TRADES'})...")
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # Styles
    font_header = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")
    font_subtitle = Font(name="Calibri", size=10, italic=True, color="555555")
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_reg = Font(name="Calibri", size=11)

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_green = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)

    # 1. Summary Sheet
    ws_sum = wb.create_sheet(title="Summary")
    ws_sum.views.sheetView[0].showGridLines = True

    ws_sum["A1"] = f"FVG SUPERTREND CREDIT SPREAD BACKTEST - {title_desc.upper()}"
    ws_sum["A1"].font = font_title
    ws_sum["A2"] = "Different Settings in Separate Tabs | 0.35 & 0.15 Delta Credit Spreads | 3pt Decay Trigger | Raw Signals Exit"
    ws_sum["A2"].font = font_subtitle

    sum_headers = [
        "Setting Tab Name", "ATR", "Mult", "Wait", "Total Trades",
        "Triggered Trades", "Expired (No 3pt)", "Execution Rate %",
        "Avg Mins to Trigger", "Avg Trade Duration (Hours)", "BUY Trades (PE)", "SELL Trades (CE)"
    ]

    for col_i, h in enumerate(sum_headers, 1):
        cell = ws_sum.cell(row=4, column=col_i, value=h)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border
    ws_sum.row_dimensions[4].height = 26

    row_idx = 5
    for s_code, s_name in SETTINGS_MAP.items():
        sub = df[df['Setting_Name'] == s_code]
        tot = len(sub)
        trig = len(sub[sub['Execution_Status'] == 'TRIGGERED'])
        exp = len(sub[sub['Execution_Status'] == 'EXPIRED'])
        rate = (trig / (trig + exp) * 100) if (trig + exp) > 0 else (100.0 if only_triggered and tot > 0 else 0.0)

        trig_sub = sub[sub['Execution_Status'] == 'TRIGGERED']
        avg_trig_m = round(trig_sub['Time_To_Trigger_Minutes'].mean(), 1) if not trig_sub.empty and pd.notnull(trig_sub['Time_To_Trigger_Minutes'].mean()) else 0.0
        avg_dur_h = round(sub['Duration_To_Raw_Exit_Hours'].mean(), 1) if not sub.empty and pd.notnull(sub['Duration_To_Raw_Exit_Hours'].mean()) else 0.0

        bull = len(sub[sub['Signal_Direction'] == 'BUY'])
        bear = len(sub[sub['Signal_Direction'] == 'SELL'])

        atr = sub['ATR_Length'].iloc[0] if 'ATR_Length' in sub and not sub.empty else ''
        mult = sub['Multiplier'].iloc[0] if 'Multiplier' in sub and not sub.empty else ''
        wait = sub['Wait_Candles'].iloc[0] if 'Wait_Candles' in sub and not sub.empty else ''

        row_vals = [s_name, atr, mult, wait, tot, trig, exp, round(rate, 2), avg_trig_m, avg_dur_h, bull, bear]
        for c_i, val in enumerate(row_vals, 1):
            c = ws_sum.cell(row=row_idx, column=c_i, value=val)
            c.font = font_reg
            c.border = thin_border
            c.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center")
            if row_idx % 2 == 0:
                c.fill = fill_zebra
        ws_sum.row_dimensions[row_idx].height = 20
        row_idx += 1

    # Total Row in Summary
    tot_all = len(df)
    tot_trig = len(df[df['Execution_Status'] == 'TRIGGERED'])
    tot_exp = len(df[df['Execution_Status'] == 'EXPIRED'])
    tot_rate = (tot_trig / (tot_trig + tot_exp) * 100) if (tot_trig + tot_exp) > 0 else (100.0 if only_triggered else 0.0)
    all_trig_sub = df[df['Execution_Status'] == 'TRIGGERED']
    tot_avg_trig_m = round(all_trig_sub['Time_To_Trigger_Minutes'].mean(), 1) if not all_trig_sub.empty else 0.0
    tot_avg_dur_h = round(df['Duration_To_Raw_Exit_Hours'].mean(), 1) if not df.empty else 0.0
    tot_bull = len(df[df['Signal_Direction'] == 'BUY'])
    tot_bear = len(df[df['Signal_Direction'] == 'SELL'])

    tot_vals = ["ALL SETTINGS CONSOLIDATED", "-", "-", "-", tot_all, tot_trig, tot_exp, round(tot_rate, 2), tot_avg_trig_m, tot_avg_dur_h, tot_bull, tot_bear]
    for c_i, val in enumerate(tot_vals, 1):
        c = ws_sum.cell(row=row_idx, column=c_i, value=val)
        c.font = font_bold
        c.fill = fill_green
        c.border = thin_border
        c.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center")
    ws_sum.row_dimensions[row_idx].height = 22

    for col in ws_sum.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # 2. Individual Setting Sheets
    for s_code, s_name in SETTINGS_MAP.items():
        sub_df = df[df['Setting_Name'] == s_code].copy()
        if sub_df.empty:
            continue

        ws = wb.create_sheet(title=s_name[:31])
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "E2"  # Freeze up to Confirmation Time

        # Headers
        for col_i, (_, display_name) in enumerate(PROPER_COLUMNS, 1):
            cell = ws.cell(row=1, column=col_i, value=display_name)
            cell.font = font_header
            cell.fill = fill_blue
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
        ws.row_dimensions[1].height = 28

        # Data Rows
        for r_i, (_, row_data) in enumerate(sub_df.iterrows(), 2):
            for c_i, (raw_col, _) in enumerate(PROPER_COLUMNS, 1):
                val = row_data.get(raw_col, '')
                if pd.isna(val) or str(val).strip() in ['nan', 'None']:
                    val = ''
                c = ws.cell(row=r_i, column=c_i, value=val)
                c.font = font_reg
                c.border = thin_border

                # Alignment
                if any(k in raw_col for k in ['Time', 'Direction', 'Status', 'Type', 'ID', 'Signal']):
                    c.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    c.alignment = Alignment(horizontal="right", vertical="center")

                if r_i % 2 == 0:
                    c.fill = fill_zebra
            ws.row_dimensions[r_i].height = 19

        # Column Widths
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 28)

    # 3. Consolidated Sheet
    ws_all = wb.create_sheet(title="All Trades Consolidated")
    ws_all.views.sheetView[0].showGridLines = True
    ws_all.freeze_panes = "E2"

    for col_i, (_, display_name) in enumerate(PROPER_COLUMNS, 1):
        cell = ws_all.cell(row=1, column=col_i, value=display_name)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
    ws_all.row_dimensions[1].height = 28

    for r_i, (_, row_data) in enumerate(df.iterrows(), 2):
        for c_i, (raw_col, _) in enumerate(PROPER_COLUMNS, 1):
            val = row_data.get(raw_col, '')
            if pd.isna(val) or str(val).strip() in ['nan', 'None']:
                val = ''
            c = ws_all.cell(row=r_i, column=c_i, value=val)
            c.font = font_reg
            c.border = thin_border
            if any(k in raw_col for k in ['Time', 'Direction', 'Status', 'Type', 'ID', 'Signal']):
                c.alignment = Alignment(horizontal="center", vertical="center")
            else:
                c.alignment = Alignment(horizontal="right", vertical="center")
            if r_i % 2 == 0:
                c.fill = fill_zebra
        ws_all.row_dimensions[r_i].height = 19

    for col in ws_all.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_all.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 28)

    wb.save(out_path)
    print(f"SUCCESS: Saved {out_path.name} cleanly with {len(wb.sheetnames)} sheets!")


def main():
    print("=" * 75)
    print("CREATING PROPER SETTINGS-IN-SHEETS WORKBOOKS")
    print("=" * 75)

    df_all = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df_all):,} total trades from {CSV_PATH.name}.")

    # Workbook 1: All trades across all 9 settings
    build_workbook(df_all, OUT_ALL_XLSX, "All Signals & Executed Trades", only_triggered=False)

    # Workbook 2: Only Triggered / Executed Trades (where 3pt decay actually executed)
    df_exec = df_all[df_all['Execution_Status'] == 'TRIGGERED'].copy()
    build_workbook(df_exec, OUT_EXEC_XLSX, "Executed Trades Only (3pt Decay Triggered)", only_triggered=True)

    print("\n" + "=" * 75)
    print("ALL WORKBOOKS BUILT SUCCESSFULLY!")
    print(f"1. {OUT_ALL_XLSX}")
    print(f"2. {OUT_EXEC_XLSX}")
    print("=" * 75)


if __name__ == '__main__':
    main()
