#!/usr/bin/env python3
"""
add_raw_exit_signals.py
-----------------------
Integrates Raw Exit Signals from '20 min raw signals.xlsx' into:
1. 'fvg_trades_with_3point_spread_triggers.xlsx' (all 9 setting sheets + All Trades Consolidated)
2. 'fvg_trades_with_3point_spread_triggers.csv'
3. 'fvg_triggered_trades_only_by_setting_2021_2026.xlsx'

Matching Logic:
- Column D: Signal_Direction (BUY / SELL)
- Column E: Confirmation_Time
- Column T: Execution_Time
- Anchor: Execution_Time if trade was executed, else Confirmation_Time
- Find first reversal raw signal strictly after Anchor where:
    - If trade is BUY  -> Type == 'Entry short' (SELL / Bearish FVG)
    - If trade is SELL -> Type == 'Entry long'  (BUY  / Bullish FVG)
- Adds columns:
    - Raw_Exit_Time
    - Exit_Signal_Direction
    - Exit_Raw_Signal
    - Raw_Exit_Price
    - Duration_To_Raw_Exit_Hours
"""

import sys
import time
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
RAW_SIGNALS_FILE = WORKSPACE_DIR / "20 min raw signals.xlsx"
TRADES_XLSX = WORKSPACE_DIR / "fvg_trades_with_3point_spread_triggers.xlsx"
TRADES_CSV = WORKSPACE_DIR / "fvg_trades_with_3point_spread_triggers.csv"
TRIGGERED_XLSX = WORKSPACE_DIR / "fvg_triggered_trades_only_by_setting_2021_2026.xlsx"


def main():
    print("=" * 75)
    print("ADDING RAW EXIT SIGNALS TO FVG TRADES WORKBOOK")
    print("=" * 75)

    # 1. Load Raw Signals
    print(f"Loading raw signals from {RAW_SIGNALS_FILE} ...")
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['raw_dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('raw_dt').reset_index(drop=True)
    print(f"Loaded {len(raw_df):,} raw signals ({raw_df['raw_dt'].min()} to {raw_df['raw_dt'].max()}).")

    # Pre-split BUY and SELL raw signals for ultra-fast binary / search lookups
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['raw_dt', 'dir', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['raw_dt', 'dir', 'Signal', 'Price']].reset_index(drop=True)

    def find_raw_exit(sig_dir: str, conf_time, exec_time):
        s_dir = str(sig_dir).strip().upper()
        opp_dir = 'SELL' if s_dir == 'BUY' else 'BUY'
        target_df = raw_sell if s_dir == 'BUY' else raw_buy

        # Anchor is Execution_Time if available, else Confirmation_Time
        anchor = None
        if pd.notnull(exec_time) and str(exec_time).strip() not in ['', 'nan', 'None']:
            try:
                anchor = pd.to_datetime(exec_time)
            except Exception:
                anchor = None

        if anchor is None and pd.notnull(conf_time) and str(conf_time).strip() not in ['', 'nan', 'None']:
            try:
                anchor = pd.to_datetime(conf_time)
            except Exception:
                anchor = None

        if anchor is None:
            return '', '', '', np.nan, np.nan

        # Search next opposite raw signal strictly after anchor
        m = target_df[target_df['raw_dt'] > anchor].head(1)
        if not m.empty:
            exit_t = m['raw_dt'].iloc[0]
            exit_sig = m['Signal'].iloc[0]
            exit_price = round(float(m['Price'].iloc[0]), 2)
            dur_hours = round((exit_t - anchor).total_seconds() / 3600.0, 1)
            return str(exit_t), opp_dir, str(exit_sig), exit_price, dur_hours
        else:
            return '', opp_dir, '', np.nan, np.nan

    # 2. Update CSV
    print(f"\nUpdating consolidated CSV {TRADES_CSV} ...")
    df_all = pd.read_csv(TRADES_CSV)

    ex_times = []
    ex_dirs = []
    ex_sigs = []
    ex_prices = []
    ex_durs = []

    for _, row in df_all.iterrows():
        e_t, e_d, e_s, e_p, e_dur = find_raw_exit(
            row['Signal_Direction'],
            row['Confirmation_Time'],
            row.get('Execution_Time', np.nan)
        )
        ex_times.append(e_t)
        ex_dirs.append(e_d)
        ex_sigs.append(e_s)
        ex_prices.append(e_p)
        ex_durs.append(e_dur)

    df_all['Raw_Exit_Time'] = ex_times
    df_all['Exit_Signal_Direction'] = ex_dirs
    df_all['Exit_Raw_Signal'] = ex_sigs
    df_all['Raw_Exit_Price'] = ex_prices
    df_all['Duration_To_Raw_Exit_Hours'] = ex_durs

    df_all.to_csv(TRADES_CSV, index=False)
    print(f"Saved {len(df_all):,} updated rows to CSV.")

    # 3. Update Multi-Tab Workbook fvg_trades_with_3point_spread_triggers.xlsx
    print(f"\nUpdating Multi-Tab Excel Workbook {TRADES_XLSX} ...")
    wb = openpyxl.load_workbook(TRADES_XLSX)

    font_header = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_reg = Font(name="Calibri", size=11)
    fill_blue_head = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)

    new_cols = [
        "Raw_Exit_Time", "Exit_Signal_Direction", "Exit_Raw_Signal", "Raw_Exit_Price", "Duration_To_Raw_Exit_Hours"
    ]

    for sheet_name in wb.sheetnames:
        if sheet_name == "Summary":
            continue
        ws = wb[sheet_name]
        print(f"  -> Updating sheet '{sheet_name}' ({ws.max_row - 1} rows)...")

        # Find existing column headers
        header_row = [cell.value for cell in ws[1]]
        try:
            col_d_idx = header_row.index('Signal_Direction') + 1
            col_e_idx = header_row.index('Confirmation_Time') + 1
            col_t_idx = header_row.index('Execution_Time') + 1
        except ValueError as ve:
            print(f"     Warning: Columns not found in {sheet_name}: {ve}")
            continue

        start_col = len(header_row) + 1
        # Add new headers
        for i, h in enumerate(new_cols):
            c = ws.cell(row=1, column=start_col + i, value=h)
            c.font = font_header
            c.fill = fill_blue_head
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = thin_border

        # Populate rows
        for r in range(2, ws.max_row + 1):
            s_dir = ws.cell(row=r, column=col_d_idx).value
            conf_t = ws.cell(row=r, column=col_e_idx).value
            exec_t = ws.cell(row=r, column=col_t_idx).value

            e_t, e_d, e_s, e_p, e_dur = find_raw_exit(s_dir, conf_t, exec_t)
            vals = [e_t, e_d, e_s, e_p, e_dur]

            for i, val in enumerate(vals):
                c = ws.cell(row=r, column=start_col + i, value=val if val != '' else None)
                c.font = font_reg
                c.border = thin_border
                c.alignment = Alignment(horizontal="center" if i < 3 else "right", vertical="center")
                if r % 2 == 0:
                    c.fill = fill_zebra

        # Auto-width for new columns
        for col_idx in range(start_col, start_col + len(new_cols)):
            col_letter = get_column_letter(col_idx)
            max_len = max(len(str(ws.cell(row=r, column=col_idx).value or '')) for r in range(1, min(ws.max_row + 1, 100)))
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 28)

    wb.save(TRADES_XLSX)
    print(f"Saved {TRADES_XLSX} cleanly!")

    # 4. Also update fvg_triggered_trades_only_by_setting_2021_2026.xlsx
    if TRIGGERED_XLSX.exists():
        print(f"\nUpdating Triggered-only Workbook {TRIGGERED_XLSX} ...")
        wb_trig = openpyxl.load_workbook(TRIGGERED_XLSX)
        for sheet_name in wb_trig.sheetnames:
            ws = wb_trig[sheet_name]
            header_row = [cell.value for cell in ws[1]]
            try:
                col_d_idx = header_row.index('Signal_Direction') + 1
                col_e_idx = header_row.index('Confirmation_Time') + 1
                col_t_idx = header_row.index('Execution_Time') + 1
            except ValueError:
                continue

            start_col = len(header_row) + 1
            for i, h in enumerate(new_cols):
                c = ws.cell(row=1, column=start_col + i, value=h)
                c.font = font_header
                c.fill = fill_blue_head
                c.alignment = Alignment(horizontal="center", vertical="center")
                c.border = thin_border

            for r in range(2, ws.max_row + 1):
                s_dir = ws.cell(row=r, column=col_d_idx).value
                conf_t = ws.cell(row=r, column=col_e_idx).value
                exec_t = ws.cell(row=r, column=col_t_idx).value

                e_t, e_d, e_s, e_p, e_dur = find_raw_exit(s_dir, conf_t, exec_t)
                vals = [e_t, e_d, e_s, e_p, e_dur]

                for i, val in enumerate(vals):
                    c = ws.cell(row=r, column=start_col + i, value=val if val != '' else None)
                    c.font = font_reg
                    c.border = thin_border
                    c.alignment = Alignment(horizontal="center" if i < 3 else "right", vertical="center")
                    if r % 2 == 0:
                        c.fill = fill_zebra

            for col_idx in range(start_col, start_col + len(new_cols)):
                col_letter = get_column_letter(col_idx)
                max_len = max(len(str(ws.cell(row=r, column=col_idx).value or '')) for r in range(1, min(ws.max_row + 1, 100)))
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 28)

        wb_trig.save(TRIGGERED_XLSX)
        print(f"Saved {TRIGGERED_XLSX} cleanly!")

    print("\n" + "=" * 75)
    print("ALL WORKBOOKS AND CSVs UPDATED WITH RAW EXIT SIGNALS!")
    print("=" * 75)


if __name__ == '__main__':
    main()
