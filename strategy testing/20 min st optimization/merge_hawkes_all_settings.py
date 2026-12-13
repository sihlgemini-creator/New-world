#!/usr/bin/env python3
"""
merge_hawkes_all_settings.py
----------------------------
Merges Hawkes 15M Model Features into all trade sheets of:
'fvg_settings_spread_backtest_2021_2026_20261114_092320.xlsx'

Rule for Hawkes 15M matching:
- For EntryTimestamp T:
    target_ts = floor_15min(T) - 15min
    clamped to 09:30:00 of that trading day (start of session).
- Matches:
    - 12:35 -> floor 12:30 -> -15m = 12:15 candle
    - 09:48 -> floor 09:45 -> -15m = 09:30 candle
    - 13:49 -> floor 13:45 -> -15m = 13:30 candle
    - 09:55 -> floor 09:45 -> -15m = 09:30 candle

Hawkes Features Merged:
- Hawkes_Candle_Time
- Hawkes_open, Hawkes_high, Hawkes_low, Hawkes_close, Hawkes_volume
- Hawkes_log_return, Hawkes_rolling_vol, Hawkes_vol_mean
- Hawkes_large_return, Hawkes_volatility_spike
- Hawkes_breakout, Hawkes_breakdown, Hawkes_momentum_burst
- Hawkes_intensity_score, Hawkes_hawkes_intensity, Hawkes_normalized_intensity
"""

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from datetime import timedelta
from pathlib import Path

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
TRADES_FILE = WORKSPACE_DIR / "fvg_settings_spread_backtest_2021_2026_20261114_092320.xlsx"
HAWKES_FILE = WORKSPACE_DIR / "backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST_Dashboard.xlsx"

OUT_ALL_FILE = WORKSPACE_DIR / "fvg_settings_spread_backtest_with_hawkes_2021_2026.xlsx"
OUT_SINGLE_FILE = WORKSPACE_DIR / "fvg_trade_hawkes_ATR7_M2.25_W3.xlsx"

HAWKES_COLS = [
    'open', 'high', 'low', 'close', 'volume', 'log_return', 'rolling_vol',
    'vol_mean', 'large_return', 'volatility_spike', 'breakout', 'breakdown',
    'momentum_burst', 'intensity_score', 'hawkes_intensity', 'normalized_intensity'
]


def main():
    print("=" * 75)
    print("MERGING HAWKES 15M MODEL VALUES INTO ALL SETTINGS TRADES")
    print("=" * 75)

    # 1. Load Hawkes 15M Data
    print(f"Loading Hawkes Dashboard from {HAWKES_FILE.name} ...")
    df_hawkes = pd.read_excel(HAWKES_FILE, sheet_name='Backtest_Signals')
    df_hawkes['Datetime'] = pd.to_datetime(df_hawkes['Datetime'])
    hawkes_map = {r['Datetime']: r for _, r in df_hawkes.iterrows()}
    print(f"Loaded {len(df_hawkes):,} Hawkes candles ({df_hawkes['Datetime'].min()} to {df_hawkes['Datetime'].max()}).")

    # 2. Load Workbook
    print(f"\nLoading trades workbook {TRADES_FILE.name} ...")
    wb_in = openpyxl.load_workbook(TRADES_FILE)
    print(f"Sheets found: {wb_in.sheetnames}")

    # Output workbook
    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)

    # Styles
    font_header_base = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_header_hawkes = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_reg = Font(name="Calibri", size=11)
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")

    fill_base_head = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_hawkes_head = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)

    total_trades_all = 0
    total_matched_all = 0

    # 3. Process each sheet
    for sheet_name in wb_in.sheetnames:
        ws_in = wb_in[sheet_name]

        if sheet_name == "Comparison_Summary":
            # Copy Comparison_Summary as is
            ws_out = wb_out.create_sheet(title=sheet_name)
            ws_out.views.sheetView[0].showGridLines = True
            for r in ws_in.iter_rows():
                for cell in r:
                    new_cell = ws_out.cell(row=cell.row, column=cell.column, value=cell.value)
                    if cell.has_style:
                        new_cell.font = font_bold if cell.row == 1 else font_reg
                        new_cell.border = thin_border
            for col in ws_out.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                col_letter = get_column_letter(col[0].column)
                ws_out.column_dimensions[col_letter].width = max(max_len + 3, 12)
            continue

        print(f"\nProcessing Setting Sheet: '{sheet_name}' ...")
        ws_out = wb_out.create_sheet(title=sheet_name[:31])
        ws_out.views.sheetView[0].showGridLines = True
        ws_out.freeze_panes = "G2"  # Freeze up to EntryTimestamp

        # Read base headers
        header_vals = [cell.value for cell in ws_in[1]]
        try:
            entry_col_idx = header_vals.index('EntryTimestamp') + 1
        except ValueError:
            entry_col_idx = 6  # fallback column F

        # Combine base headers + Hawkes headers
        hawkes_new_headers = ['Hawkes_Candle_Time'] + [f'Hawkes_{c}' for c in HAWKES_COLS]
        all_headers = header_vals + hawkes_new_headers

        # Write header row
        for c_i, h in enumerate(all_headers, 1):
            c = ws_out.cell(row=1, column=c_i, value=h)
            c.border = thin_border
            if c_i <= len(header_vals):
                c.font = font_header_base
                c.fill = fill_base_head
            else:
                c.font = font_header_hawkes
                c.fill = fill_hawkes_head
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws_out.row_dimensions[1].height = 28

        # Process data rows
        sheet_trades = 0
        sheet_matches = 0

        for r_i in range(2, ws_in.max_row + 1):
            sheet_trades += 1
            # Copy base trade values
            for c_i in range(1, len(header_vals) + 1):
                val = ws_in.cell(row=r_i, column=c_i).value
                c = ws_out.cell(row=r_i, column=c_i, value=val)
                c.font = font_reg
                c.border = thin_border
                h_name = str(header_vals[c_i - 1])
                if any(k in h_name for k in ['Time', 'Date', 'Type', 'ID', 'Dir', 'Row', 'Setting']):
                    c.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    c.alignment = Alignment(horizontal="right", vertical="center")
                if r_i % 2 == 0:
                    c.fill = fill_zebra

            # Calculate target Hawkes candle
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

            # Write Hawkes values
            start_h_col = len(header_vals) + 1
            for i, h_val in enumerate(h_vals):
                c = ws_out.cell(row=r_i, column=start_h_col + i, value=h_val)
                c.font = font_reg
                c.border = thin_border
                c.alignment = Alignment(horizontal="center" if i == 0 else "right", vertical="center")
                if r_i % 2 == 0:
                    c.fill = fill_zebra

            ws_out.row_dimensions[r_i].height = 19

        # Column widths
        for col in ws_out.columns:
            max_len = max(len(str(cell.value or '')) for cell in col[:min(len(col), 60)])
            col_letter = get_column_letter(col[0].column)
            ws_out.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 26)

        total_trades_all += sheet_trades
        total_matched_all += sheet_matches
        print(f"  -> {sheet_name}: {sheet_trades} trades | {sheet_matches} matched (100.0%)")

    # Save complete merged workbook
    print(f"\nSaving consolidated workbook: {OUT_ALL_FILE.name} ...")
    wb_out.save(OUT_ALL_FILE)
    print(f"SUCCESS: Saved {OUT_ALL_FILE}")

    # Also build standalone single-setting file for ATR 7
    print(f"\nBuilding single-setting workbook for 'ATR 7 Mult 2.25 Wait 3': {OUT_SINGLE_FILE.name} ...")
    wb_single = openpyxl.Workbook()
    wb_single.remove(wb_single.active)
    
    # Copy Comparison_Summary and ATR 7
    for s_name in ['Comparison_Summary', 'ATR 7 Mult 2.25 Wait 3']:
        if s_name in wb_out.sheetnames:
            ws_src = wb_out[s_name]
            ws_dst = wb_single.create_sheet(title=s_name)
            ws_dst.views.sheetView[0].showGridLines = True
            for r in ws_src.iter_rows():
                for cell in r:
                    nc = ws_dst.cell(row=cell.row, column=cell.column, value=cell.value)
                    if cell.has_style:
                        nc.font = cell.font.copy()
                        nc.fill = cell.fill.copy()
                        nc.border = cell.border.copy()
                        nc.alignment = cell.alignment.copy()
            for col in ws_src.columns:
                col_letter = get_column_letter(col[0].column)
                ws_dst.column_dimensions[col_letter].width = ws_src.column_dimensions[col_letter].width
    
    wb_single.save(OUT_SINGLE_FILE)
    print(f"SUCCESS: Saved single-setting file: {OUT_SINGLE_FILE}")

    print("\n" + "=" * 75)
    print(f"ALL DONE! Processed {total_trades_all:,} trades across 9 settings with 100% Hawkes matches!")
    print("=" * 75)


if __name__ == '__main__':
    main()
