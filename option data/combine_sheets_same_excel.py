"""
Combine Strategy Settings, Trade Ledger, and the Entire Candle-by-Candle EMA Calculations
into the SAME Excel file across different sheets:

1. trades_highlighted_ITM2_TF17_TP25_SL30.xlsx:
   - Sheet 1: Strategy Settings
   - Sheet 2: Trade Ledger (1,125 trades)
   - Sheet 3: Candle EMA Calculations (all 25,947 17m candles with OHLC, EMA9, EMA26, Signals & Actions)

2. trades_highlighted_ATM_TF17_TP25_SL45.xlsx:
   - Sheet 1: Strategy Settings
   - Sheet 2: Trade Ledger (1,133 trades)
   - Sheet 3: Candle EMA Calculations (all 25,961 17m candles with OHLC, EMA9, EMA26, Signals & Actions)
"""

import os
import sys
import csv
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

_BASE = r"e:\option data"

FILES_TO_COMBINE = [
    {
        'target_xlsx': os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.xlsx"),
        'ema_csv': os.path.join(_BASE, "trades_ITM2_TF17_every_candle_ema_calculation.csv"),
        'sheet_title': "Candle EMA Calculations"
    },
    {
        'target_xlsx': os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.xlsx"),
        'ema_csv': os.path.join(_BASE, "trades_ATM_TF17_every_candle_ema_calculation.csv"),
        'sheet_title': "Candle EMA Calculations"
    }
]

hf = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
hfill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
ac = Alignment(horizontal='center', vertical='center')
thin_border = Border(
    left=Side(style='thin', color='E0E0E0'),
    right=Side(style='thin', color='E0E0E0'),
    top=Side(style='thin', color='E0E0E0'),
    bottom=Side(style='thin', color='E0E0E0')
)

signal_sell_fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid') # soft yellow
signal_sell_font = Font(name='Calibri', size=10, bold=True, color='9C6500')

signal_buy_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
signal_buy_font = Font(name='Calibri', size=10, bold=True, color='006100')

entry_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid') # soft blue
entry_font = Font(name='Calibri', size=10, bold=True, color='1F497D')

win_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid') # soft green
win_font = Font(name='Calibri', size=10, bold=True, color='276A3C')

loss_fill = PatternFill(start_color='FCE4D6', end_color='FCE4D6', fill_type='solid') # soft red
loss_font = Font(name='Calibri', size=10, bold=True, color='9C0006')

regular_font = Font(name='Calibri', size=10)


for item in FILES_TO_COMBINE:
    target_xlsx = item['target_xlsx']
    ema_csv = item['ema_csv']
    sheet_title = item['sheet_title']

    print(f"\n[INFO] Processing {target_xlsx}...", flush=True)
    if not os.path.exists(target_xlsx):
        print(f"[ERR] File not found: {target_xlsx}")
        continue
    if not os.path.exists(ema_csv):
        print(f"[ERR] CSV not found: {ema_csv}")
        continue

    wb = openpyxl.load_workbook(target_xlsx)

    # Remove existing sheet if present
    if sheet_title in wb.sheetnames:
        del wb[sheet_title]

    ws = wb.create_sheet(title=sheet_title)

    print(f"  Reading CSV {ema_csv}...", flush=True)
    with open(ema_csv, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
        ws.append(headers)

        # Style header row
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = hf
            cell.fill = hfill
            cell.alignment = ac

        print("  Appending candle rows and applying signal highlights...", flush=True)
        r_idx = 2
        for row in reader:
            # Parse numeric fields
            parsed_row = []
            for val in row:
                if val == "":
                    parsed_row.append(None)
                else:
                    try:
                        parsed_row.append(float(val))
                    except ValueError:
                        parsed_row.append(val)

            ws.append(parsed_row)

            sig = str(row[18]) if len(row) > 18 else ""
            act = str(row[19]) if len(row) > 19 else ""
            res = str(row[27]) if len(row) > 27 else ""

            # Check highlights on key columns
            if "BEARISH_CROSSOVER" in sig:
                ws.cell(row=r_idx, column=19).fill = signal_sell_fill
                ws.cell(row=r_idx, column=19).font = signal_sell_font
            elif "BULLISH_CROSSOVER" in sig:
                ws.cell(row=r_idx, column=19).fill = signal_buy_fill
                ws.cell(row=r_idx, column=19).font = signal_buy_font

            if "ENTRY_FILLED" in act:
                ws.cell(row=r_idx, column=20).fill = entry_fill
                ws.cell(row=r_idx, column=20).font = entry_font
            elif "EXIT_COVERED" in act:
                if res == 'WIN':
                    ws.cell(row=r_idx, column=20).fill = win_fill
                    ws.cell(row=r_idx, column=20).font = win_font
                    ws.cell(row=r_idx, column=27).fill = win_fill
                    ws.cell(row=r_idx, column=27).font = win_font
                elif res == 'LOSS':
                    ws.cell(row=r_idx, column=20).fill = loss_fill
                    ws.cell(row=r_idx, column=20).font = loss_font
                    ws.cell(row=r_idx, column=27).fill = loss_fill
                    ws.cell(row=r_idx, column=27).font = loss_font

            r_idx += 1

    print("  Auto-adjusting column widths...", flush=True)
    # Define sensible default widths
    col_widths = {
        'A': 12, 'B': 10, 'C': 12, 'D': 28, 'E': 10, 'F': 12,
        'G': 12, 'H': 14, 'I': 16, 'J': 10, 'K': 10, 'L': 10, 'M': 10,
        'N': 13, 'O': 13, 'P': 13, 'Q': 13, 'R': 13, 'S': 32, 'T': 34,
        'U': 16, 'V': 18, 'W': 16, 'X': 16, 'Y': 16, 'Z': 22, 'AA': 16, 'AB': 14
    }
    for col_letter, width in col_widths.items():
        ws.column_dimensions[col_letter].width = width

    # Reorder sheet names if necessary so it's [Strategy Settings, Trade Ledger, Candle EMA Calculations]
    sheet_order = ["Strategy Settings", wb.sheetnames[1], "Candle EMA Calculations"]
    wb._sheets = [wb[s] for s in sheet_order if s in wb.sheetnames]

    print(f"  Saving updated workbook {target_xlsx}...", flush=True)
    wb.save(target_xlsx)
    print(f"[OK] Complete! Sheets in {os.path.basename(target_xlsx)}: {wb.sheetnames}")

print("\n[ALL FINISHED] Strategy Settings, Trade Ledger, and Candle EMA Calculations are now all in the SAME file!")
