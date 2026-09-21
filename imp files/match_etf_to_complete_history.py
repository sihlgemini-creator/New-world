"""Add ETF trade match columns to Complete_History sheet.

Matches each option trade row's Date against ETF trade entry dates and
actual exit dates (same-day only) from the 'etf trades of 5 lakhs ' sheet,
and writes: ETF_Match, ETF_Asset, ETF_Entry_Date, ETF_Entry_Price.
"""
import shutil
from datetime import datetime

import openpyxl
from openpyxl.utils import get_column_letter

FILE = "passive and bullbear almost final file for tardesa p&L and model.xlsx"
OUT = "passive and bullbear almost final file for tardesa p&L and model_WITH_ETF_MATCH.xlsx"

wb = openpyxl.load_workbook(FILE)  # keep formulas

# --- collect ETF trades ---
ws_etf = wb["etf trades of 5 lakhs "]
etf_trades = []
for r in ws_etf.iter_rows(min_row=2, values_only=True):
    if r[0] is None:
        continue
    etf_trades.append({
        "entry_dt": r[0],
        "asset": r[1],
        "entry_price": r[2],
        "actual_exit_dt": r[8],
    })
print(f"ETF trades loaded: {len(etf_trades)}")

entry_map = {}
exit_map = {}
for t in etf_trades:
    d = t["entry_dt"].date() if hasattr(t["entry_dt"], "date") else t["entry_dt"]
    entry_map.setdefault(d, []).append(t)
    if t["actual_exit_dt"] is not None:
        xd = t["actual_exit_dt"].date() if hasattr(t["actual_exit_dt"], "date") else t["actual_exit_dt"]
        exit_map.setdefault(xd, []).append(t)

# --- match Complete_History rows ---
ws = wb["Complete_History"]
DATE_COL = 3  # column C = Date
first_new_col = ws.max_column + 1
headers = ["ETF_Match", "ETF_Asset", "ETF_Entry_Date", "ETF_Entry_Price"]

# copy header style from the last existing header cell
from copy import copy
ref_hdr = ws.cell(row=1, column=ws.max_column)
for i, h in enumerate(headers):
    c = ws.cell(row=1, column=first_new_col + i, value=h)
    c.font = copy(ref_hdr.font)
    c.fill = copy(ref_hdr.fill)
    c.border = copy(ref_hdr.border)
    c.alignment = copy(ref_hdr.alignment)

n_entry = n_exit = n_both = 0
for row in range(2, ws.max_row + 1):
    v = ws.cell(row=row, column=DATE_COL).value
    if v is None:
        continue
    d = v.date() if hasattr(v, "date") else v

    entries = entry_map.get(d, [])
    exits = exit_map.get(d, [])
    if not entries and not exits:
        continue

    if entries and exits:
        match_type = "Same Day (Entry+Exit)"
        n_both += 1
    elif entries:
        match_type = "Same Day (Entry)"
        n_entry += 1
    else:
        match_type = "Same Day (Exit)"
        n_exit += 1

    matched = [(t, "Entry") for t in entries] + [(t, "Exit") for t in exits]
    assets = ", ".join(f"{t['asset']} ({role})" for t, role in matched)
    entry_dates = ", ".join(str(t["entry_dt"].date()) for t, _ in matched)
    entry_prices = ", ".join(str(t["entry_price"]) for t, _ in matched)

    ws.cell(row=row, column=first_new_col, value=match_type)
    ws.cell(row=row, column=first_new_col + 1, value=assets)
    ws.cell(row=row, column=first_new_col + 2, value=entry_dates)
    ws.cell(row=row, column=first_new_col + 3, value=entry_prices)

print(f"matched rows: entry-only={n_entry}, exit-only={n_exit}, entry+exit={n_both}, total={n_entry + n_exit + n_both}")

wb.save(OUT)
print(f"saved: {OUT}")
print(f"new columns at {get_column_letter(first_new_col)}:{get_column_letter(first_new_col + 3)}")
