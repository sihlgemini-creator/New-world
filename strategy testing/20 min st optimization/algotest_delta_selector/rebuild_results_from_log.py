#!/usr/bin/env python3
"""
rebuild_results_from_log.py

Recovery tool: the 13.4h full run completed all 1,651 signals but the final
Excel saves failed (C: drive 100% full -> 'No space left on device'), leaving
22-byte corrupt output files. The run log contains every selection, so this
script rebuilds the complete results without re-running the browser.

Parses full_run_log.txt -> ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx,
Processing_Log.xlsx, Summary_Report.txt.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
LOG = BASE / "full_run_log.txt"

SELL_TARGET, BUY_TARGET = 0.35, 0.15

ROW_RE   = re.compile(r"Row (\d+)/\d+: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| (\w+) \| (CE|PE)")
EXP_TGT  = re.compile(r"Selecting expiry tab: (\d{2} [A-Z]{3})")
EXP_SEL  = re.compile(r"selected=(\d{2} [A-Z]{3} \(\d+d\))")
VALID_RE = re.compile(r"State validated: (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})")
SELL_RE  = re.compile(r"SELL ~[\d.]+ : Strike=(\d+)  Delta=([-\d.]+)  Premium=([\d.]+)")
BUY_RE   = re.compile(r"BUY  ~[\d.]+ : Strike=(\d+)  Delta=([-\d.]+)  Premium=([\d.]+)")
NOTES_RE = re.compile(r"NOTES       : (.+)")
FAIL_RE  = re.compile(r"FAILED after all retries")

text = LOG.read_text(encoding="utf-8", errors="replace")

# split into per-row chunks
row_starts = [m for m in ROW_RE.finditer(text)]
records = []

for i, m in enumerate(row_starts):
    end = row_starts[i + 1].start() if i + 1 < len(row_starts) else len(text)
    chunk = text[m.start():end]
    row_num, ts, direction, otype = int(m.group(1)), m.group(2), m.group(3), m.group(4)

    rec = {c: None for c in [
        'Signal_ID', 'Signal_Date', 'Signal_Time', 'Signal_Direction',
        'Confirmation_Time', 'Execution_Time', 'Execution_Type',
        'Signal_Open', 'Signal_High', 'Signal_Low', 'Signal_Close',
        'Underlying', 'Option_Type', 'Expiry_Date', 'Historical_Spot',
        'Selected_Option_Chain_Time',
        'SELL_Strike', 'SELL_Delta', 'SELL_Target_Delta', 'SELL_Delta_Deviation',
        'SELL_Premium', 'SELL_Action',
        'BUY_Strike', 'BUY_Delta', 'BUY_Target_Delta', 'BUY_Delta_Deviation',
        'BUY_Premium', 'BUY_Action',
        'Spread_Credit', 'Strike_Difference', 'Lot_Size', 'Number_Of_Lots',
        'Total_Quantity', 'Processing_Status', 'Error_Message']}

    rec['Signal_ID'] = f"SIG_{row_num:05d}"
    rec['Confirmation_Time'] = ts
    rec['Execution_Time'] = ts
    rec['Signal_Date'] = ts[:10]
    rec['Signal_Time'] = ts[11:]
    rec['Signal_Direction'] = direction
    rec['Underlying'] = 'NIFTY'
    rec['Option_Type'] = otype
    rec['SELL_Target_Delta'] = SELL_TARGET
    rec['BUY_Target_Delta'] = BUY_TARGET
    rec['SELL_Action'] = 'SELL'
    rec['BUY_Action'] = 'BUY'
    rec['Number_Of_Lots'] = 1

    em = EXP_TGT.search(chunk)
    if em:
        rec['Expiry_Date'] = em.group(1)
    es = EXP_SEL.search(chunk)
    if es:
        rec['Expiry_Date'] = es.group(1)
    vm = VALID_RE.search(chunk)
    if vm:
        rec['Selected_Option_Chain_Time'] = f"{vm.group(1)} {vm.group(2)}"

    sm = SELL_RE.search(chunk)
    bm = BUY_RE.search(chunk)
    if sm:
        rec['SELL_Strike'] = int(sm.group(1))
        rec['SELL_Delta'] = float(sm.group(2))
        rec['SELL_Premium'] = float(sm.group(3))
        rec['SELL_Delta_Deviation'] = round(abs(abs(rec['SELL_Delta']) - SELL_TARGET), 4)
    if bm:
        rec['BUY_Strike'] = int(bm.group(1))
        rec['BUY_Delta'] = float(bm.group(2))
        rec['BUY_Premium'] = float(bm.group(3))
        rec['BUY_Delta_Deviation'] = round(abs(abs(rec['BUY_Delta']) - BUY_TARGET), 4)
    if sm and bm:
        rec['Strike_Difference'] = abs(rec['SELL_Strike'] - rec['BUY_Strike'])
        rec['Spread_Credit'] = round(rec['SELL_Premium'] - rec['BUY_Premium'], 2)

    nm = NOTES_RE.search(chunk)
    if nm:
        rec['Error_Message'] = nm.group(1).strip()[:300]

    if FAIL_RE.search(chunk):
        rec['Processing_Status'] = 'ERROR'
        rec['Error_Message'] = rec['Error_Message'] or 'Failed all attempts'
    elif sm and bm:
        rec['Processing_Status'] = 'OK'
    else:
        rec['Processing_Status'] = 'DATA_UNAVAILABLE'
        rec['Error_Message'] = rec['Error_Message'] or 'legs not locked from chain'

    records.append(rec)

df = pd.DataFrame(records)
print('rebuilt rows:', len(df))
print(df['Processing_Status'].value_counts().to_string())
print('missing SELL legs:', df['SELL_Strike'].isna().sum(),
      '| missing BUY legs:', df['BUY_Strike'].isna().sum())

# save with openpyxl (xlsxwriter needs temp space on the full C: drive)
out = BASE / 'ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx'
df.to_excel(out, index=False, engine='openpyxl')
print('saved:', out)

log_cols = ['Signal_ID', 'Confirmation_Time', 'Signal_Direction',
            'Processing_Status', 'Error_Message']
df[log_cols].to_excel(BASE / 'Processing_Log.xlsx', index=False, engine='openpyxl')
print('saved: Processing_Log.xlsx')

ok = df[df['Processing_Status'] == 'OK']
lines = [
    "ALGOTEST DELTA SIGNAL PROCESSING - SUMMARY (rebuilt from run log)",
    "=" * 60,
    f"Total signals processed:          {len(df)}",
    f"Total BUY signals:                {int((df['Signal_Direction'] == 'BUY').sum())}",
    f"Total SELL signals:               {int((df['Signal_Direction'] == 'SELL').sum())}",
    f"Successfully processed:           {len(ok)}",
    f"Failed signals:                   {int((df['Processing_Status'] == 'ERROR').sum())}",
    f"Unavailable historical chains:    {int((df['Processing_Status'] == 'DATA_UNAVAILABLE').sum())}",
    f"Average |SELL delta|:             {ok['SELL_Delta'].abs().mean():.4f}",
    f"Average |BUY delta|:              {ok['BUY_Delta'].abs().mean():.4f}",
    f"Average spread credit:            {ok['Spread_Credit'].mean():.2f}",
    f"Number of PE spreads (BUY sig):   {int((ok['Option_Type'] == 'PE').sum())}",
    f"Number of CE spreads (SELL sig):  {int((ok['Option_Type'] == 'CE').sum())}",
    "",
    "Note: Historical_Spot and Lot_Size are not recoverable from the log and",
    "are left blank. Rebuilt from full_run_log.txt after the disk-full event.",
]
(BASE / 'Summary_Report.txt').write_text("\n".join(lines), encoding='utf-8')
print("\n".join(lines))
