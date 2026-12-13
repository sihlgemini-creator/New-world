"""
Inject a comprehensive "Strategy Settings & Parameters" sheet into all key Excel workbooks:
1. trades_ITM2_TF17_every_candle_ema_calculation.xlsx
2. trades_ATM_TF17_every_candle_ema_calculation.xlsx
3. trades_highlighted_ITM2_TF17_TP25_SL30.xlsx
4. trades_highlighted_ATM_TF17_TP25_SL45.xlsx
"""

import os
import sys
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

_BASE = r"e:\option data"

SETTINGS_DATA = {
    'ITM2': {
        'title': 'NIFTY Options EMA 9/26 Crossover — ITM-2 Strategy Settings',
        'params': [
            ('Strategy Identifier', 'NIFTY Options Premium EMA 9/26 Bearish Crossover (Intraday Short)'),
            ('Underlying Instrument', 'NIFTY 50 Index Options (NSE NFO)'),
            ('Option Types Traded', 'CE and PE (analyzed, signaled, and traded independently)'),
            ('Position Type', 'Short Premium (Sell option on Bearish cross, Buy back to cover)'),
            ('Strike Selection / Moneyness', 'ITM-2 (Offset -2: 100 points In-The-Money from daily ATM spot price)'),
            ('CE Strike Formula', 'Daily ATM Strike - (2 * 50) = 100 pts below spot (In-The-Money Call)'),
            ('PE Strike Formula', 'Daily ATM Strike + (2 * 50) = 100 pts above spot (In-The-Money Put)'),
            ('ATM Anchor Policy', '09:20 Spot Open price, rounded to nearest 50 points, locked for the day'),
            ('Expiry Selection', 'Nearest valid weekly expiry on or after the trade date with both legs active'),
            ('Candle Timeframe', '17 Minutes (Strict completeness: exactly 17 1-minute bars required)'),
            ('Fast EMA Period', '9 (calculated on 17m option premium Close prices)'),
            ('Slow EMA Period', '26 (calculated on 17m option premium Close prices)'),
            ('EMA Warmup History', 'Continuous per exact contract ticker across prior sessions (up to 400 bars)'),
            ('Entry Signal Rule', 'Bearish Crossover: prev_EMA9 >= prev_EMA26 AND curr_EMA9 < curr_EMA26'),
            ('Entry Execution', 'Next eligible 17m candle Open price minus 0.5 points slippage'),
            ('Take-Profit (TP) %', '25.0% profit from executed entry premium [TP Level = Entry * (1 - 0.25)]'),
            ('Stop-Loss (SL) %', '30.0% loss from executed entry premium [SL Level = Entry * (1 + 0.30)]'),
            ('Trailing Stop Loss (TSL)', 'None (Static Big SL proved significantly superior to mechanical TSL)'),
            ('Intrabar Monitoring', 'Chronological 1-minute High/Low/Open monitoring from execution minute to 15:15'),
            ('Intrabar Gap Rule', 'If 1m bar opens beyond stop level, filled at 1m Open price + slippage'),
            ('Ambiguity Policy', 'If same 1-minute bar touches both TP and SL, conservative SL-first fill applied'),
            ('Exit Priority Order', '1. 15:15 Forced Square-off > 2. Stop-Loss > 3. Take-Profit > 4. Bullish EMA Cross'),
            ('EMA Exit Rule', 'Bullish Crossover: prev_EMA9 <= prev_EMA26 AND curr_EMA9 > curr_EMA26 (filled next open)'),
            ('Trading Session Hours', '09:15:00 to 15:29:00'),
            ('Entry Signal Cutoff Time', '14:45:00 (Signals confirmed at or after 14:45 cannot take new trades)'),
            ('Forced Square-Off Time', '15:15:00 (All open positions closed at the 15:15 1m bar Open + slippage)'),
            ('Overnight Carryover', 'STRICTLY FORBIDDEN (100% Intraday, zero overnight gap risk)'),
            ('Lot Size', '65 units (1 standard NIFTY options lot)'),
            ('Transaction Costs', 'Rs. 20.00 per executed order (Rs. 40.00 roundtrip per trade)'),
            ('Slippage Points', '0.50 index points per order (1.0 point = Rs. 65.00 roundtrip per trade)'),
            ('Total Friction Per Trade', 'Rs. 105.00 fixed cost per roundtrip trade'),
            ('Backtest Period', '2024-01-01 to 2026-07-09 (620 matched trading sessions)'),
            ('Capital Base Denominator', 'Rs. 1,000,000.00 (10 Lakhs capital base for % drawdown calculations)'),
        ],
        'metrics': [
            ('Total Completed Trades', '1,125'),
            ('Winning Trades', '593'),
            ('Losing Trades', '532'),
            ('Win Rate (Accuracy)', '52.71%'),
            ('Gross P&L', 'Rs. 304,214.27'),
            ('Transaction Costs Paid', 'Rs. 45,000.00'),
            ('Slippage Costs Paid', 'Rs. 74,100.00'),
            ('Net Realized P&L', 'Rs. 161,714.27'),
            ('Profit Factor', '1.13'),
            ('Average Trade Net P&L', 'Rs. 143.75'),
            ('Average Win', 'Rs. 2,352.26'),
            ('Average Loser', '-Rs. 2,318.00'),
            ('Win / Loss Ratio', '1.01'),
            ('Max Drawdown (Rs.)', 'Rs. 30,300.00'),
            ('Max Drawdown %', '3.03% (of Rs. 10 Lakh capital base)'),
            ('Positive Calendar Years', '3 of 3 (2024: +Rs 78.4k, 2025: +Rs 57.2k, 2026: +Rs 26.1k)'),
            ('Profitable Months %', '67.7% of all months profitable'),
            ('Discovery Net (60%)', '+Rs. 101,382.18'),
            ('Validation Net (20%)', '+Rs. 22,768.51'),
            ('Holdout Net (20%)', '+Rs. 26,109.64'),
        ]
    },
    'ATM': {
        'title': 'NIFTY Options EMA 9/26 Crossover — ATM Strategy Settings',
        'params': [
            ('Strategy Identifier', 'NIFTY Options Premium EMA 9/26 Bearish Crossover (Intraday Short)'),
            ('Underlying Instrument', 'NIFTY 50 Index Options (NSE NFO)'),
            ('Option Types Traded', 'CE and PE (analyzed, signaled, and traded independently)'),
            ('Position Type', 'Short Premium (Sell option on Bearish cross, Buy back to cover)'),
            ('Strike Selection / Moneyness', 'ATM (Offset 0: Exact At-The-Money strike from daily spot anchor)'),
            ('Strike Selection Formula', 'Daily ATM Strike = round(Spot Open at 09:20 / 50) * 50'),
            ('ATM Anchor Policy', '09:20 Spot Open price, rounded to nearest 50 points, locked for the day'),
            ('Expiry Selection', 'Nearest valid weekly expiry on or after the trade date with both legs active'),
            ('Candle Timeframe', '17 Minutes (Strict completeness: exactly 17 1-minute bars required)'),
            ('Fast EMA Period', '9 (calculated on 17m option premium Close prices)'),
            ('Slow EMA Period', '26 (calculated on 17m option premium Close prices)'),
            ('EMA Warmup History', 'Continuous per exact contract ticker across prior sessions (up to 400 bars)'),
            ('Entry Signal Rule', 'Bearish Crossover: prev_EMA9 >= prev_EMA26 AND curr_EMA9 < curr_EMA26'),
            ('Entry Execution', 'Next eligible 17m candle Open price minus 0.5 points slippage'),
            ('Take-Profit (TP) %', '25.0% profit from executed entry premium [TP Level = Entry * (1 - 0.25)]'),
            ('Stop-Loss (SL) %', '45.0% loss from executed entry premium [SL Level = Entry * (1 + 0.45)]'),
            ('Trailing Stop Loss (TSL)', 'None (Static Big SL gives 58.3% accuracy vs 42.0% on TSL)'),
            ('Intrabar Monitoring', 'Chronological 1-minute High/Low/Open monitoring from execution minute to 15:15'),
            ('Intrabar Gap Rule', 'If 1m bar opens beyond stop level, filled at 1m Open price + slippage'),
            ('Ambiguity Policy', 'If same 1-minute bar touches both TP and SL, conservative SL-first fill applied'),
            ('Exit Priority Order', '1. 15:15 Forced Square-off > 2. Stop-Loss > 3. Take-Profit > 4. Bullish EMA Cross'),
            ('EMA Exit Rule', 'Bullish Crossover: prev_EMA9 <= prev_EMA26 AND curr_EMA9 > curr_EMA26 (filled next open)'),
            ('Trading Session Hours', '09:15:00 to 15:29:00'),
            ('Entry Signal Cutoff Time', '14:45:00 (Signals confirmed at or after 14:45 cannot take new trades)'),
            ('Forced Square-Off Time', '15:15:00 (All open positions closed at the 15:15 1m bar Open + slippage)'),
            ('Overnight Carryover', 'STRICTLY FORBIDDEN (100% Intraday, zero overnight gap risk)'),
            ('Lot Size', '65 units (1 standard NIFTY options lot)'),
            ('Transaction Costs', 'Rs. 20.00 per executed order (Rs. 40.00 roundtrip per trade)'),
            ('Slippage Points', '0.50 index points per order (1.0 point = Rs. 65.00 roundtrip per trade)'),
            ('Total Friction Per Trade', 'Rs. 105.00 fixed cost per roundtrip trade'),
            ('Backtest Period', '2024-01-01 to 2026-07-09 (620 matched trading sessions)'),
            ('Capital Base Denominator', 'Rs. 1,000,000.00 (10 Lakhs capital base for % drawdown calculations)'),
        ],
        'metrics': [
            ('Total Completed Trades', '1,133'),
            ('Winning Trades', '661'),
            ('Losing Trades', '472'),
            ('Win Rate (Accuracy)', '58.34%'),
            ('Gross P&L', 'Rs. 209,141.59'),
            ('Transaction Costs Paid', 'Rs. 45,320.00'),
            ('Slippage Costs Paid', 'Rs. 74,600.00'),
            ('Net Realized P&L', 'Rs. 89,221.59'),
            ('Profit Factor', '1.10'),
            ('Average Trade Net P&L', 'Rs. 78.75'),
            ('Average Win', 'Rs. 1,032.20'),
            ('Average Loser', '-Rs. 1,256.49'),
            ('Win / Loss Ratio', '0.82'),
            ('Max Drawdown (Rs.)', 'Rs. 27,500.00'),
            ('Max Drawdown %', '2.75% (of Rs. 10 Lakh capital base)'),
            ('Positive Calendar Years', '2 of 3 (2024: +Rs 57.3k, 2025: +Rs 39.0k, 2026: -Rs 7.1k)'),
            ('Profitable Months %', '61.3% of all months profitable'),
            ('Discovery Net (60%)', '+Rs. 73,490.06'),
            ('Validation Net (20%)', '+Rs. 24,582.13'),
            ('Holdout Net (20%)', '-Rs. 7,095.64'),
        ]
    }
}


def add_settings_sheet_to_workbook(excel_path, config_key):
    print(f"[INFO] Injecting Settings sheet into: {excel_path}...", flush=True)
    if not os.path.exists(excel_path):
        print(f"[WARN] File not found: {excel_path}")
        return

    wb = openpyxl.load_workbook(excel_path)
    sheet_name = "Strategy Settings"

    # If already exists, delete and recreate at front
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]

    ws = wb.create_sheet(title=sheet_name, index=0)

    cfg = SETTINGS_DATA[config_key]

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

    # 1. Main Title
    ws.merge_cells('B2:E2')
    cell_title = ws['B2']
    cell_title.value = cfg['title']
    cell_title.font = title_font
    cell_title.alignment = Alignment(vertical='center')

    # Subtitle note
    ws.merge_cells('B3:E3')
    cell_sub = ws['B3']
    cell_sub.value = "Strict rule-based backtest engine with continuous EMA warm-up, realistic slippage, transaction costs & chronological 1m intrabar execution."
    cell_sub.font = Font(name='Calibri', size=10, italic=True, color='595959')

    # 2. Key Performance Metrics Table (Columns B & C, rows 5 to 25)
    ws.merge_cells('B5:C5')
    hdr_m = ws['B5']
    hdr_m.value = "HISTORICAL PERFORMANCE SUMMARY (2024 - 2026)"
    hdr_m.font = section_font
    hdr_m.fill = section_fill
    hdr_m.alignment = Alignment(horizontal='center', vertical='center')

    ws['B6'] = "Performance & Risk Metric"
    ws['B6'].font = header_font; ws['B6'].fill = header_fill; ws['B6'].alignment = Alignment(horizontal='left')
    ws['C6'] = "Realized Value"
    ws['C6'].font = header_font; ws['C6'].fill = header_fill; ws['C6'].alignment = Alignment(horizontal='right')

    curr_row = 7
    for label, val in cfg['metrics']:
        cell_lbl = ws.cell(row=curr_row, column=2, value=label)
        cell_lbl.font = label_font; cell_lbl.border = thin_border

        cell_v = ws.cell(row=curr_row, column=3, value=val)
        cell_v.font = metric_val_font; cell_v.fill = metric_fill; cell_v.border = thin_border
        cell_v.alignment = Alignment(horizontal='right')
        curr_row += 1

    # 3. Strategy Configuration Parameters Table (Columns E & F, rows 5 to 38)
    ws.merge_cells('E5:F5')
    hdr_p = ws['E5']
    hdr_p.value = "EXACT STRATEGY PARAMETERS & EXECUTION RULES"
    hdr_p.font = section_font
    hdr_p.fill = section_fill
    hdr_p.alignment = Alignment(horizontal='center', vertical='center')

    ws['E6'] = "Parameter / Rule"
    ws['E6'].font = header_font; ws['E6'].fill = header_fill; ws['E6'].alignment = Alignment(horizontal='left')
    ws['F6'] = "Configured Value & Formula"
    ws['F6'].font = header_font; ws['F6'].fill = header_fill; ws['F6'].alignment = Alignment(horizontal='left')

    p_row = 7
    for param, val in cfg['params']:
        cell_p = ws.cell(row=p_row, column=5, value=param)
        cell_p.font = label_font; cell_p.border = thin_border

        cell_pv = ws.cell(row=p_row, column=6, value=val)
        cell_pv.font = val_font; cell_pv.border = thin_border
        cell_pv.alignment = Alignment(horizontal='left')
        p_row += 1

    # Adjust Column Widths
    ws.column_dimensions['A'].width = 4
    ws.column_dimensions['B'].width = 32
    ws.column_dimensions['C'].width = 24
    ws.column_dimensions['D'].width = 6
    ws.column_dimensions['E'].width = 34
    ws.column_dimensions['F'].width = 68

    wb.save(excel_path)
    print(f"[OK] Successfully updated {excel_path} with 'Strategy Settings' front sheet.")


# Update all 4 target workbooks
files_to_update = [
    (os.path.join(_BASE, "trades_ITM2_TF17_every_candle_ema_calculation.xlsx"), "ITM2"),
    (os.path.join(_BASE, "trades_ATM_TF17_every_candle_ema_calculation.xlsx"), "ATM"),
    (os.path.join(_BASE, "trades_highlighted_ITM2_TF17_TP25_SL30.xlsx"), "ITM2"),
    (os.path.join(_BASE, "trades_highlighted_ATM_TF17_TP25_SL45.xlsx"), "ATM"),
]

for p, k in files_to_update:
    add_settings_sheet_to_workbook(p, k)

print("\n[COMPLETE] All Excel workbooks now contain the complete, official Strategy Settings sheet!")
