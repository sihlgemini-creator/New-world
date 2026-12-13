#!/usr/bin/env python3
"""
process_fvg_3point_triggers.py
-------------------------------
Credit Spread 0.35 / 0.15 Delta Selection & 3-Point Decay Trigger Engine
for FVG Supertrend Signals (2021-2025).

Specification:
1. Signal Direction & Spread Type:
   - BUY Signal  -> Put Credit Spread (PE side): Sell 0.35 Delta PE, Buy 0.15 Delta PE
   - SELL Signal -> Call Credit Spread (CE side): Sell 0.35 Delta CE, Buy 0.15 Delta CE
2. Reference Spread Price:
   - Initial Spread Open = Sell Leg Open(t0) - Buy Leg Open(t0)
   - Trigger Target = Initial Spread Open - 3.0
3. 60-Minute Monitoring Window:
   - Completed 1-minute candles: Spread Close <= Trigger Target
   - Execution at OPEN of immediately following 1-minute candle
   - If not triggered within 60 minutes or session end -> EXPIRED
4. Outputs:
   - Dedicated tab for each of the 9 Supertrend settings
   - All Trades Consolidated tab
   - Performance Summary tab
"""

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Ensure local imports work
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from algotest_delta_selector.expiry_utils import get_expiry_date

# Paths
DUCKDB_DIR = SCRIPT_DIR / "duckdb_greeks"
INPUT_CSV = SCRIPT_DIR / "fvg_trades_all_settings_2021_2026.csv"
INPUT_XLSX = SCRIPT_DIR / "fvg_trades_all_settings_2021_2026.xlsx"

OUT_XLSX = SCRIPT_DIR / "fvg_trades_with_3point_spread_triggers.xlsx"
OUT_CSV = SCRIPT_DIR / "fvg_trades_with_3point_spread_triggers.csv"

AVAILABLE_YEARS = ['2021', '2022', '2023', '2024', '2025', '2026']


def load_all_signals():
    print(f"Loading confirmed FVG trades from {INPUT_CSV} ...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df):,} total trades across {df['Setting_Name'].nunique()} settings.")
    return df


def process_year_signals(year: str, unique_sigs: pd.DataFrame) -> dict:
    db_path = DUCKDB_DIR / f"nifty_options_greeks_{year}.duckdb"
    if not db_path.exists():
        print(f"[SKIP] DuckDB file not found for {year}: {db_path}")
        return {}

    print(f"\n{'='*70}")
    print(f"PROCESSING YEAR {year}: {len(unique_sigs)} unique signals")
    print(f"Database: {db_path.name}")
    print(f"{'='*70}")

    con = duckdb.connect(str(db_path), read_only=True)
    results = {}
    t0 = time.time()
    trig_count = 0
    exp_count = 0
    nodata_count = 0

    for idx, (_, row) in enumerate(unique_sigs.iterrows(), 1):
        c_time_str = str(row['Confirmation_Time']).strip()
        sig_dir = str(row['Signal_Direction']).strip().upper()
        opt_type = 'PE' if sig_dir == 'BUY' else 'CE'

        key = (c_time_str, sig_dir)
        dt = pd.to_datetime(c_time_str)
        end_min = dt + timedelta(seconds=59)

        # Target weekly expiry
        exp_date, _ = get_expiry_date(dt.date())
        exp_str = str(exp_date)

        # 1. Query available strikes at confirmation minute
        q_strikes = f"""
            SELECT strike, delta, open, close, Ticker
            FROM nifty_options
            WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
              AND expiry = '{exp_str}' AND option_type = '{opt_type}'
        """
        try:
            df_s = con.execute(q_strikes).df()
        except Exception as e:
            df_s = pd.DataFrame()

        # Fallback to nearest trading expiry if exact not in DB
        if df_s.empty:
            q_avail_exp = f"""
                SELECT distinct expiry
                FROM nifty_options
                WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                  AND expiry >= '{dt.date()}'
                ORDER BY expiry
                LIMIT 1
            """
            try:
                res_exp = con.execute(q_avail_exp).fetchall()
                if res_exp:
                    exp_str = str(res_exp[0][0])
                    df_s = con.execute(f"""
                        SELECT strike, delta, open, close, Ticker
                        FROM nifty_options
                        WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                          AND expiry = '{exp_str}' AND option_type = '{opt_type}'
                    """).df()
            except Exception:
                pass

        if df_s.empty:
            results[key] = {
                'Expiry': exp_str,
                'Spread_Type': opt_type,
                'Sell_Strike': np.nan, 'Sell_Delta': np.nan, 'Sell_Open': np.nan, 'Sell_Ticker': '',
                'Buy_Strike': np.nan, 'Buy_Delta': np.nan, 'Buy_Open': np.nan, 'Buy_Ticker': '',
                'Initial_Spread_Open': np.nan,
                'Trigger_Target_Price': np.nan,
                'Trigger_Time': '',
                'Trigger_Spread_Close': np.nan,
                'Execution_Time': '',
                'Execution_Spread_Open': np.nan,
                'Execution_Status': 'DATA_UNAVAILABLE',
                'Time_To_Trigger_Minutes': np.nan,
                'Note': 'No option quotes at confirmation timestamp'
            }
            nodata_count += 1
            continue

        # 2. Select closest to 0.35 Delta and 0.15 Delta
        df_s['diff_35'] = (df_s['delta'].abs() - 0.35).abs()
        df_s['diff_15'] = (df_s['delta'].abs() - 0.15).abs()

        sell_row = df_s.sort_values('diff_35').iloc[0]
        buy_row = df_s.sort_values('diff_15').iloc[0]

        sell_k = int(sell_row['strike'])
        buy_k = int(buy_row['strike'])
        sell_d = round(float(sell_row['delta']), 2)
        buy_d = round(float(buy_row['delta']), 2)
        sell_op = round(float(sell_row['open']), 2)
        buy_op = round(float(buy_row['open']), 2)
        sell_ticker = str(sell_row['Ticker'])
        buy_ticker = str(buy_row['Ticker'])

        # Initial Spread Open
        s0 = round(sell_op - buy_op, 2)
        target_price = round(s0 - 3.0, 2)

        # 3. Query 60-minute window for both strikes
        end_time = dt + timedelta(minutes=60)
        # Session end cutoff at 15:30
        session_cutoff = dt.replace(hour=15, minute=30, second=0)
        if end_time > session_cutoff:
            end_time = session_cutoff

        q_win = f"""
            SELECT timestamp, strike, open, close
            FROM nifty_options
            WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_time}'
              AND expiry = '{exp_str}' AND strike IN ({sell_k}, {buy_k}) AND option_type = '{opt_type}'
            ORDER BY timestamp, strike
        """
        df_w = con.execute(q_win).df()

        if df_w.empty:
            results[key] = {
                'Expiry': exp_str, 'Spread_Type': opt_type,
                'Sell_Strike': sell_k, 'Sell_Delta': sell_d, 'Sell_Open': sell_op, 'Sell_Ticker': sell_ticker,
                'Buy_Strike': buy_k, 'Buy_Delta': buy_d, 'Buy_Open': buy_op, 'Buy_Ticker': buy_ticker,
                'Initial_Spread_Open': s0, 'Trigger_Target_Price': target_price,
                'Trigger_Time': '', 'Trigger_Spread_Close': np.nan,
                'Execution_Time': '', 'Execution_Spread_Open': np.nan,
                'Execution_Status': 'DATA_UNAVAILABLE', 'Time_To_Trigger_Minutes': np.nan,
                'Note': 'No subsequent minute quotes in window'
            }
            nodata_count += 1
            continue

        piv = df_w.pivot_table(index='timestamp', columns='strike', values=['open', 'close'])
        piv.columns = [f'{col[0]}_{int(col[1])}' for col in piv.columns]

        if f'close_{sell_k}' not in piv.columns or f'close_{buy_k}' not in piv.columns:
            results[key] = {
                'Expiry': exp_str, 'Spread_Type': opt_type,
                'Sell_Strike': sell_k, 'Sell_Delta': sell_d, 'Sell_Open': sell_op, 'Sell_Ticker': sell_ticker,
                'Buy_Strike': buy_k, 'Buy_Delta': buy_d, 'Buy_Open': buy_op, 'Buy_Ticker': buy_ticker,
                'Initial_Spread_Open': s0, 'Trigger_Target_Price': target_price,
                'Trigger_Time': '', 'Trigger_Spread_Close': np.nan,
                'Execution_Time': '', 'Execution_Spread_Open': np.nan,
                'Execution_Status': 'DATA_UNAVAILABLE', 'Time_To_Trigger_Minutes': np.nan,
                'Note': 'Missing strike leg in window'
            }
            nodata_count += 1
            continue

        # Forward fill any minute gaps
        piv = piv.ffill()
        piv['sp_close'] = piv[f'close_{sell_k}'] - piv[f'close_{buy_k}']
        piv['sp_open'] = piv[f'open_{sell_k}'] - piv[f'open_{buy_k}']

        # Exclude index 0 (the reference signal candle itself)
        cand_slice = piv.iloc[1:]
        triggers = cand_slice[cand_slice['sp_close'] <= target_price]

        if not triggers.empty:
            trig_ts = triggers.index[0]
            trig_close = round(float(triggers.loc[trig_ts, 'sp_close']), 2)
            pos = piv.index.get_loc(trig_ts)

            # Execution on next candle OPEN
            if pos + 1 < len(piv):
                exec_ts = piv.index[pos + 1]
                exec_open = round(float(piv.iloc[pos + 1]['sp_open']), 2)
            else:
                exec_ts = trig_ts + timedelta(minutes=1)
                exec_open = trig_close

            time_taken = round((trig_ts - dt).total_seconds() / 60.0, 1)

            results[key] = {
                'Expiry': exp_str, 'Spread_Type': opt_type,
                'Sell_Strike': sell_k, 'Sell_Delta': sell_d, 'Sell_Open': sell_op, 'Sell_Ticker': sell_ticker,
                'Buy_Strike': buy_k, 'Buy_Delta': buy_d, 'Buy_Open': buy_op, 'Buy_Ticker': buy_ticker,
                'Initial_Spread_Open': s0, 'Trigger_Target_Price': target_price,
                'Trigger_Time': str(trig_ts), 'Trigger_Spread_Close': trig_close,
                'Execution_Time': str(exec_ts), 'Execution_Spread_Open': exec_open,
                'Execution_Status': 'TRIGGERED', 'Time_To_Trigger_Minutes': time_taken,
                'Note': 'Clean 3pt decay execution'
            }
            trig_count += 1
        else:
            results[key] = {
                'Expiry': exp_str, 'Spread_Type': opt_type,
                'Sell_Strike': sell_k, 'Sell_Delta': sell_d, 'Sell_Open': sell_op, 'Sell_Ticker': sell_ticker,
                'Buy_Strike': buy_k, 'Buy_Delta': buy_d, 'Buy_Open': buy_op, 'Buy_Ticker': buy_ticker,
                'Initial_Spread_Open': s0, 'Trigger_Target_Price': target_price,
                'Trigger_Time': '', 'Trigger_Spread_Close': np.nan,
                'Execution_Time': '', 'Execution_Spread_Open': np.nan,
                'Execution_Status': 'EXPIRED', 'Time_To_Trigger_Minutes': np.nan,
                'Note': 'No 3pt decay within 60 minutes'
            }
            exp_count += 1

        if idx % 100 == 0 or idx == len(unique_sigs):
            elapsed = time.time() - t0
            rate = idx / elapsed if elapsed > 0 else 0
            print(f"[{year}] {idx}/{len(unique_sigs)} signals | Trig: {trig_count} | Exp: {exp_count} | {rate:.1f} sig/s")

    con.close()
    print(f"[{year} COMPLETE] Total: {len(results)} | Triggered: {trig_count} ({(trig_count/len(results))*100:.1f}%) | Expired: {exp_count} | No Data: {nodata_count}")
    return results


def main():
    print("=" * 75)
    print("FVG SUPERTREND 3-POINT CREDIT SPREAD DECAY ENGINE")
    print("=" * 75)

    df_trades = load_all_signals()

    # Extract year from Confirmation_Time
    df_trades['Year'] = df_trades['Confirmation_Time'].astype(str).str[:4]

    # Collect unique signals across supported years
    all_results = {}
    total_start = time.time()

    for yr in AVAILABLE_YEARS:
        yr_trades = df_trades[df_trades['Year'] == yr]
        if yr_trades.empty:
            continue
        unique_sigs = yr_trades[['Confirmation_Time', 'Signal_Direction']].drop_duplicates()
        yr_results = process_year_signals(yr, unique_sigs)
        all_results.update(yr_results)

    print("\n" + "=" * 75)
    print(f"ALL UNIQUE SIGNALS PROCESSED: {len(all_results):,} in {(time.time() - total_start):.1f}s")
    print("Mapping results back to all trade rows across 9 settings...")

    # Map results back to df_trades
    def get_field(row, col_name, default=''):
        key = (str(row['Confirmation_Time']).strip(), str(row['Signal_Direction']).strip().upper())
        r = all_results.get(key)
        if r is not None:
            return r.get(col_name, default)
        return default

    cols_to_add = [
        'Expiry', 'Spread_Type', 'Sell_Strike', 'Sell_Delta', 'Sell_Open', 'Sell_Ticker',
        'Buy_Strike', 'Buy_Delta', 'Buy_Open', 'Buy_Ticker',
        'Initial_Spread_Open', 'Trigger_Target_Price',
        'Trigger_Time', 'Trigger_Spread_Close',
        'Execution_Time', 'Execution_Spread_Open',
        'Execution_Status', 'Time_To_Trigger_Minutes', 'Note'
    ]

    for col in cols_to_add:
        df_trades[col] = df_trades.apply(lambda r: get_field(r, col, np.nan if 'Price' in col or 'Delta' in col or 'Open' in col or 'Close' in col or 'Minutes' in col else ''), axis=1)

    # Save Consolidated CSV
    print(f"Saving consolidated CSV: {OUT_CSV} ...")
    df_trades.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df_trades):,} rows to CSV.")

    # Build Multi-Tab Excel Workbook
    print(f"\nBuilding Multi-Tab Excel Workbook: {OUT_XLSX} ...")
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # Styling definitions
    font_header = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")
    font_reg = Font(name="Calibri", size=11)

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue_head = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_green = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
    fill_light_gray = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")

    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)

    # 1. Summary Sheet
    ws_sum = wb.create_sheet(title="Summary")
    ws_sum.views.sheetView[0].showGridLines = True

    ws_sum["A1"] = "FVG SUPERTREND 3-POINT CREDIT SPREAD DECAY BACKTEST SUMMARY"
    ws_sum["A1"].font = font_title
    ws_sum["A2"] = "Settings: 9 Selected Combinations | 0.35 & 0.15 Delta Credit Spreads | 60-Minute 3pt Decay Entry"
    ws_sum["A2"].font = Font(name="Calibri", size=11, italic=True, color="555555")

    sum_headers = [
        "Setting Name", "ATR", "Mult", "Wait", "Total Signals (2021-2026)",
        "Triggered Trades", "Expired (No 3pt)", "Data Unavailable",
        "Trigger Execution Rate %", "Avg Minutes to Trigger", "Bullish (PE Spreads)", "Bearish (CE Spreads)"
    ]

    for col_idx, h in enumerate(sum_headers, 1):
        cell = ws_sum.cell(row=4, column=col_idx, value=h)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = align_center
        cell.border = thin_border
    ws_sum.row_dimensions[4].height = 25

    # Populate summary rows per setting
    settings_list = sorted(df_trades['Setting_Name'].unique())
    # Exclude 2026 for metrics where data wasn't computed
    df_eval = df_trades[df_trades['Year'].isin(AVAILABLE_YEARS)]

    row_idx = 5
    for s_name in settings_list:
        sub = df_eval[df_eval['Setting_Name'] == s_name]
        tot = len(sub)
        trig = len(sub[sub['Execution_Status'] == 'TRIGGERED'])
        exp = len(sub[sub['Execution_Status'] == 'EXPIRED'])
        nodata = len(sub[sub['Execution_Status'] == 'DATA_UNAVAILABLE'])
        rate = (trig / (trig + exp) * 100) if (trig + exp) > 0 else 0.0
        avg_time = sub[sub['Execution_Status'] == 'TRIGGERED']['Time_To_Trigger_Minutes'].mean()
        avg_time = round(avg_time, 1) if pd.notnull(avg_time) else 0.0
        bull = len(sub[sub['Signal_Direction'] == 'BUY'])
        bear = len(sub[sub['Signal_Direction'] == 'SELL'])

        atr = sub['ATR_Length'].iloc[0] if 'ATR_Length' in sub else ''
        mult = sub['Multiplier'].iloc[0] if 'Multiplier' in sub else ''
        wait = sub['Wait_Candles'].iloc[0] if 'Wait_Candles' in sub else ''

        row_vals = [s_name, atr, mult, wait, tot, trig, exp, nodata, round(rate, 2), avg_time, bull, bear]
        for c_i, val in enumerate(row_vals, 1):
            c = ws_sum.cell(row=row_idx, column=c_i, value=val)
            c.font = font_reg
            c.border = thin_border
            c.alignment = align_left if c_i == 1 else align_center
            if row_idx % 2 == 0:
                c.fill = fill_zebra
        ws_sum.row_dimensions[row_idx].height = 20
        row_idx += 1

    # Overall Total Row
    tot_all = len(df_eval)
    tot_trig = len(df_eval[df_eval['Execution_Status'] == 'TRIGGERED'])
    tot_exp = len(df_eval[df_eval['Execution_Status'] == 'EXPIRED'])
    tot_nodata = len(df_eval[df_eval['Execution_Status'] == 'DATA_UNAVAILABLE'])
    tot_rate = (tot_trig / (tot_trig + tot_exp) * 100) if (tot_trig + tot_exp) > 0 else 0.0
    tot_avg_time = round(df_eval[df_eval['Execution_Status'] == 'TRIGGERED']['Time_To_Trigger_Minutes'].mean(), 1)
    tot_bull = len(df_eval[df_eval['Signal_Direction'] == 'BUY'])
    tot_bear = len(df_eval[df_eval['Signal_Direction'] == 'SELL'])

    tot_vals = ["ALL SETTINGS CONSOLIDATED", "-", "-", "-", tot_all, tot_trig, tot_exp, tot_nodata, round(tot_rate, 2), tot_avg_time, tot_bull, tot_bear]
    for c_i, val in enumerate(tot_vals, 1):
        c = ws_sum.cell(row=row_idx, column=c_i, value=val)
        c.font = font_bold
        c.fill = fill_green
        c.border = thin_border
        c.alignment = align_left if c_i == 1 else align_center
    ws_sum.row_dimensions[row_idx].height = 22

    # Auto-fit Summary column widths
    for col in ws_sum.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # 2. Individual Setting Sheets
    clean_names = {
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

    trade_columns = [
        'Trade_ID', 'Setting_Name', 'Signal_Time', 'Signal_Direction', 'Confirmation_Time',
        'Expiry', 'Spread_Type',
        'Sell_Strike', 'Sell_Delta', 'Sell_Open', 'Sell_Ticker',
        'Buy_Strike', 'Buy_Delta', 'Buy_Open', 'Buy_Ticker',
        'Initial_Spread_Open', 'Trigger_Target_Price',
        'Trigger_Time', 'Trigger_Spread_Close',
        'Execution_Time', 'Execution_Spread_Open',
        'Execution_Status', 'Time_To_Trigger_Minutes',
        'Points_Captured', 'Win'
    ]

    for s_code, sheet_title in clean_names.items():
        sub_df = df_trades[df_trades['Setting_Name'] == s_code]
        if sub_df.empty:
            continue
        ws = wb.create_sheet(title=sheet_title[:31])
        ws.views.sheetView[0].showGridLines = True

        # Header Row
        for col_idx, col_name in enumerate(trade_columns, 1):
            cell = ws.cell(row=1, column=col_idx, value=col_name)
            cell.font = font_header
            cell.fill = fill_blue_head
            cell.alignment = align_center
            cell.border = thin_border
        ws.row_dimensions[1].height = 24

        # Rows
        for r_i, (_, row) in enumerate(sub_df.iterrows(), 2):
            for c_i, col_name in enumerate(trade_columns, 1):
                val = row[col_name] if col_name in row else ''
                c = ws.cell(row=r_i, column=c_i, value=val)
                c.font = font_reg
                c.border = thin_border
                c.alignment = align_center if 'Time' in col_name or 'Status' in col_name or 'Type' in col_name or 'ID' in col_name or 'Dir' in col_name else align_right
                if r_i % 2 == 0:
                    c.fill = fill_zebra
            ws.row_dimensions[r_i].height = 18

        # Auto-width
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 30)

    # 3. Consolidated All Trades Sheet
    ws_all = wb.create_sheet(title="All Trades Consolidated")
    ws_all.views.sheetView[0].showGridLines = True
    for col_idx, col_name in enumerate(trade_columns, 1):
        cell = ws_all.cell(row=1, column=col_idx, value=col_name)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = align_center
        cell.border = thin_border
    ws_all.row_dimensions[1].height = 24

    for r_i, (_, row) in enumerate(df_trades.iterrows(), 2):
        for c_i, col_name in enumerate(trade_columns, 1):
            val = row[col_name] if col_name in row else ''
            c = ws_all.cell(row=r_i, column=c_i, value=val)
            c.font = font_reg
            c.border = thin_border
            c.alignment = align_center if 'Time' in col_name or 'Status' in col_name or 'Type' in col_name or 'ID' in col_name or 'Dir' in col_name else align_right
            if r_i % 2 == 0:
                c.fill = fill_zebra
        ws_all.row_dimensions[r_i].height = 18

    for col in ws_all.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_all.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 30)

    # Save Workbook
    print(f"Saving final Excel workbook: {OUT_XLSX} ...")
    wb.save(OUT_XLSX)
    print("SUCCESS: Excel workbook saved cleanly!")


if __name__ == '__main__':
    main()
