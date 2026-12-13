#!/usr/bin/env python3
"""
optimize_spread_decay_and_windows.py
------------------------------------
Full Multi-Parameter Spread Decay & Waiting Window Optimizer
across 21 Multi-Timeframe Supertrend Settings (2021-2026).

Parameters Tested:
- Spread Decay Points (D): [1, 2, 3, 5, 7, 10] Rs (plus full integer range 1 to 10 Rs)
- Spread Waiting Windows (W): [15, 30, 45, 60, 75] minutes
- 21 Multi-Timeframe Supertrend Settings (3M to 15M) from:
  fvg_trades_selected_supertrend_settings_2021_2026.xlsx
- Exit Rule: First Reversal Raw Signal from '20 min raw signals.xlsx'
- Underlying Greeks: DuckDB databases (2021 to 2026) in 'duckdb_greeks/'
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
RAW_SIGNALS_FILE = SCRIPT_DIR / "20 min raw signals.xlsx"
TRADES_XLSX = SCRIPT_DIR / "fvg_trades_selected_supertrend_settings_2021_2026.xlsx"

OUT_XLSX = SCRIPT_DIR / "spread_decay_and_window_optimization_21settings.xlsx"
OUT_GRID_CSV = SCRIPT_DIR / "spread_decay_and_window_optimization_grid.csv"
OUT_BEST_CSV = SCRIPT_DIR / "spread_decay_and_window_best_by_setting.csv"

DECAY_POINTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
FOCUSED_DECAY = [1, 2, 3, 5, 7, 10]
WAIT_WINDOWS = [15, 30, 45, 60, 75]
YEARS = ['2021', '2022', '2023', '2024', '2025', '2026']


def load_raw_signals():
    print(f"Loading raw exit signals from {RAW_SIGNALS_FILE.name} ...")
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('dt').reset_index(drop=True)
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    print(f"Loaded {len(raw_df):,} raw signals ({len(raw_sell)} SELL, {len(raw_buy)} BUY).")
    return raw_sell, raw_buy


def get_raw_exit(sig_dir: str, conf_dt: datetime, raw_sell: pd.DataFrame, raw_buy: pd.DataFrame):
    src = raw_sell if sig_dir == 'BUY' else raw_buy
    m = src[src['dt'] > conf_dt]
    if not m.empty:
        r = m.iloc[0]
        return r['dt'], float(r['Price']), str(r['Signal'])
    return None, None, None


def load_all_setting_trades():
    print(f"Reading 21 setting sheets from {TRADES_XLSX.name} ...")
    wb = openpyxl.load_workbook(TRADES_XLSX, read_only=True)
    setting_sheets = [s for s in wb.sheetnames if s != 'Summary']
    print(f"Found {len(setting_sheets)} setting sheets.")
    
    settings_data = {}
    all_signals_list = []
    
    for s_name in setting_sheets:
        df = pd.read_excel(TRADES_XLSX, sheet_name=s_name, header=3)
        df['Setting'] = s_name
        df['Confirmation_DT'] = pd.to_datetime(df['Confirmation Time'])
        settings_data[s_name] = df
        all_signals_list.append(df[['Confirmation Time', 'Confirmation_DT', 'Signal Direction', 'Confirmation Spot Close']])
        
    combined = pd.concat(all_signals_list, ignore_index=True)
    unique_sigs = combined.drop_duplicates(subset=['Confirmation Time', 'Signal Direction']).copy()
    unique_sigs['Year'] = unique_sigs['Confirmation_DT'].dt.year.astype(str)
    print(f"Total trade instances across 21 settings: {len(combined):,}")
    print(f"Total unique (Confirmation_Time, Signal_Direction) events: {len(unique_sigs):,}")
    return setting_sheets, settings_data, unique_sigs


def process_unique_signals_duckdb(unique_sigs: pd.DataFrame, raw_sell: pd.DataFrame, raw_buy: pd.DataFrame):
    print("\n" + "=" * 75)
    print("PRE-COMPUTING SPREAD CANDLES & DECAY TRIGGERS VIA DUCKDB (2021-2026)")
    print("=" * 75)
    
    signals_lookup = {}
    total_start = time.time()
    total_processed = 0
    total_found = 0
    
    for yr in YEARS:
        db_path = DUCKDB_DIR / f"nifty_options_greeks_{yr}.duckdb"
        if not db_path.exists():
            print(f"[SKIP] Database not found: {db_path.name}")
            continue
            
        yr_sigs = unique_sigs[unique_sigs['Year'] == yr]
        if yr_sigs.empty:
            continue
            
        print(f"\nProcessing Year {yr}: {len(yr_sigs):,} signals from {db_path.name} ...")
        con = duckdb.connect(str(db_path), read_only=True)
        yr_start = time.time()
        yr_found = 0
        
        for idx, (_, row) in enumerate(yr_sigs.iterrows(), 1):
            c_time_str = str(row['Confirmation Time']).strip()
            sig_dir = str(row['Signal Direction']).strip().upper()
            conf_dt = row['Confirmation_DT']
            spot_close = float(row['Confirmation Spot Close']) if pd.notnull(row['Confirmation Spot Close']) else None
            
            key = (c_time_str, sig_dir)
            total_processed += 1
            
            # Raw Exit matching
            exit_dt, exit_spot, exit_sig = get_raw_exit(sig_dir, conf_dt, raw_sell, raw_buy)
            spot_pnl = None
            if spot_close is not None and exit_spot is not None:
                spot_pnl = round(exit_spot - spot_close if sig_dir == 'BUY' else spot_close - exit_spot, 2)
                
            opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
            exp_date, _ = get_expiry_date(conf_dt.date())
            exp_str = str(exp_date)
            end_min = conf_dt + timedelta(seconds=59)
            
            # 1. Strike Selection at confirmation minute
            q_s = f"""
                SELECT strike, delta, open, close
                FROM nifty_options
                WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                  AND expiry = '{exp_str}' AND option_type = '{opt_type}'
            """
            try:
                df_s = con.execute(q_s).df()
            except Exception:
                df_s = pd.DataFrame()
                
            if df_s.empty:
                # Fallback to nearest available expiry in DB
                try:
                    q_avail_exp = f"""
                        SELECT distinct expiry FROM nifty_options
                        WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                          AND expiry >= '{conf_dt.date()}' ORDER BY expiry LIMIT 1
                    """
                    res_exp = con.execute(q_avail_exp).fetchall()
                    if res_exp:
                        exp_str = str(res_exp[0][0])
                        df_s = con.execute(f"""
                            SELECT strike, delta, open, close
                            FROM nifty_options
                            WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                              AND expiry = '{exp_str}' AND option_type = '{opt_type}'
                        """).df()
                except Exception:
                    pass
                    
            if df_s.empty:
                signals_lookup[key] = {
                    'status': 'NO_DATA',
                    'initial_spread_open': None,
                    'sell_strike': None, 'buy_strike': None,
                    'exit_dt': exit_dt, 'exit_spot': exit_spot, 'spot_pnl': spot_pnl,
                    'triggers': {}
                }
                continue
                
            df_s['d35'] = (df_s['delta'].abs() - 0.35).abs()
            df_s['d15'] = (df_s['delta'].abs() - 0.15).abs()
            s_row = df_s.sort_values('d35').iloc[0]
            b_row = df_s.sort_values('d15').iloc[0]
            sell_k = int(s_row['strike'])
            buy_k = int(b_row['strike'])
            s0 = round(float(s_row['open']) - float(b_row['open']), 2)
            
            # 2. 75-Minute Spread Window Query
            end_75 = min(conf_dt + timedelta(minutes=75), conf_dt.replace(hour=15, minute=30, second=0))
            q_w = f"""
                SELECT timestamp, strike, open, close
                FROM nifty_options
                WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_75}'
                  AND expiry = '{exp_str}' AND strike IN ({sell_k}, {buy_k}) AND option_type = '{opt_type}'
                ORDER BY timestamp, strike
            """
            try:
                df_w = con.execute(q_w).df()
            except Exception:
                df_w = pd.DataFrame()
                
            if df_w.empty:
                signals_lookup[key] = {
                    'status': 'NO_WINDOW_DATA',
                    'initial_spread_open': s0,
                    'sell_strike': sell_k, 'buy_strike': buy_k,
                    'exit_dt': exit_dt, 'exit_spot': exit_spot, 'spot_pnl': spot_pnl,
                    'triggers': {}
                }
                continue
                
            piv = df_w.pivot_table(index='timestamp', columns='strike', values=['open', 'close'])
            piv.columns = [f'{col[0]}_{int(col[1])}' for col in piv.columns]
            
            if f'close_{sell_k}' not in piv.columns or f'close_{buy_k}' not in piv.columns:
                signals_lookup[key] = {
                    'status': 'MISSING_LEG',
                    'initial_spread_open': s0,
                    'sell_strike': sell_k, 'buy_strike': buy_k,
                    'exit_dt': exit_dt, 'exit_spot': exit_spot, 'spot_pnl': spot_pnl,
                    'triggers': {}
                }
                continue
                
            piv = piv.ffill()
            piv['sp_close'] = piv[f'close_{sell_k}'] - piv[f'close_{buy_k}']
            piv['sp_open'] = piv[f'open_{sell_k}'] - piv[f'open_{buy_k}']
            
            # Slice excluding candle 0 (the confirmation candle itself)
            cand_slice = piv['sp_close'].iloc[1:]
            triggers_dict = {}
            
            for d in DECAY_POINTS:
                target_price = round(s0 - d, 2)
                trigs = cand_slice[cand_slice <= target_price]
                if not trigs.empty:
                    trig_ts = trigs.index[0]
                    mins_to_trig = round((trig_ts - conf_dt).total_seconds() / 60.0, 1)
                    pos = piv.index.get_loc(trig_ts)
                    if pos + 1 < len(piv):
                        exec_ts = piv.index[pos + 1]
                        exec_open = round(float(piv.iloc[pos + 1]['sp_open']), 2)
                    else:
                        exec_ts = trig_ts + timedelta(minutes=1)
                        exec_open = round(float(trigs.iloc[0]), 2)
                    triggers_dict[d] = {
                        'triggered': True,
                        'minutes': mins_to_trig,
                        'trig_ts': trig_ts,
                        'exec_ts': exec_ts,
                        'exec_price': exec_open
                    }
                else:
                    triggers_dict[d] = {
                        'triggered': False,
                        'minutes': 999.0,
                        'trig_ts': None,
                        'exec_ts': None,
                        'exec_price': None
                    }
                    
            signals_lookup[key] = {
                'status': 'OK',
                'initial_spread_open': s0,
                'sell_strike': sell_k, 'buy_strike': buy_k,
                'exit_dt': exit_dt, 'exit_spot': exit_spot, 'spot_pnl': spot_pnl,
                'triggers': triggers_dict
            }
            yr_found += 1
            total_found += 1
            
            if idx % 200 == 0 or idx == len(yr_sigs):
                el = time.time() - yr_start
                rate = idx / el if el > 0 else 0
                print(f"[{yr}] {idx}/{len(yr_sigs):,} signals | OK: {yr_found} | {rate:.1f} sig/s")
                
        con.close()
        
    print(f"\nCompleted DuckDB Pre-computation in {(time.time() - total_start):.1f}s.")
    print(f"Total Signals Processed: {total_processed:,} | Successfully Resolved: {total_found:,}")
    return signals_lookup


def run_parametric_grid_optimization(setting_sheets, settings_data, signals_lookup):
    print("\n" + "=" * 75)
    print("RUNNING 21-SETTING PARAMETRIC GRID SWEEP (DECAY x WINDOW)")
    print("=" * 75)
    
    grid_records = []
    best_by_setting = []
    setting_summaries = {}
    
    for s_name in setting_sheets:
        df_trades = settings_data[s_name]
        total_signals = len(df_trades)
        
        # Pre-extract signal entries from lookup
        trade_items = []
        for _, r in df_trades.iterrows():
            c_str = str(r['Confirmation Time']).strip()
            s_dir = str(r['Signal Direction']).strip().upper()
            sig_info = signals_lookup.get((c_str, s_dir), {})
            trade_items.append(sig_info)
            
        setting_grid = []
        
        for d in FOCUSED_DECAY:
            for w in WAIT_WINDOWS:
                trig_count = 0
                mins_list = []
                entry_spreads = []
                spot_pnls = []
                
                for sig in trade_items:
                    trigs = sig.get('triggers', {})
                    t_d = trigs.get(d)
                    if t_d and t_d['triggered'] and t_d['minutes'] <= w:
                        trig_count += 1
                        mins_list.append(t_d['minutes'])
                        entry_spreads.append(t_d['exec_price'])
                        sp_pnl = sig.get('spot_pnl')
                        if sp_pnl is not None:
                            spot_pnls.append(sp_pnl)
                            
                exec_rate = round((trig_count / total_signals) * 100, 2) if total_signals > 0 else 0.0
                avg_mins = round(float(np.mean(mins_list)), 1) if mins_list else 0.0
                avg_entry_sp = round(float(np.mean(entry_spreads)), 2) if entry_spreads else 0.0
                
                # Spot PnL Metrics
                if spot_pnls:
                    wins = sum(1 for p in spot_pnls if p > 0)
                    losses = sum(1 for p in spot_pnls if p < 0)
                    win_rate = round((wins / len(spot_pnls)) * 100, 2)
                    tot_pnl = round(float(np.sum(spot_pnls)), 1)
                    avg_pnl = round(float(np.mean(spot_pnls)), 2)
                    gross_win = sum(p for p in spot_pnls if p > 0)
                    gross_loss = abs(sum(p for p in spot_pnls if p < 0))
                    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 99.0
                else:
                    wins, losses, win_rate = 0, 0, 0.0
                    tot_pnl, avg_pnl, pf = 0.0, 0.0, 0.0
                    
                # Score = Expectancy * Win Rate * (Exec Rate / 100)
                # Balancing high profit per trade with strong sample execution
                score = round((avg_pnl * (win_rate / 100.0) * (exec_rate / 100.0)), 2)
                
                rec = {
                    'Setting': s_name,
                    'Decay_Target_Rs': d,
                    'Waiting_Window_Min': w,
                    'Total_Signals': total_signals,
                    'Triggered_Trades': trig_count,
                    'Expired_Signals': total_signals - trig_count,
                    'Execution_Rate_Pct': exec_rate,
                    'Avg_Mins_To_Trigger': avg_mins,
                    'Avg_Entry_Spread': avg_entry_sp,
                    'Winning_Trades': wins,
                    'Losing_Trades': losses,
                    'Win_Rate_Pct': win_rate,
                    'Total_PnL_Points': tot_pnl,
                    'Avg_PnL_Points': avg_pnl,
                    'Profit_Factor': pf,
                    'Composite_Score': score
                }
                grid_records.append(rec)
                setting_grid.append(rec)
                
        # Find best combination for this setting
        df_set_grid = pd.DataFrame(setting_grid)
        # Primary rank: Total_PnL_Points, then Win_Rate_Pct, then Execution_Rate_Pct
        df_set_sorted = df_set_grid.sort_values(
            by=['Total_PnL_Points', 'Win_Rate_Pct', 'Execution_Rate_Pct'],
            ascending=[False, False, False]
        ).reset_index(drop=True)
        
        best_rec = df_set_sorted.iloc[0].to_dict()
        best_by_setting.append(best_rec)
        setting_summaries[s_name] = df_set_sorted
        
        print(f"[{s_name}] Best: Decay {best_rec['Decay_Target_Rs']} Rs @ {best_rec['Waiting_Window_Min']}m | "
              f"Trig: {best_rec['Triggered_Trades']}/{best_rec['Total_Signals']} ({best_rec['Execution_Rate_Pct']}%) | "
              f"WR: {best_rec['Win_Rate_Pct']}% | PnL: {best_rec['Total_PnL_Points']:+,.1f} pts | Avg: {best_rec['Avg_PnL_Points']:+.2f}")

    df_all_grid = pd.DataFrame(grid_records)
    df_best = pd.DataFrame(best_by_setting)
    
    # Save CSVs
    df_all_grid.to_csv(OUT_GRID_CSV, index=False)
    df_best.to_csv(OUT_BEST_CSV, index=False)
    print(f"\nSaved Flat CSVs: {OUT_GRID_CSV.name} & {OUT_BEST_CSV.name}")
    
    return df_all_grid, df_best, setting_summaries


def create_excel_report(setting_sheets, setting_summaries, df_best):
    print("\n" + "=" * 75)
    print(f"BUILDING MULTI-TAB EXCEL WORKBOOK: {OUT_XLSX.name}")
    print("=" * 75)
    
    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # Remove default sheet
    
    # Styles
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")
    font_subtitle = Font(name="Calibri", size=10, italic=True, color="555555")
    font_sec = Font(name="Calibri", size=11, bold=True, color="1B365D")
    font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True)
    font_reg = Font(name="Calibri", size=10)
    font_best = Font(name="Calibri", size=10, bold=True, color="006100")
    
    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_teal = PatternFill(start_color="008080", end_color="008080", fill_type="solid")
    fill_gold = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    fill_green = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
    
    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    thick_bottom = Border(bottom=Side(style="medium", color="1B365D"))
    
    # -------------------------------------------------------------
    # TAB 1: EXECUTIVE SUMMARY DASHBOARD
    # -------------------------------------------------------------
    ws_dash = wb.create_sheet(title="Executive_Summary_Dashboard")
    ws_dash.views.sheetView[0].showGridLines = True
    
    # Title Block
    ws_dash.cell(row=1, column=1, value="FVG SUPERTREND MULTI-TIMEFRAME (3M-15M) SPREAD DECAY & WAITING WINDOW OPTIMIZER").font = font_title
    ws_dash.cell(row=2, column=1, value="Full-History In-Sample Optimization (2021-2026) | 21 Settings | 630 Total Combinations").font = font_subtitle
    ws_dash.cell(row=3, column=1, value="Decay Target: [1, 2, 3, 5, 7, 10] Rs | Waiting Window: [15, 30, 45, 60, 75] Minutes | Exit: 20M Raw Signal Reversal").font = font_subtitle
    
    # Best Settings Overview Table
    dash_headers = [
        "Rank", "Supertrend Setting", "Optimal Decay (Rs)", "Optimal Window (Min)",
        "Total Signals", "Triggered Trades", "Execution Rate %", "Avg Mins to Trig",
        "Win Rate %", "Total PnL Points", "Avg PnL Points", "Profit Factor", "Composite Score"
    ]
    
    start_r = 5
    for c_idx, h in enumerate(dash_headers, 1):
        cell = ws_dash.cell(row=start_r, column=c_idx, value=h)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
    ws_dash.row_dimensions[start_r].height = 28
    
    # Sort best configurations by Total PnL Points descending
    df_best_sorted = df_best.sort_values(by="Total_PnL_Points", ascending=False).reset_index(drop=True)
    
    for r_idx, r in df_best_sorted.iterrows():
        row_num = start_r + 1 + r_idx
        ws_dash.row_dimensions[row_num].height = 20
        is_top3 = r_idx < 3
        z_fill = fill_green if is_top3 else (fill_zebra if r_idx % 2 == 1 else PatternFill(fill_type=None))
        
        vals = [
            r_idx + 1,
            r['Setting'],
            f"{r['Decay_Target_Rs']} Rs",
            f"{r['Waiting_Window_Min']} min",
            r['Total_Signals'],
            r['Triggered_Trades'],
            f"{r['Execution_Rate_Pct']:.2f}%",
            f"{r['Avg_Mins_To_Trigger']:.1f}",
            f"{r['Win_Rate_Pct']:.2f}%",
            f"{r['Total_PnL_Points']:+,.1f}",
            f"{r['Avg_PnL_Points']:+.2f}",
            f"{r['Profit_Factor']:.2f}",
            f"{r['Composite_Score']:.2f}"
        ]
        
        for c_idx, v in enumerate(vals, 1):
            cell = ws_dash.cell(row=row_num, column=c_idx, value=v)
            cell.font = font_best if is_top3 else font_reg
            cell.border = thin_border
            if z_fill.fill_type:
                cell.fill = z_fill
            cell.alignment = Alignment(horizontal="left" if c_idx == 2 else "center", vertical="center")
            
    # Auto-fit columns
    for col in ws_dash.columns:
        col_letter = get_column_letter(col[0].column)
        max_l = max(len(str(c.value or '')) for c in col)
        ws_dash.column_dimensions[col_letter].width = max(max_l + 3, 12)
        
    # -------------------------------------------------------------
    # TABS 2 to 22: INDIVIDUAL SETTING SHEETS
    # -------------------------------------------------------------
    grid_cols = [
        ("Decay_Target_Rs", "Decay Target (Rs)", "center"),
        ("Waiting_Window_Min", "Wait Window (Min)", "center"),
        ("Total_Signals", "Total Signals", "center"),
        ("Triggered_Trades", "Triggered Trades", "center"),
        ("Expired_Signals", "Expired Signals", "center"),
        ("Execution_Rate_Pct", "Execution Rate %", "center"),
        ("Avg_Mins_To_Trigger", "Avg Mins to Trig", "center"),
        ("Avg_Entry_Spread", "Avg Entry Spread", "center"),
        ("Winning_Trades", "Win Trades", "center"),
        ("Losing_Trades", "Loss Trades", "center"),
        ("Win_Rate_Pct", "Win Rate %", "center"),
        ("Total_PnL_Points", "Total PnL Points", "center"),
        ("Avg_PnL_Points", "Avg PnL Points", "center"),
        ("Profit_Factor", "Profit Factor", "center"),
        ("Composite_Score", "Composite Score", "center")
    ]
    
    for s_name in setting_sheets:
        ws = wb.create_sheet(title=s_name[:31])
        ws.views.sheetView[0].showGridLines = True
        
        # Header block
        ws.cell(row=1, column=1, value=f"PARAMETRIC SPREAD OPTIMIZATION — {s_name}").font = font_title
        ws.cell(row=2, column=1, value="30 Parameter Combinations (6 Decay Points x 5 Waiting Windows) Ranked by Total PnL Points").font = font_subtitle
        
        # Table Header
        h_row = 4
        ws.row_dimensions[h_row].height = 26
        for c_idx, (_, h_text, _) in enumerate(grid_cols, 1):
            cell = ws.cell(row=h_row, column=c_idx, value=h_text)
            cell.font = font_header
            cell.fill = fill_blue
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
            
        df_grid = setting_summaries[s_name]
        
        for r_idx, r in df_grid.iterrows():
            row_num = h_row + 1 + r_idx
            ws.row_dimensions[row_num].height = 19
            is_best = (r_idx == 0)
            z_fill = fill_gold if is_best else (fill_zebra if r_idx % 2 == 1 else PatternFill(fill_type=None))
            
            for c_idx, (col_key, _, align) in enumerate(grid_cols, 1):
                val = r[col_key]
                if 'Pct' in col_key or col_key == 'Execution_Rate_Pct':
                    disp_val = f"{val:.2f}%"
                elif col_key in ['Total_PnL_Points']:
                    disp_val = f"{val:+,.1f}"
                elif col_key in ['Avg_PnL_Points']:
                    disp_val = f"{val:+.2f}"
                else:
                    disp_val = val
                    
                cell = ws.cell(row=row_num, column=c_idx, value=disp_val)
                cell.font = font_best if is_best else font_reg
                cell.border = thin_border
                if z_fill.fill_type:
                    cell.fill = z_fill
                cell.alignment = Alignment(horizontal=align, vertical="center")
                
        # Heatmap / Matrix Block below grid
        matrix_start_r = h_row + len(df_grid) + 3
        ws.cell(row=matrix_start_r, column=1, value="TOTAL PNL MATRIX (Decay Rs vs Waiting Window Minutes)").font = font_sec
        
        # Matrix Header
        m_head_r = matrix_start_r + 1
        ws.cell(row=m_head_r, column=1, value="Decay \\ Window").font = font_bold
        ws.cell(row=m_head_r, column=1).fill = fill_teal
        ws.cell(row=m_head_r, column=1).font = font_header
        ws.cell(row=m_head_r, column=1).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(row=m_head_r, column=1).border = thin_border
        
        for w_idx, w in enumerate(WAIT_WINDOWS, 2):
            cell = ws.cell(row=m_head_r, column=w_idx, value=f"{w} min")
            cell.font = font_header
            cell.fill = fill_teal
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
            
        pnl_matrix = df_grid.pivot(index='Decay_Target_Rs', columns='Waiting_Window_Min', values='Total_PnL_Points')
        for d_idx, d in enumerate(FOCUSED_DECAY):
            curr_r = m_head_r + 1 + d_idx
            ws.cell(row=curr_r, column=1, value=f"{d} Rs").font = font_bold
            ws.cell(row=curr_r, column=1).alignment = Alignment(horizontal="center", vertical="center")
            ws.cell(row=curr_r, column=1).border = thin_border
            
            for w_idx, w in enumerate(WAIT_WINDOWS, 2):
                p_val = pnl_matrix.loc[d, w] if d in pnl_matrix.index and w in pnl_matrix.columns else 0.0
                cell = ws.cell(row=curr_r, column=w_idx, value=f"{p_val:+,.1f}")
                cell.font = font_bold if p_val == df_grid['Total_PnL_Points'].max() else font_reg
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if p_val == df_grid['Total_PnL_Points'].max():
                    cell.fill = fill_gold
                elif p_val > 0:
                    cell.fill = fill_green
                    
        # Auto-fit columns
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_l = max(len(str(c.value or '')) for c in col)
            ws.column_dimensions[col_letter].width = max(max_l + 3, 13)

    wb.save(OUT_XLSX)
    print(f"Workbook successfully saved to: {OUT_XLSX}")


def main():
    start_total = time.time()
    print("=" * 80)
    print("STARTING FULL SPREAD DECAY & WAITING WINDOW OPTIMIZATION (2021-2026)")
    print("=" * 80)
    
    # 1. Load inputs
    raw_sell, raw_buy = load_raw_signals()
    setting_sheets, settings_data, unique_sigs = load_all_setting_trades()
    
    # 2. Query DuckDB & Precompute triggers
    signals_lookup = process_unique_signals_duckdb(unique_sigs, raw_sell, raw_buy)
    
    # 3. Parametric Grid Simulation across 21 settings
    df_all_grid, df_best, setting_summaries = run_parametric_grid_optimization(
        setting_sheets, settings_data, signals_lookup
    )
    
    # 4. Generate Comprehensive Excel Workbook
    create_excel_report(setting_sheets, setting_summaries, df_best)
    
    elapsed = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"OPTIMIZATION COMPLETE IN {elapsed:.1f}s ({elapsed/60.0:.2f} minutes)!")
    print("=" * 80)


if __name__ == "__main__":
    main()
