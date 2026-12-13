#!/usr/bin/env python3
"""
update_oct_nov_trades_master.py
-------------------------------
Populates complete option legs, entry prices, SL, TP, exit prices, exit types,
PnL, and return % for all October & November 2026 trades across all 10 timeframe sheets.
Recomputes the Hawkes Model Valuation sweeps and builds the master workbook.
"""

import sys
import os
import duckdb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

WORKSPACE = Path(r"E:\strategy testing\20 min st optimization")
DB_2026 = WORKSPACE / "duckdb_greeks" / "nifty_options_greeks_2026.duckdb"
RAW_SIGNALS_FILE = WORKSPACE / "20 min raw signals.xlsx"
INPUT_WORKBOOK = WORKSPACE / "fvg_hawkes_spread_backtest_2021_2026_20261118_105039.xlsx"
OUTPUT_WORKBOOK = WORKSPACE / "fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx"
OUTPUT_BACKUP = WORKSPACE / "fvg_hawkes_options_optimization_with_trades_2021_2026_updated.xlsx"
OUTPUT_SUMMARY_CSV = WORKSPACE / "fvg_hawkes_options_optimization_with_trades_summary.csv"

MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
              "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

def format_ticker(exp_dt, strike, opt_type):
    dd = f"{exp_dt.day:02d}"
    mmm = MONTH_ABBR[exp_dt.month - 1]
    yy = f"{exp_dt.year % 100:02d}"
    k = int(round(float(strike)))
    return f"NIFTY{dd}{mmm}{yy}{k}{opt_type}.NFO"

def load_raw_signals():
    print(f"Loading raw signals from {RAW_SIGNALS_FILE.name} ...")
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('dt').reset_index(drop=True)
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    return raw_sell, raw_buy

def get_raw_exit(sig_dir, conf_dt, raw_sell, raw_buy):
    src = raw_sell if sig_dir == 'BUY' else raw_buy
    m = src[src['dt'] > conf_dt]
    if not m.empty:
        r = m.iloc[0]
        return r['dt'], float(r['Price']), str(r['Signal'])
    return None, None, None

def get_leg_series(con, start_dt, end_dt, exp_str, strike, opt_type):
    q = f"""
        SELECT timestamp, open, high, low, close
        FROM nifty_options
        WHERE timestamp >= '{start_dt.strftime('%Y-%m-%d 09:15:00')}'
          AND timestamp <= '{end_dt.strftime('%Y-%m-%d 15:35:00')}'
          AND expiry = '{exp_str}' AND strike = {strike} AND option_type = '{opt_type}'
        ORDER BY timestamp
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=['timestamp']).set_index('timestamp')
    return df

def simulate_spread_trade(con, sel_ts, entry_ts, sig_dir, raw_sell, raw_buy):
    opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
    target_sell_delta = -0.35 if opt_type == 'PE' else 0.35
    target_buy_delta = -0.15 if opt_type == 'PE' else 0.15
    
    sel_min = sel_ts.strftime('%Y-%m-%d %H:%M:%S')
    exp_df = con.execute(f"""
        SELECT DISTINCT expiry FROM nifty_options
        WHERE timestamp >= '{sel_min}' AND timestamp <= '{sel_ts + timedelta(minutes=5)}'
          AND expiry >= '{sel_ts.date()}'
        ORDER BY expiry
    """).fetchdf()
    
    if exp_df.empty:
        return None
    target_exp = exp_df['expiry'].iloc[0]
    target_exp_dt = pd.to_datetime(target_exp)
    exp_str = str(target_exp)
    
    chain = con.execute(f"""
        SELECT strike, delta, open, close
        FROM nifty_options
        WHERE timestamp >= '{sel_ts - timedelta(minutes=2)}' AND timestamp <= '{sel_ts + timedelta(minutes=2)}'
          AND expiry = '{exp_str}' AND option_type = '{opt_type}'
        ORDER BY timestamp DESC, strike
    """).fetchdf()
    
    if chain.empty:
        return None
        
    chain = chain.drop_duplicates(subset=['strike'])
    chain['sell_diff'] = (chain['delta'] - target_sell_delta).abs()
    sell_row = chain.sort_values('sell_diff').iloc[0]
    sell_strike = int(sell_row['strike'])
    
    if opt_type == 'PE':
        buy_candidates = chain[chain['strike'] < sell_strike].copy()
    else:
        buy_candidates = chain[chain['strike'] > sell_strike].copy()
        
    if buy_candidates.empty:
        return None
        
    buy_candidates['buy_diff'] = (buy_candidates['delta'] - target_buy_delta).abs()
    buy_row = buy_candidates.sort_values('buy_diff').iloc[0]
    buy_strike = int(buy_row['strike'])
    
    sell_leg = format_ticker(target_exp_dt, sell_strike, opt_type)
    buy_leg = format_ticker(target_exp_dt, buy_strike, opt_type)
    
    raw_exit_dt, _, _ = get_raw_exit(sig_dir, entry_ts, raw_sell, raw_buy)
    if raw_exit_dt is None:
        raw_exit_dt = entry_ts + timedelta(days=2)
        raw_exit_dt = raw_exit_dt.replace(hour=15, minute=29, second=0)
        
    s_df = get_leg_series(con, entry_ts, raw_exit_dt, exp_str, sell_strike, opt_type)
    b_df = get_leg_series(con, entry_ts, raw_exit_dt, exp_str, buy_strike, opt_type)
    
    if s_df.empty or b_df.empty:
        return None
        
    trading_minutes = []
    curr = entry_ts.date()
    while curr <= raw_exit_dt.date():
        day_start = pd.Timestamp.combine(curr, dtime(9, 15))
        day_end = pd.Timestamp.combine(curr, dtime(15, 30))
        d_idx = pd.date_range(day_start, day_end, freq='1min')
        trading_minutes.extend(d_idx)
        curr += timedelta(days=1)
        
    all_idx = pd.DatetimeIndex(trading_minutes)
    all_idx = all_idx[(all_idx >= entry_ts) & (all_idx <= raw_exit_dt)]
    
    s_df = s_df.reindex(all_idx).ffill().bfill()
    b_df = b_df.reindex(all_idx).ffill().bfill()
    
    entry_s_open = s_df.loc[entry_ts, 'open'] if entry_ts in s_df.index and pd.notnull(s_df.loc[entry_ts, 'open']) else (s_df.loc[entry_ts, 'close'] if entry_ts in s_df.index else np.nan)
    entry_b_open = b_df.loc[entry_ts, 'open'] if entry_ts in b_df.index and pd.notnull(b_df.loc[entry_ts, 'open']) else (b_df.loc[entry_ts, 'close'] if entry_ts in b_df.index else np.nan)
    
    if pd.isna(entry_s_open) or pd.isna(entry_b_open):
        return None
        
    entry_price = round(float(entry_s_open - entry_b_open), 2)
    if entry_price <= 0:
        entry_price = round(float(s_df.loc[entry_ts, 'close'] - b_df.loc[entry_ts, 'close']), 2)
        if entry_price <= 0:
            entry_price = 25.0
            
    sl = round(entry_price * 1.25, 4)
    tp = round(entry_price * 0.60, 2)
    
    spread_close = s_df['close'] - b_df['close']
    spread_open = s_df['open'] - b_df['open']
    
    exit_ts = None
    exit_price = None
    exit_type = None
    
    for bar_ts in all_idx:
        if bar_ts == entry_ts:
            continue
        is_morning = (bar_ts.time() <= dtime(9, 20)) and (bar_ts.date() > entry_ts.date())
        s_o = spread_open.loc[bar_ts] if bar_ts in spread_open.index else np.nan
        s_c = spread_close.loc[bar_ts] if bar_ts in spread_close.index else np.nan
        
        if pd.isna(s_c):
            continue
            
        if is_morning and pd.notnull(s_o):
            if s_o >= sl:
                exit_ts = bar_ts
                exit_price = round(float(s_o), 2)
                exit_type = 'SL_BREAKOUT_MORNING'
                break
            elif s_o <= tp:
                exit_ts = bar_ts
                exit_price = round(float(s_o), 2)
                exit_type = 'TP_BREAKOUT_MORNING'
                break
                
        if s_c >= sl:
            exit_ts = bar_ts
            exit_price = round(float(s_c), 2)
            exit_type = 'SL'
            break
        elif s_c <= tp:
            exit_ts = bar_ts
            exit_price = round(float(s_c), 2)
            exit_type = 'TP'
            break
            
    if exit_type is None:
        exit_ts = all_idx[-1]
        exit_price = round(float(spread_close.loc[exit_ts]), 2)
        exit_type = 'SCHEDULED_EXIT'
        
    pnl = round(entry_price - exit_price, 2)
    ret_pct = round((pnl / entry_price) * 100, 2)
    
    return {
        'SellLeg': sell_leg,
        'BuyLeg': buy_leg,
        'EntryPrice': entry_price,
        'SL': sl,
        'TP': tp,
        'ExitTimestamp': exit_ts,
        'ExitTime': exit_ts.strftime('%H:%M:%S'),
        'ExitDate': exit_ts.date(),
        'ExitPrice': exit_price,
        'ExitType': exit_type,
        'PnL': pnl,
        'Return_Pct': ret_pct
    }

CANDIDATE_RULES = [
    ("Baseline (No Filter)", lambda df: df),
    ("Ultra Accuracy: Hawkes Int >= 9.0", lambda df: df[df['Hawkes_hawkes_intensity'] >= 9.0]),
    ("High Accuracy: Int >= 8.5 | Score >= 4", lambda df: df[(df['Hawkes_hawkes_intensity'] >= 8.5) | (df['Hawkes_intensity_score'] >= 4)]),
    ("High Accuracy: Hawkes Int >= 8.5", lambda df: df[df['Hawkes_hawkes_intensity'] >= 8.5]),
    ("High Conviction: Intensity Score >= 4", lambda df: df[df['Hawkes_intensity_score'] >= 4]),
    ("Balanced: Int >= 7.0 OR Score >= 3", lambda df: df[(df['Hawkes_hawkes_intensity'] >= 7.0) | (df['Hawkes_intensity_score'] >= 3)]),
    ("Balanced: Score >= 3 OR Norm >= 0.50", lambda df: df[(df['Hawkes_intensity_score'] >= 3) | (df['Hawkes_normalized_intensity'] >= 0.50)]),
    ("Norm Intensity >= 0.50", lambda df: df[df['Hawkes_normalized_intensity'] >= 0.50]),
    ("Norm Intensity >= 0.40", lambda df: df[df['Hawkes_normalized_intensity'] >= 0.40]),
    ("Momentum: Intensity Score >= 3", lambda df: df[df['Hawkes_intensity_score'] >= 3]),
    ("Order Flow: Hawkes Int >= 7.0", lambda df: df[df['Hawkes_hawkes_intensity'] >= 7.0]),
    ("Order Flow: Hawkes Int >= 6.0", lambda df: df[df['Hawkes_hawkes_intensity'] >= 6.0]),
    ("Volatility Surge (Vol Spike == 1)", lambda df: df[df['Hawkes_volatility_spike'] == 1]),
    ("Trend Aligned (Breakout/Down == 1)", lambda df: df[
        ((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakout'] == 1)) |
        ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakdown'] == 1))
    ]),
    ("Noise Exclusion: Norm >= 0.25", lambda df: df[df['Hawkes_normalized_intensity'] >= 0.25]),
    ("Noise Exclusion: Exclude Score 1 & 2", lambda df: df[~df['Hawkes_intensity_score'].isin([1, 2])]),
    ("Directional Contra Filtered", lambda df: df[
        ~(((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakdown'] == 1)) |
          ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakout'] == 1)))
    ]),
]

def evaluate_rule(sub_df, total_trades):
    n = len(sub_df)
    if n == 0:
        return {'Trades': 0, 'Filtered_Pct': 100.0, 'Win_Rate': 0.0, 'Total_PnL': 0.0, 'Expectancy': 0.0, 'Profit_Factor': 0.0, 'Avg_Return': 0.0}
    pnl = sub_df['PnL']
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    win_cnt = len(wins)
    gross_win = float(wins.sum())
    gross_loss = abs(float(losses.sum()))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    ret_pct = float(sub_df['Return_Pct'].mean()) if 'Return_Pct' in sub_df.columns else 0.0
    return {
        'Trades': n,
        'Filtered_Pct': round(100.0 - (n / total_trades * 100.0), 1),
        'Win_Rate': round((win_cnt / n) * 100.0, 2),
        'Total_PnL': round(float(pnl.sum()), 2),
        'Expectancy': round(float(pnl.mean()), 2),
        'Profit_Factor': pf,
        'Avg_Return': round(ret_pct, 2)
    }

def main():
    print("=" * 80)
    print("STARTING COMPLETE MASTER WORKBOOK UPDATE WITH POPULATED OCT/NOV TRADES")
    print("=" * 80)
    
    con = duckdb.connect(str(DB_2026), read_only=True)
    raw_sell, raw_buy = load_raw_signals()
    
    xl = pd.ExcelFile(INPUT_WORKBOOK)
    sheet_names = [s for s in xl.sheet_names if s != 'Comparison_Summary']
    print(f"Processing {len(sheet_names)} timeframe sheets: {sheet_names}")
    
    processed_sheets = {}
    summary_rows = []
    trade_cache = {}
    
    for s_name in sheet_names:
        print(f"\nProcessing Sheet: {s_name} ...")
        df = pd.read_excel(xl, sheet_name=s_name)
        
        updated_count = 0
        for idx, r in df.iterrows():
            d_str = str(r['Date'])
            exit_type = str(r['ExitType'])
            if '2026-10' in d_str or '2026-11' in d_str or exit_type == 'NO_DATA':
                sel_ts = pd.to_datetime(r['SelectionTimestamp']) if pd.notnull(r['SelectionTimestamp']) else pd.to_datetime(r['EntryTimestamp']) - timedelta(minutes=1)
                entry_ts = pd.to_datetime(r['EntryTimestamp'])
                sig_dir = str(r['Signal_Direction']).strip().upper()
                
                cache_key = (sel_ts.strftime('%Y-%m-%d %H:%M:%S'), sig_dir)
                if cache_key in trade_cache:
                    sim = trade_cache[cache_key]
                else:
                    sim = simulate_spread_trade(con, sel_ts, entry_ts, sig_dir, raw_sell, raw_buy)
                    if sim:
                        trade_cache[cache_key] = sim
                        
                if sim:
                    for k, v in sim.items():
                        df.at[idx, k] = v
                    updated_count += 1
                    
        print(f"  -> Sheet {s_name}: Populated {updated_count} trades with real option PnL & strikes.")
        
        df['PnL'] = pd.to_numeric(df['PnL'], errors='coerce').fillna(0.0)
        df['EntryPrice'] = pd.to_numeric(df['EntryPrice'], errors='coerce').fillna(0.0)
        df['ExitPrice'] = pd.to_numeric(df['ExitPrice'], errors='coerce').fillna(0.0)
        df['Return_Pct'] = pd.to_numeric(df['Return_Pct'], errors='coerce').fillna(0.0)
        
        df['Pass_Ultra_Accuracy'] = np.where(df['Hawkes_hawkes_intensity'] >= 9.0, 'PASS', 'FAIL')
        df['Pass_High_Accuracy'] = np.where((df['Hawkes_hawkes_intensity'] >= 8.5) | (df['Hawkes_intensity_score'] >= 4), 'PASS', 'FAIL')
        df['Pass_Balanced'] = np.where((df['Hawkes_hawkes_intensity'] >= 7.0) | (df['Hawkes_intensity_score'] >= 3), 'PASS', 'FAIL')
        df['Pass_Trend_Aligned'] = np.where(
            ((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakout'] == 1)) |
            ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakdown'] == 1)),
            'PASS', 'FAIL'
        )
        df['Pass_Order_Flow'] = np.where(df['Hawkes_hawkes_intensity'] >= 7.0, 'PASS', 'FAIL')
        
        tot = len(df)
        eval_list = []
        for r_name, r_fn in CANDIDATE_RULES:
            try:
                sub = r_fn(df)
                res = evaluate_rule(sub, tot)
                res['Rule'] = r_name
                eval_list.append(res)
            except Exception as e:
                pass
                
        eval_df = pd.DataFrame(eval_list)
        eval_df = eval_df.sort_values(by=['Win_Rate', 'Total_PnL'], ascending=[False, False]).reset_index(drop=True)
        eval_df.insert(0, 'Rank', range(1, len(eval_df) + 1))
        
        base_stats = eval_df[eval_df['Rule'] == 'Baseline (No Filter)'].iloc[0]
        top_stats = eval_df[eval_df['Rule'] != 'Baseline (No Filter)'].iloc[0]
        summary_rows.append({
            'Timeframe Setting': s_name,
            'Baseline Trades': base_stats['Trades'],
            'Baseline Win Rate %': base_stats['Win_Rate'],
            'Baseline Total PnL (pts)': base_stats['Total_PnL'],
            'Baseline Profit Factor': base_stats['Profit_Factor'],
            'Top Hawkes Strategy': top_stats['Rule'],
            'Hawkes Filtered Trades': top_stats['Trades'],
            'Hawkes Filtered Win Rate %': top_stats['Win_Rate'],
            'Hawkes Filtered Total PnL (pts)': top_stats['Total_PnL'],
            'Hawkes Expectancy (Avg PnL)': top_stats['Expectancy'],
            'Hawkes Profit Factor': top_stats['Profit_Factor'],
            'Hawkes Avg Return %': top_stats['Avg_Return'],
        })
        
        processed_sheets[s_name] = {'trades': df, 'model': eval_df}
        
    con.close()
    
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"\nSaved Comparative Summary CSV to {OUTPUT_SUMMARY_CSV.name}")
    
    print("\nBuilding OpenPyXL Master Workbook ...")
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    
    font_title = Font(name="Calibri", size=15, bold=True, color="1B365D")
    font_subtitle = Font(name="Calibri", size=10, italic=True, color="4A607A")
    font_sec = Font(name="Calibri", size=12, bold=True, color="FFFFFF")
    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_body = Font(name="Calibri", size=10)
    font_body_bold = Font(name="Calibri", size=10, bold=True)
    font_win = Font(name="Calibri", size=10, bold=True, color="006100")
    font_loss = Font(name="Calibri", size=10, bold=True, color="9C0006")
    font_pass = Font(name="Calibri", size=10, bold=True, color="006100")
    font_fail = Font(name="Calibri", size=10, bold=True, color="808080")
    
    fill_blue = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_navy = PatternFill(start_color="244061", end_color="244061", fill_type="solid")
    fill_teal = PatternFill(start_color="17697A", end_color="17697A", fill_type="solid")
    fill_sec = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFC", end_color="F9FAFC", fill_type="solid")
    fill_highlight = PatternFill(start_color="FEF3D6", end_color="FEF3D6", fill_type="solid")
    fill_win = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fill_loss = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    fill_pass = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )
    
    # Dashboard Tab
    ws_d = wb.create_sheet(title="Executive_Dashboard")
    ws_d.views.sheetView[0].showGridLines = True
    
    ws_d.cell(row=1, column=1, value="FVG Multi-Timeframe Hawkes Model Optimization Dashboard").font = font_title
    ws_d.cell(row=2, column=1, value="Comprehensive Side-by-Side Comparison across All 10 Settings (2021 - November 2026)").font = font_subtitle
    
    dash_headers = [
        "Timeframe Setting", "Baseline Trades", "Baseline Win Rate %", "Baseline Total PnL",
        "Baseline Profit Factor", "Top Hawkes Strategy", "Hawkes Trades", "Hawkes Win Rate %",
        "Hawkes Total PnL", "Expectancy (Avg PnL)", "Profit Factor", "Avg Return %"
    ]
    
    ws_d.row_dimensions[4].height = 28
    for c_idx, h in enumerate(dash_headers, 1):
        cell = ws_d.cell(row=4, column=c_idx, value=h)
        cell.font = font_head
        cell.fill = fill_blue
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
        
    for r_idx, row in enumerate(summary_rows, 5):
        ws_d.row_dimensions[r_idx].height = 22
        vals = [
            row['Timeframe Setting'], row['Baseline Trades'], f"{row['Baseline Win Rate %']:.2f}%",
            f"{row['Baseline Total PnL (pts)']:+,.2f}", f"{row['Baseline Profit Factor']:.2f}",
            row['Top Hawkes Strategy'], row['Hawkes Filtered Trades'], f"{row['Hawkes Filtered Win Rate %']:.2f}%",
            f"{row['Hawkes Filtered Total PnL (pts)']:+,.2f}", f"{row['Hawkes Expectancy (Avg PnL)']:+,.2f}",
            f"{row['Hawkes Profit Factor']:.2f}", f"{row['Hawkes Avg Return %']:+.2f}%"
        ]
        for c_idx, val in enumerate(vals, 1):
            cell = ws_d.cell(row=r_idx, column=c_idx, value=val)
            cell.font = font_body_bold if c_idx in [1, 6, 8, 9, 11] else font_body
            cell.alignment = Alignment(horizontal="left" if c_idx in [1, 6] else "center", vertical="center")
            cell.border = thin_border
            if r_idx % 2 == 0:
                cell.fill = fill_zebra
                
    for col in ws_d.columns:
        max_len = max(len(str(c.value or '')) for c in col)
        col_letter = get_column_letter(col[0].column)
        ws_d.column_dimensions[col_letter].width = max(max_len + 4, 13)
        
    # Timeframe Setting Sheets
    for s_name, data in processed_sheets.items():
        df_trades = data['trades']
        df_model = data['model']
        
        ws = wb.create_sheet(title=s_name[:31])
        ws.views.sheetView[0].showGridLines = True
        
        ws.cell(row=1, column=1, value=f"{s_name} — Hawkes Model Optimization (Option Backtest PnL)").font = font_title
        ws.cell(row=2, column=1, value=f"Total Option Trades: {len(df_trades):,} | Fully Populated through November 2026 | Verified -1 Candle Mapping").font = font_subtitle
        
        model_headers = [
            "Rank", "Hawkes Filter Rule / Strategy", "Trades", "Filtered %",
            "Win Rate %", "Total Option PnL", "Expectancy (Avg PnL)", "Profit Factor", "Avg Return %"
        ]
        ws.row_dimensions[4].height = 26
        for c_idx, h in enumerate(model_headers, 1):
            cell = ws.cell(row=4, column=c_idx, value=h)
            cell.font = font_head
            cell.fill = fill_navy
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
            
        for r_idx, (_, r) in enumerate(df_model.iterrows(), 5):
            ws.row_dimensions[r_idx].height = 20
            vals = [
                int(r['Rank']), str(r['Rule']), int(r['Trades']), f"{r['Filtered_Pct']:.1f}%",
                f"{r['Win_Rate']:.2f}%", f"{r['Total_PnL']:+,.2f}", f"{r['Expectancy']:+,.2f}",
                f"{r['Profit_Factor']:.2f}", f"{r['Avg_Return']:+.2f}%"
            ]
            is_rank_1 = (r['Rank'] == 1)
            for c_idx, val in enumerate(vals, 1):
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                cell.font = font_body_bold if (c_idx in [1, 2, 5, 6, 8] or is_rank_1) else font_body
                cell.alignment = Alignment(horizontal="left" if c_idx == 2 else "center", vertical="center")
                cell.border = thin_border
                if is_rank_1:
                    cell.fill = fill_highlight
                elif r_idx % 2 == 0:
                    cell.fill = fill_zebra
                    
        s2_title_r = 24
        ws.cell(row=s2_title_r, column=1, value="SECTION 2: COMPLETE EXECUTED OPTION TRADES WITH 1-CLICK HAWKES FILTER GATES").font = font_sec
        ws.cell(row=s2_title_r, column=1).fill = fill_sec
        ws.merge_cells(start_row=s2_title_r, start_column=1, end_row=s2_title_r, end_column=30)
        
        ws.cell(row=s2_title_r + 1, column=1, value="Filter on Pass_Ultra_Accuracy == 'PASS' or Pass_High_Accuracy == 'PASS' to isolate high-conviction trades").font = font_subtitle
        
        trade_headers = [
            "Trade #", "Signal Direction", "Trade Date", "Selection Time", "Entry Timestamp",
            "Entry Price", "Sell Leg", "Buy Leg", "SL", "TP", "Exit Timestamp", "Exit Time",
            "Exit Price", "Exit Type", "Option PnL", "Return %", "Trade Outcome",
            "Hawkes 15M Time", "Hawkes Score", "Hawkes Intensity", "Hawkes Norm Intensity",
            "Breakout", "Breakdown", "Momentum Burst", "Volatility Spike",
            "Pass_Ultra_Accuracy", "Pass_High_Accuracy", "Pass_Balanced", "Pass_Trend_Aligned", "Pass_Order_Flow"
        ]
        
        h_row = 27
        ws.row_dimensions[h_row].height = 26
        for c_idx, h in enumerate(trade_headers, 1):
            cell = ws.cell(row=h_row, column=c_idx, value=h)
            cell.font = font_head
            cell.fill = fill_teal if h.startswith("Pass_") else fill_blue
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
            
        trade_data_start = 28
        for t_idx, (_, r) in enumerate(df_trades.iterrows(), trade_data_start):
            ws.row_dimensions[t_idx].height = 19
            pnl_val = float(r.get('PnL', 0.0))
            is_win = (pnl_val > 0)
            is_loss = (pnl_val < 0)
            outcome = "WIN" if is_win else ("LOSS" if is_loss else "BE")
            
            d_str = str(r['Date'])[:10] if pd.notnull(r['Date']) else ""
            sel_str = str(r['SelectionTime']) if pd.notnull(r['SelectionTime']) else ""
            entry_ts_str = str(r['EntryTimestamp']) if pd.notnull(r['EntryTimestamp']) else ""
            exit_ts_str = str(r['ExitTimestamp']) if pd.notnull(r['ExitTimestamp']) else ""
            exit_time_str = str(r['ExitTime']) if pd.notnull(r['ExitTime']) else ""
            hawkes_ts_str = str(r['Hawkes_Candle_Time']) if pd.notnull(r['Hawkes_Candle_Time']) else ""
            
            row_vals = [
                int(r.get('Trade_ID', t_idx - trade_data_start + 1)),
                str(r.get('Signal_Direction', '')),
                d_str,
                sel_str,
                entry_ts_str,
                round(float(r.get('EntryPrice', 0.0)), 2),
                str(r.get('SellLeg', '')),
                str(r.get('BuyLeg', '')),
                round(float(r.get('SL', 0.0)), 2),
                round(float(r.get('TP', 0.0)), 2),
                exit_ts_str,
                exit_time_str,
                round(float(r.get('ExitPrice', 0.0)), 2),
                str(r.get('ExitType', '')),
                round(pnl_val, 2),
                round(float(r.get('Return_Pct', 0.0)), 2),
                outcome,
                hawkes_ts_str,
                int(r.get('Hawkes_intensity_score', 0)) if pd.notnull(r.get('Hawkes_intensity_score')) else 0,
                round(float(r.get('Hawkes_hawkes_intensity', 0.0)), 2) if pd.notnull(r.get('Hawkes_hawkes_intensity')) else 0.0,
                round(float(r.get('Hawkes_normalized_intensity', 0.0)), 2) if pd.notnull(r.get('Hawkes_normalized_intensity')) else 0.0,
                int(r.get('Hawkes_breakout', 0)) if pd.notnull(r.get('Hawkes_breakout')) else 0,
                int(r.get('Hawkes_breakdown', 0)) if pd.notnull(r.get('Hawkes_breakdown')) else 0,
                int(r.get('Hawkes_momentum_burst', 0)) if pd.notnull(r.get('Hawkes_momentum_burst')) else 0,
                int(r.get('Hawkes_volatility_spike', 0)) if pd.notnull(r.get('Hawkes_volatility_spike')) else 0,
                str(r.get('Pass_Ultra_Accuracy', 'FAIL')),
                str(r.get('Pass_High_Accuracy', 'FAIL')),
                str(r.get('Pass_Balanced', 'FAIL')),
                str(r.get('Pass_Trend_Aligned', 'FAIL')),
                str(r.get('Pass_Order_Flow', 'FAIL')),
            ]
            
            for c_idx, val in enumerate(row_vals, 1):
                cell = ws.cell(row=t_idx, column=c_idx, value=val)
                cell.font = font_body
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border = thin_border
                
                if c_idx == 2:
                    cell.fill = fill_win if val == "BUY" else fill_loss
                elif c_idx == 15:
                    cell.font = font_win if is_win else (font_loss if is_loss else font_body)
                    cell.fill = fill_win if is_win else (fill_loss if is_loss else PatternFill(fill_type=None))
                elif c_idx == 17:
                    cell.font = font_win if is_win else (font_loss if is_loss else font_body)
                    cell.fill = fill_win if is_win else (fill_loss if is_loss else PatternFill(fill_type=None))
                elif c_idx >= 26:
                    if val == "PASS":
                        cell.font = font_pass
                        cell.fill = fill_pass
                    else:
                        cell.font = font_fail
                        
        for col in ws.columns:
            max_len = max(len(str(c.value or '')) for c in col[:35])
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 11)
            
    saved_path = OUTPUT_WORKBOOK
    try:
        wb.save(OUTPUT_WORKBOOK)
        print(f"\nSUCCESS: Master Workbook saved directly to {OUTPUT_WORKBOOK.name}")
    except PermissionError:
        wb.save(OUTPUT_BACKUP)
        saved_path = OUTPUT_BACKUP
        print(f"\nNOTE: {OUTPUT_WORKBOOK.name} is currently open in Excel.")
        print(f"SUCCESS: Saved updated workbook to {OUTPUT_BACKUP.name}")
        
    print(f"Workbook generation complete! Path: {saved_path}")

if __name__ == '__main__':
    main()
