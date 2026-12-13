#!/usr/bin/env python3
"""
build_all_settings_model_optimization.py
----------------------------------------
Generates a comprehensive multi-tab Excel workbook:
'fvg_all_settings_custom_hawkes_optimization.xlsx'

Features:
1. 'Executive_Summary_Dashboard':
   - Side-by-side performance of all 9 settings under:
     - Baseline (No Filter)
     - High Accuracy Tier (Hawkes Int >= 8.5 OR Score >= 4)
     - Balanced Momentum Tier (Score >= 3 OR Norm >= 0.50)
     - Score >= 3 Filter
     - Hawkes Intensity >= 7.0 Filter
2. 9 Individual Setting Tabs (One per setting):
   Each sheet contains:
   - Top Section: Parametric Grid Sweep Table testing 17 distinct Hawkes model configurations
     ranked by Win Rate, Avg PnL, Total PnL, Profit Factor.
   - Bottom Section: All Trades for that setting with 1-click filter flags:
     - Pass_High_Accuracy (Int >= 8.5 | Score >= 4)
     - Pass_Balanced (Score >= 3 | Norm >= 0.50)
     - Pass_Score_Gte_3 (Score >= 3)
     - Pass_Trend_Aligned (Breakout==1 on BUY, Breakdown==1 on SELL)
"""

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import numpy as np
from pathlib import Path

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
IN_FILE = WORKSPACE_DIR / "fvg_settings_spread_backtest_with_hawkes_2021_2026.xlsx"
OUT_FILE = WORKSPACE_DIR / "fvg_all_settings_custom_hawkes_optimization.xlsx"

SETTINGS_MAP = {
    'ATR 7 Mult 2.25 Wait 3': 'ATR 7 M2.25 W3',
    'ATR 11 Mult 3.75 Wait 5': 'ATR 11 M3.75 W5',
    'ATR 13 Mult 3.75 Wait 3': 'ATR 13 M3.75 W3',
    'ATR 14 Mult 1.75 Wait 4': 'ATR 14 M1.75 W4',
    'ATR 14 Mult 2.50 Wait 5': 'ATR 14 M2.50 W5',
    'ATR 14 Mult 3.25 Wait 6': 'ATR 14 M3.25 W6',
    'ATR 17 Mult 2.25 Wait 4': 'ATR 17 M2.25 W4',
    'ATR 20 Mult 3.50 Wait 5': 'ATR 20 M3.50 W5',
    'ATR 21 Mult 3.25 Wait 5': 'ATR 21 M3.25 W5'
}

CANDIDATE_RULES = [
    ('Baseline (No Filter)', lambda df: df),
    ('High Accuracy: Int >= 8.5 | Score >= 4', lambda df: df[(df['Hawkes_hawkes_intensity'] >= 8.5) | (df['Hawkes_intensity_score'] >= 4)]),
    ('Ultra Accuracy: Hawkes Int >= 9.0', lambda df: df[df['Hawkes_hawkes_intensity'] >= 9.0]),
    ('High Accuracy: Hawkes Int >= 8.5', lambda df: df[df['Hawkes_hawkes_intensity'] >= 8.5]),
    ('High Conviction: Intensity Score >= 4', lambda df: df[df['Hawkes_intensity_score'] >= 4]),
    ('Balanced: Score >= 3 OR Norm >= 0.50', lambda df: df[(df['Hawkes_intensity_score'] >= 3) | (df['Hawkes_normalized_intensity'] >= 0.50)]),
    ('Balanced: Int >= 7.0 OR Score >= 3', lambda df: df[(df['Hawkes_hawkes_intensity'] >= 7.0) | (df['Hawkes_intensity_score'] >= 3)]),
    ('Momentum: Intensity Score >= 3', lambda df: df[df['Hawkes_intensity_score'] >= 3]),
    ('Order Flow: Hawkes Int >= 7.0', lambda df: df[df['Hawkes_hawkes_intensity'] >= 7.0]),
    ('Order Flow: Hawkes Int >= 6.0', lambda df: df[df['Hawkes_hawkes_intensity'] >= 6.0]),
    ('Norm Intensity >= 0.50', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.50]),
    ('Norm Intensity >= 0.40', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.40]),
    ('Trend Aligned (Breakout/Down == 1)', lambda df: df[((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakout'] == 1)) | ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakdown'] == 1))]),
    ('Directional Contra Filtered', lambda df: df[~(((df['Signal_Direction'] == 'BUY') & (df['Hawkes_breakdown'] == 1)) | ((df['Signal_Direction'] == 'SELL') & (df['Hawkes_breakout'] == 1)))]),
    ('Volatility Surge (Vol Spike == 1)', lambda df: df[df['Hawkes_volatility_spike'] == 1]),
    ('Noise Exclusion: Exclude Score 1 & 2', lambda df: df[~df['Hawkes_intensity_score'].isin([1, 2])]),
    ('Noise Exclusion: Norm >= 0.25', lambda df: df[df['Hawkes_normalized_intensity'] >= 0.25])
]


def evaluate_sub(sub_df, base_n):
    n = len(sub_df)
    if n == 0:
        return 0, "0.0%", "0.00%", 0.0, 0.0, 0.0
    wins = (sub_df['PnL'] > 0).sum()
    wr = (wins / n) * 100
    pnl = sub_df['PnL'].sum()
    avg_p = sub_df['PnL'].mean()
    loss = abs(sub_df[sub_df['PnL'] < 0]['PnL'].sum())
    pf = round(sub_df[sub_df['PnL'] > 0]['PnL'].sum() / loss, 2) if loss > 0 else 99.0
    return n, f"{n/base_n*100:.1f}%", f"{wr:.2f}%", round(pnl, 1), round(avg_p, 2), pf


def main():
    print("=" * 80)
    print("BUILDING ALL SETTINGS CUSTOM HAWKES MODEL OPTIMIZATION WORKBOOK")
    print("=" * 80)

    xl = pd.ExcelFile(IN_FILE)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # Styles
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")
    font_subtitle = Font(name="Calibri", size=10, italic=True, color="555555")
    font_sec = Font(name="Calibri", size=12, bold=True, color="1B365D")
    font_head = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_reg = Font(name="Calibri", size=11)

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
    fill_green = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
    fill_light_green = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fill_yellow = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    fill_zebra = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    thin_border_side = Side(style="thin", color="D3D3D3")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)

    # -------------------------------------------------------------------------
    # 1. Executive Summary Dashboard
    # -------------------------------------------------------------------------
    ws_exec = wb.create_sheet(title="Executive_Summary")
    ws_exec.views.sheetView[0].showGridLines = True

    ws_exec["A1"] = "ALL 9 SETTINGS HAWKES MODEL PARAMETER OPTIMIZATION DASHBOARD"
    ws_exec["A1"].font = font_title
    ws_exec["A2"] = "Comparing Baseline vs High Accuracy & Balanced Model Thresholds across each Supertrend Setting"
    ws_exec["A2"].font = font_subtitle

    headers_exec = [
        "Setting Name",
        "Baseline Trades", "Baseline WinRate", "Baseline Avg PnL",
        "High Accuracy Trades (Int>=8.5|S>=4)", "High Acc WinRate", "High Acc Avg PnL", "WinRate Boost (High)", "Avg PnL Boost (High)",
        "Balanced Trades (S>=3|Norm>=0.5)", "Balanced WinRate", "Balanced Total PnL", "Balanced Avg PnL", "WinRate Boost (Bal)"
    ]

    for c_i, h in enumerate(headers_exec, 1):
        c = ws_exec.cell(row=4, column=c_i, value=h)
        c.font = font_head
        c.fill = fill_navy
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = thin_border
    ws_exec.row_dimensions[4].height = 32

    r_idx = 5
    setting_dfs = {}

    for s_name in SETTINGS_MAP.keys():
        df_s = pd.read_excel(IN_FILE, sheet_name=s_name)
        df_s['is_win'] = df_s['PnL'] > 0
        setting_dfs[s_name] = df_s

        b_n = len(df_s)
        b_wr = (df_s['is_win'].sum() / b_n) * 100
        b_avg = df_s['PnL'].mean()

        # High Acc
        high_df = df_s[(df_s['Hawkes_hawkes_intensity'] >= 8.5) | (df_s['Hawkes_intensity_score'] >= 4)]
        h_n = len(high_df)
        h_wr = (high_df['is_win'].sum() / h_n) * 100 if h_n > 0 else 0
        h_avg = high_df['PnL'].mean() if h_n > 0 else 0

        # Balanced
        bal_df = df_s[(df_s['Hawkes_intensity_score'] >= 3) | (df_s['Hawkes_normalized_intensity'] >= 0.50)]
        bal_n = len(bal_df)
        bal_wr = (bal_df['is_win'].sum() / bal_n) * 100 if bal_n > 0 else 0
        bal_pnl = bal_df['PnL'].sum() if bal_n > 0 else 0
        bal_avg = bal_df['PnL'].mean() if bal_n > 0 else 0

        row_vals = [
            s_name,
            b_n, f"{b_wr:.2f}%", round(b_avg, 2),
            h_n, f"{h_wr:.2f}%", round(h_avg, 2), f"{h_wr - b_wr:+.2f}%", f"{h_avg - b_avg:+.2f}",
            bal_n, f"{bal_wr:.2f}%", round(bal_pnl, 1), round(bal_avg, 2), f"{bal_wr - b_wr:+.2f}%"
        ]

        for c_i, val in enumerate(row_vals, 1):
            c = ws_exec.cell(row=r_idx, column=c_i, value=val)
            c.font = font_reg
            c.border = thin_border
            c.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center")
            if c_i in [6, 8]:
                c.fill = fill_green
                c.font = font_bold
            elif c_i in [11, 14]:
                c.fill = fill_light_green
            elif r_idx % 2 == 0:
                c.fill = fill_zebra
        ws_exec.row_dimensions[r_idx].height = 20
        r_idx += 1

    for col in ws_exec.columns:
        max_len = max(len(str(cell.value or '')) for cell in col[:15])
        col_letter = get_column_letter(col[0].column)
        ws_exec.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # -------------------------------------------------------------------------
    # 2. Individual Setting Sheets (9 Tabs)
    # -------------------------------------------------------------------------
    for s_name, tab_name in SETTINGS_MAP.items():
        print(f"Building dedicated sheet for '{s_name}' ...")
        df_s = setting_dfs[s_name].copy()
        base_n = len(df_s)

        ws = wb.create_sheet(title=tab_name[:31])
        ws.views.sheetView[0].showGridLines = True

        # Sheet Header
        ws["A1"] = f"OPTIMIZATION & TRADES: {s_name.upper()}"
        ws["A1"].font = font_title
        ws["A2"] = f"Base Trades: {base_n:,} | Base Win Rate: {df_s['is_win'].mean()*100:.2f}% | Base Total PnL: {df_s['PnL'].sum():,.1f} pts | Base Avg PnL: {df_s['PnL'].mean():.2f} pts"
        ws["A2"].font = font_subtitle

        # SECTION A: Parametric Grid Sweep Table
        ws["A4"] = "SECTION A: HAWKES MODEL PARAMETER SWEEP (RANKED BY MODEL ACCURACY & EXPECTANCY)"
        ws["A4"].font = font_sec

        sweep_headers = [
            "Rank", "Hawkes Model Parameter Rule", "Trades Remaining", "Trades % Retained",
            "Win Rate (Accuracy)", "Win Rate Delta", "Total PnL Points", "Avg PnL / Trade", "Avg PnL Delta", "Profit Factor"
        ]

        for c_i, h in enumerate(sweep_headers, 1):
            c = ws.cell(row=5, column=c_i, value=h)
            c.font = font_head
            c.fill = fill_navy
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = thin_border
        ws.row_dimensions[5].height = 28

        # Evaluate all rules for this setting
        rule_evals = []
        base_wr_val = df_s['is_win'].mean() * 100
        base_avg_val = df_s['PnL'].mean()

        for r_name, r_fn in CANDIDATE_RULES:
            sub = r_fn(df_s)
            n, pct_s, wr_s, pnl_s, avg_s, pf_s = evaluate_sub(sub, base_n)
            wr_float = float(wr_s.replace('%', ''))
            wr_delta = wr_float - base_wr_val
            avg_delta = avg_s - base_avg_val
            rule_evals.append({
                'name': r_name, 'n': n, 'pct': pct_s, 'wr': wr_s, 'wr_d': f"{wr_delta:+.2f}%",
                'pnl': pnl_s, 'avg': avg_s, 'avg_d': f"{avg_delta:+.2f}", 'pf': pf_s, 'wr_num': wr_float
            })

        # Sort: Keep Baseline first, then sort remaining by Win Rate descending
        base_rule = rule_evals[0]
        other_rules = sorted(rule_evals[1:], key=lambda x: x['wr_num'], reverse=True)
        sorted_rules = [base_rule] + other_rules

        r_curr = 6
        for rank_i, r_data in enumerate(sorted_rules):
            rank_str = "Baseline" if rank_i == 0 else f"#{rank_i}"
            vals = [
                rank_str, r_data['name'], r_data['n'], r_data['pct'],
                r_data['wr'], r_data['wr_d'] if rank_i > 0 else "0.00%",
                r_data['pnl'], r_data['avg'], r_data['avg_d'] if rank_i > 0 else "+0.00", r_data['pf']
            ]
            for c_i, val in enumerate(vals, 1):
                c = ws.cell(row=r_curr, column=c_i, value=val)
                c.font = font_bold if rank_i in [1, 2, 3] else font_reg
                c.border = thin_border
                c.alignment = Alignment(horizontal="left" if c_i == 2 else "center", vertical="center")
                if rank_i in [1, 2]:
                    c.fill = fill_green
                elif rank_i in [3, 4, 5]:
                    c.fill = fill_light_green
                elif rank_i == 0:
                    c.fill = fill_yellow
                elif r_curr % 2 == 0:
                    c.fill = fill_zebra
            ws.row_dimensions[r_curr].height = 19
            r_curr += 1

        # Add Filter Flags to df_s for SECTION B
        df_s['Pass_High_Accuracy'] = np.where((df_s['Hawkes_hawkes_intensity'] >= 8.5) | (df_s['Hawkes_intensity_score'] >= 4), "YES", "NO")
        df_s['Pass_Balanced'] = np.where((df_s['Hawkes_intensity_score'] >= 3) | (df_s['Hawkes_normalized_intensity'] >= 0.50), "YES", "NO")
        df_s['Pass_Score_Gte_3'] = np.where(df_s['Hawkes_intensity_score'] >= 3, "YES", "NO")
        df_s['Pass_Trend_Aligned'] = np.where(((df_s['Signal_Direction'] == 'BUY') & (df_s['Hawkes_breakout'] == 1)) | ((df_s['Signal_Direction'] == 'SELL') & (df_s['Hawkes_breakdown'] == 1)), "YES", "NO")

        # SECTION B: Detailed Trades with Filter Gates
        r_curr += 2
        ws.cell(row=r_curr, column=1, value="SECTION B: DETAILED TRADES WITH HAWKES MODEL GATES (USE FILTERS IN ROW TO SELECT SPECIFIC MODEL REGIME)").font = font_sec
        r_curr += 1

        trade_cols = [
            ('Trade_ID', 'Trade ID'),
            ('Signal_Direction', 'Direction'),
            ('Date', 'Trade Date'),
            ('EntryTimestamp', 'Entry Timestamp'),
            ('EntryPrice', 'Entry Spread Price'),
            ('ExitTimestamp', 'Exit Timestamp'),
            ('ExitPrice', 'Exit Price'),
            ('PnL', 'PnL (Points)'),
            ('Return_Pct', 'Return %'),
            ('Pass_High_Accuracy', 'Pass High Accuracy (Int>=8.5|S>=4)'),
            ('Pass_Balanced', 'Pass Balanced (S>=3|Norm>=0.5)'),
            ('Pass_Score_Gte_3', 'Pass Score >= 3'),
            ('Pass_Trend_Aligned', 'Pass Trend Aligned'),
            ('Hawkes_Candle_Time', 'Hawkes -1 Candle Time'),
            ('Hawkes_intensity_score', 'Intensity Score'),
            ('Hawkes_hawkes_intensity', 'Hawkes Intensity'),
            ('Hawkes_normalized_intensity', 'Normalized Intensity'),
            ('Hawkes_breakout', 'Breakout'),
            ('Hawkes_breakdown', 'Breakdown'),
            ('Hawkes_volatility_spike', 'Vol Spike'),
            ('Hawkes_momentum_burst', 'Momentum Burst'),
            ('SellLeg', 'Sell Leg Option'),
            ('BuyLeg', 'Buy Leg Option')
        ]

        t_head_row = r_curr
        for c_i, (_, display_h) in enumerate(trade_cols, 1):
            c = ws.cell(row=t_head_row, column=c_i, value=display_h)
            c.font = font_head
            c.fill = fill_blue if 'Pass' in display_h else fill_navy
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = thin_border
        ws.row_dimensions[t_head_row].height = 28
        r_curr += 1

        for _, tr in df_s.iterrows():
            for c_i, (raw_col, _) in enumerate(trade_cols, 1):
                val = tr.get(raw_col, '')
                if pd.isna(val) or str(val).strip() in ['nan', 'None']:
                    val = ''
                c = ws.cell(row=r_curr, column=c_i, value=val)
                c.font = font_reg
                c.border = thin_border

                if any(k in raw_col for k in ['Time', 'Date', 'Direction', 'Pass', 'ID', 'spike', 'burst', 'break']):
                    c.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    c.alignment = Alignment(horizontal="right", vertical="center")

                # Highlight flags
                if 'Pass' in raw_col:
                    if val == 'YES':
                        c.fill = fill_light_green
                        c.font = font_bold
                    else:
                        c.fill = fill_zebra
                elif raw_col == 'PnL':
                    if isinstance(val, (int, float)):
                        if val > 0:
                            c.font = Font(name="Calibri", size=11, bold=True, color="006100")
                        elif val < 0:
                            c.font = Font(name="Calibri", size=11, bold=True, color="9C0006")
                elif r_curr % 2 == 0:
                    c.fill = fill_zebra
            ws.row_dimensions[r_curr].height = 18
            r_curr += 1

        # Column widths
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col[:min(len(col), 50)])
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 26)

    # Save
    print(f"\nSaving final multi-tab optimization workbook: {OUT_FILE.name} ...")
    wb.save(OUT_FILE)
    print("SUCCESS: Full optimization workbook saved cleanly!")


if __name__ == '__main__':
    main()
