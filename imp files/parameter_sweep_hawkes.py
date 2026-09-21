import os
import sys
import math
import itertools
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Search Space definition (Exactly as requested)
# ---------------------------------------------------------------------------

def get_score_filters():
    return [
        ("score ALL", "ignore", (None,)),
        ("score == 0", "==", (0,)),
        ("score == 1", "==", (1,)),
        ("score == 2", "==", (2,)),
        ("score == 3", "==", (3,)),
        ("score >= 1", ">=", (1,)),
        ("score >= 2", ">=", (2,)),
        ("score >= 3", ">=", (3,)),
        ("score <= 1", "<=", (1,)),
        ("score <= 2", "<=", (2,)),
        ("score between 1 and 2", "between", (1, 2)),
        ("score between 2 and 3", "between", (2, 3)),
        ("score between 3 and 5", "between", (3, 5))
    ]

def get_hawkes_filters():
    return [
        ("hawkes ALL", "ignore", (None,)),
        ("hawkes >= 1.00", ">=", (1.00,)),
        ("hawkes >= 1.25", ">=", (1.25,)),
        ("hawkes >= 1.50", ">=", (1.50,)),
        ("hawkes >= 2.00", ">=", (2.00,)),
        ("hawkes >= 2.25", ">=", (2.25,)),
        ("hawkes >= 2.50", ">=", (2.50,)),
        ("hawkes >= 3.00", ">=", (3.00,)),
        ("hawkes >= 4.00", ">=", (4.00,)),
        ("hawkes between 2 and 3", "between", (2.0, 3.0)),
        ("hawkes between 3 and 4", "between", (3.0, 4.0)),
        ("hawkes between 4 and 5", "between", (4.0, 5.0))
    ]

def get_normalized_filters():
    return [
        ("normalized ALL", "ignore", (None,)),
        ("normalized >= 0.10", ">=", (0.10,)),
        ("normalized >= 0.20", ">=", (0.20,)),
        ("normalized >= 0.30", ">=", (0.30,)),
        ("normalized >= 0.40", ">=", (0.40,)),
        ("normalized >= 0.50", ">=", (0.50,)),
        ("normalized >= 0.60", ">=", (0.60,)),
        ("normalized >= 0.70", ">=", (0.70,)),
        ("normalized between 0.20 and 0.40", "between", (0.20, 0.40)),
        ("normalized between 0.40 and 0.60", "between", (0.40, 0.60)),
        ("normalized between 0.60 and 0.80", "between", (0.60, 0.80))
    ]

# ---------------------------------------------------------------------------
# Main Evaluation Logic
# ---------------------------------------------------------------------------

def main():
    input_path = r"e:\imp files\vwap trdaes itm3 option_WITH_HAWKES_AND_HMM.xlsx"
    output_path = r"e:\imp files\parameter_sweep_hawkes_results.xlsx"
    
    print("Loading option backtest data...")
    df = pd.read_excel(input_path, sheet_name='Naked_ITM3_Hawkes_HMM')
    
    print("Cleaning dataset...")
    df = df.rename(columns={
        'Entry_Time': 'EntryTime',
        'intensity_score_x': 'intensity_score',
        'hawkes_intensity_x': 'hawkes_intensity',
        'normalized_intensity_x': 'normalized_intensity'
    })
    
    core_cols = ['intensity_score', 'hawkes_intensity', 'normalized_intensity', 'PnL', 'EntryTime']
    df = df.dropna(subset=core_cols).copy()
    df = df.drop_duplicates()
    
    # Remove infs
    for col in ['intensity_score', 'hawkes_intensity', 'normalized_intensity', 'PnL']:
        df = df[~np.isinf(df[col])]
        
    df['EntryTime'] = pd.to_datetime(df['EntryTime'], errors='coerce')
    df = df.dropna(subset=['EntryTime'])
    
    # Filter 2021 onward
    df = df[df['EntryTime'] >= '2021-01-01'].copy()
    print(f"Total cleaned rows starting from 2021: {len(df)}")
    
    if len(df) == 0:
        print("No trades found from 2021 onward!")
        return
        
    score_filters = get_score_filters()
    hawkes_filters = get_hawkes_filters()
    norm_filters = get_normalized_filters()
    
    # Generate all combination tasks
    combinations = list(itertools.product(score_filters, hawkes_filters, norm_filters))
    total_combos = len(combinations)
    print(f"Generated {total_combos:,} combinations of Score × Hawkes × Normalized.")
    
    results = []
    
    for idx, (s, h, n) in enumerate(combinations, 1):
        s_name, s_op, s_vals = s
        h_name, h_op, h_vals = h
        n_name, n_op, n_vals = n
        
        # 1. Apply Score filter
        if s_op == '==':
            mask_s = df['intensity_score'] == s_vals[0]
        elif s_op == '>=':
            mask_s = df['intensity_score'] >= s_vals[0]
        elif s_op == '<=':
            mask_s = df['intensity_score'] <= s_vals[0]
        elif s_op == 'between':
            mask_s = (df['intensity_score'] >= s_vals[0]) & (df['intensity_score'] <= s_vals[1])
        else:
            mask_s = pd.Series(True, index=df.index)
            
        # 2. Apply Hawkes filter
        if h_op == '>=':
            mask_h = df['hawkes_intensity'] >= h_vals[0]
        elif h_op == '<=':
            mask_h = df['hawkes_intensity'] <= h_vals[0]
        elif h_op == 'between':
            mask_h = (df['hawkes_intensity'] >= h_vals[0]) & (df['hawkes_intensity'] <= h_vals[1])
        else:
            mask_h = pd.Series(True, index=df.index)
            
        # 3. Apply Normalized filter
        if n_op == '>=':
            mask_n = df['normalized_intensity'] >= n_vals[0]
        elif n_op == '<=':
            mask_n = df['normalized_intensity'] <= n_vals[0]
        elif n_op == 'between':
            mask_n = (df['normalized_intensity'] >= n_vals[0]) & (df['normalized_intensity'] <= n_vals[1])
        else:
            mask_n = pd.Series(True, index=df.index)
            
        df_sub = df[mask_s & mask_h & mask_n]
        total_trades = len(df_sub)
        
        # Calculate basic metrics
        if total_trades == 0:
            continue
            
        pnl = df_sub['PnL'].to_numpy(dtype=float)
        wins = pnl > 0
        losses = pnl < 0
        winning_trades = int(np.sum(wins))
        losing_trades = int(np.sum(losses))
        
        win_rate = float(winning_trades / total_trades) if total_trades > 0 else 0.0
        net_profit = float(np.sum(pnl))
        
        # Calculate Profit Factor
        gross_profit = float(np.sum(pnl[wins])) if winning_trades > 0 else 0.0
        gross_loss = float(np.sum(pnl[losses])) if losing_trades > 0 else 0.0
        profit_factor = float(gross_profit / abs(gross_loss)) if abs(gross_loss) > 1e-9 else float('inf')
        
        # Expectancy
        avg_win = float(np.mean(pnl[wins])) if winning_trades > 0 else 0.0
        avg_loss = float(np.mean(pnl[losses])) if losing_trades > 0 else 0.0
        expectancy = float((win_rate * avg_win) + ((1.0 - win_rate) * avg_loss))
        
        # Sharpe Ratio (daily basis)
        entry_times = df_sub['EntryTime'].to_numpy()
        unique_dates, inverse = np.unique(entry_times.astype('datetime64[D]'), return_inverse=True)
        daily_pnl = np.bincount(inverse, weights=pnl)
        
        if len(daily_pnl) > 1:
            mean_pnl = np.mean(daily_pnl)
            std_pnl = np.std(daily_pnl, ddof=1)
            sharpe = float((mean_pnl / std_pnl) * math.sqrt(252.0)) if std_pnl > 1e-9 else 0.0
        else:
            sharpe = 0.0
            
        # Maximum Drawdown
        cum_pnl = np.cumsum(pnl)
        peaks = np.maximum.accumulate(cum_pnl)
        drawdowns = peaks - cum_pnl
        max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0
        
        results.append({
            "score_filter": s_name,
            "hawkes_filter": h_name,
            "normalized_filter": n_name,
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "win_rate": win_rate,
            "net_profit": net_profit,
            "profit_factor": profit_factor,
            "sharpe_ratio": sharpe,
            "expectancy": expectancy,
            "max_drawdown": max_dd
        })
        
    print(f"Evaluated all {total_combos} combinations. Valid results count: {len(results)}")
    
    if not results:
        print("No valid combinations evaluated.")
        return
        
    res_df = pd.DataFrame(results)
    
    # Apply progressive constraint levels
    levels = [
        # (Level Name, Win Rate threshold, Trades threshold)
        ("Primary Objective", 0.65, 700),
        ("Level 1", 0.64, 650),
        ("Level 2", 0.63, 600),
        ("Level 3", 0.62, 550),
        ("Level 4", 0.61, 500)
    ]
    
    matched_level = None
    matches_mask = None
    
    for lvl_name, wr_thresh, t_thresh in levels:
        # Also enforce positive net profit and profit factor > 1
        mask = (
            (res_df['win_rate'] >= wr_thresh) & 
            (res_df['total_trades'] >= t_thresh) & 
            (res_df['net_profit'] > 0) & 
            (res_df['profit_factor'] > 1.0)
        )
        count = int(np.sum(mask))
        print(f"Checking {lvl_name} (Win Rate >= {wr_thresh*100:.0f}%, Trades >= {t_thresh}, NP > 0, PF > 1): Found {count} matches")
        if count > 0 and matched_level is None:
            matched_level = lvl_name
            matches_mask = mask
            
    if matched_level is None:
        print("No combinations matched even Level 4 constraints. Showing all combinations in Top sheets.")
        constraint_df = pd.DataFrame(columns=res_df.columns)
    else:
        print(f"\nSuitable combinations found at '{matched_level}'!")
        constraint_df = res_df[matches_mask].copy()
        
    # Rank candidates strictly by: Maximum Drawdown (asc), Win Rate (desc), Net Profit (desc)
    print("Ranking combinations (Lowest Drawdown first)...")
    
    res_df = res_df.sort_values(
        by=['max_drawdown', 'win_rate', 'net_profit'],
        ascending=[True, False, False]
    ).reset_index(drop=True)
    
    # Remove duplicate combinations (duplicates in terms of metric values, if any, or keeps first)
    res_df.drop_duplicates(subset=['total_trades', 'win_rate', 'net_profit', 'max_drawdown'], keep='first', inplace=True)
    
    if not constraint_df.empty:
        constraint_df = constraint_df.sort_values(
            by=['max_drawdown', 'win_rate', 'net_profit'],
            ascending=[True, False, False]
        ).reset_index(drop=True)
        constraint_df.drop_duplicates(subset=['total_trades', 'win_rate', 'net_profit', 'max_drawdown'], keep='first', inplace=True)
        
    cols_order = [
        "score_filter", "hawkes_filter", "normalized_filter",
        "total_trades", "winning_trades", "losing_trades", "win_rate", 
        "net_profit", "profit_factor", "sharpe_ratio", "expectancy", "max_drawdown"
    ]
    
    all_comb_df = res_df[cols_order]
    
    if not constraint_df.empty:
        constraint_matches = constraint_df[cols_order]
        top_n_source = constraint_df
    else:
        constraint_matches = pd.DataFrame(columns=cols_order)
        top_n_source = res_df # Fallback to all combinations if no constraint matches found
        
    top_10 = top_n_source[cols_order].head(10)
    top_25 = top_n_source[cols_order].head(25)
    top_50 = top_n_source[cols_order].head(50)
    
    # High confidence definition: top matches with Sharpe >= 1.0
    high_conf = top_n_source[top_n_source['sharpe_ratio'] >= 1.0][cols_order]
    if high_conf.empty:
        high_conf = top_10
        
    print("\n" + "=" * 80)
    print(f"TOP 10 COMBINATIONS ({matched_level or 'No Matches - Showing Best Overall'})")
    print("=" * 80)
    print(top_10)
    
    print(f"\nSaving output to {output_path}...")
    wb = Workbook()
    
    ws_all = wb.active
    ws_all.title = "All combinations"
    ws_matches = wb.create_sheet("Constraint matches")
    ws_top10 = wb.create_sheet("Top 10 combinations")
    ws_top25 = wb.create_sheet("Top 25 combinations")
    ws_top50 = wb.create_sheet("Top 50 combinations")
    ws_high_conf = wb.create_sheet("High-confidence combinations")
    
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    font_bold = Font(bold=True, name="Calibri", size=11, color="FFFFFF")
    font_regular = Font(name="Calibri", size=11)
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    border_thin = Border(
        left=Side(style='thin', color='D3D3D3'),
        right=Side(style='thin', color='D3D3D3'),
        top=Side(style='thin', color='D3D3D3'),
        bottom=Side(style='thin', color='D3D3D3')
    )
    
    formats = {
        "total_trades": "0",
        "winning_trades": "0",
        "losing_trades": "0",
        "win_rate": "0.00%",
        "net_profit": "₹#,##0.00",
        "profit_factor": "0.00",
        "sharpe_ratio": "0.00",
        "expectancy": "₹#,##0.00",
        "max_drawdown": "₹#,##0.00"
    }
    
    def write_sheet(ws, dataframe):
        ws.sheet_view.zoomScale = 115
        
        # Headers
        for col_num, header in enumerate(dataframe.columns, 1):
            cell = ws.cell(row=1, column=col_num, value=header)
            cell.font = font_bold
            cell.fill = header_fill
            cell.alignment = align_center
            cell.border = border_thin
            
        # Rows
        for row_num, row_data in enumerate(dataframe.values, 2):
            for col_num, val in enumerate(row_data, 1):
                col_name = dataframe.columns[col_num - 1]
                
                if isinstance(val, float) and (math.isinf(val) or math.isnan(val)):
                    val = 'inf' if math.isinf(val) else None
                    
                cell = ws.cell(row=row_num, column=col_num, value=val)
                cell.font = font_regular
                cell.border = border_thin
                
                if "filter" in col_name:
                    cell.alignment = align_left
                else:
                    cell.alignment = align_center
                    if val is not None and isinstance(val, (int, float)):
                        cell.number_format = formats.get(col_name, "@")
                        
        # Auto-size columns
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)
            
    write_sheet(ws_all, all_comb_df)
    write_sheet(ws_matches, constraint_matches)
    write_sheet(ws_top10, top_10)
    write_sheet(ws_top25, top_25)
    write_sheet(ws_top50, top_50)
    write_sheet(ws_high_conf, high_conf)
    
    wb.save(output_path)
    print("Parameter sweep completed successfully.")

if __name__ == "__main__":
    main()
