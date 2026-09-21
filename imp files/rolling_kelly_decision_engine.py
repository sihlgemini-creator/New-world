import os
import sys
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

def calculate_max_streak(pnl_array, target_win=True):
    max_streak = 0
    current_streak = 0
    for val in pnl_array:
        is_target = (val > 0) if target_win else (val < 0)
        if is_target:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    return max_streak

def run_kelly_decision_engine(input_path="option stgy tardes_WITH_HAWKES_AND_HMM.xlsx",
                              output_path="option stgy tardes_WITH_KELLY_DECISIONS.xlsx",
                              sheet_name=0,
                              window=15):
    if isinstance(input_path, pd.DataFrame):
        print(f"Using provided DataFrame ({len(input_path)} rows)...")
        df = input_path.copy()
    else:
        print(f"Loading input file: {input_path} (sheet: {sheet_name})...")
        df = pd.read_excel(input_path, sheet_name=sheet_name)

    # Resolve the entry timestamp column
    time_col = next((c for c in ["Entry_Time", "Entry_Datetime", "datetime"] if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"No entry time column found. Columns: {list(df.columns)}")
    if time_col != "Entry_Time":
        df = df.rename(columns={time_col: "Entry_Time"})

    if "PnL" not in df.columns:
        raise ValueError(f"No 'PnL' column found. Columns: {list(df.columns)}")

    # Keep only rows with a valid timestamp and PnL
    df["Entry_Time"] = pd.to_datetime(df["Entry_Time"], errors="coerce")
    df["PnL"] = pd.to_numeric(df["PnL"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["Entry_Time", "PnL"])
    if before - len(df) > 0:
        print(f"Dropped {before - len(df)} rows with missing entry time or PnL.")

    # Sort chronologically by Entry_Time
    df = df.sort_values('Entry_Time').reset_index(drop=True)
    
    print(f"Running Rolling {window}-Trade Kelly Decision Engine...")
    
    # Initialize output columns
    results = []
    
    # Skip tracking variables for summary report
    skip_neg_kelly = 0
    skip_win_rate = 0
    skip_profit_factor = 0
    skip_losing_streak = 0
    
    for i in range(len(df)):
        trade_num = i + 1
        trade_date = df.loc[i, 'Entry_Time']
        pnl_val = df.loc[i, 'PnL']
        
        # Determine Trade Result
        if pnl_val > 0:
            trade_res = "Win"
        elif pnl_val < 0:
            trade_res = "Loss"
        else:
            trade_res = "Flat"
            
        row_data = {
            "Trade Number": trade_num,
            "Trade Date": trade_date,
            "Trade Result": trade_res,
            "Net PnL": pnl_val
        }
        
        if i < window:
            # Initialization period (less than `window` completed trades available)
            row_data.update({
                "Rolling Win Rate": np.nan,
                "Rolling Loss Rate": np.nan,
                "Average Win": np.nan,
                "Average Loss": np.nan,
                "Reward Risk": np.nan,
                "Gross Profit": np.nan,
                "Gross Loss": np.nan,
                "Profit Factor": np.nan,
                "Expected Value": np.nan,
                "Kelly": np.nan,
                "Kelly %": np.nan,
                "Winning Trades": np.nan,
                "Losing Trades": np.nan,
                "Max Winning Streak": np.nan,
                "Max Losing Streak": np.nan,
                "Decision": "SKIP TRADE",
                "Position Size": "0%",
                "Reason": f"Initialization period (less than {window} completed trades)"
            })
        else:
            # Get the previous `window` completed trades (indices i-window to i-1)
            window_df = df.iloc[i-window:i]
            pnl_win = window_df['PnL'].to_numpy()

            wins_pnl = pnl_win[pnl_win > 0]
            losses_pnl = pnl_win[pnl_win < 0]

            num_wins = len(wins_pnl)
            num_losses = len(losses_pnl)

            rolling_wr = num_wins / float(window)
            rolling_lr = num_losses / float(window)
            
            avg_win = np.mean(wins_pnl) if num_wins > 0 else 0.0
            avg_loss = np.mean(np.abs(losses_pnl)) if num_losses > 0 else 0.0
            
            if avg_loss > 0:
                reward_risk = avg_win / avg_loss
            else:
                reward_risk = avg_win / 1e-9  # Handle division by zero safely
                
            # Kelly calculation
            if reward_risk > 0:
                kelly = rolling_wr - ((1.0 - rolling_wr) / reward_risk)
            else:
                kelly = 0.0
                
            gross_profit = np.sum(wins_pnl)
            gross_loss = np.sum(np.abs(losses_pnl))
            
            if gross_loss > 0:
                profit_factor = gross_profit / gross_loss
            else:
                profit_factor = gross_profit / 1e-9
                
            expected_val = (rolling_wr * avg_win) - (rolling_lr * avg_loss)
            
            max_win_streak = calculate_max_streak(pnl_win, target_win=True)
            max_loss_streak = calculate_max_streak(pnl_win, target_win=False)
            
            # Decision Engine logic
            decision = ""
            pos_size = ""
            reason = ""
            
            # Base Kelly Decision
            if kelly < 0:
                decision = "SKIP TRADE"
                pos_size = "0%"
                reason = "Strategy currently has negative edge."
                base_skip_reason = "Negative Kelly"
            elif kelly < 0.10:
                decision = "AVOID TRADE"
                pos_size = "0%"
                reason = "Edge is too small."
                base_skip_reason = "Negative Kelly" # Count low Kelly as Skip/Avoid reason
            elif kelly < 0.20:
                decision = "TRADE SMALL SIZE"
                pos_size = "50%"
                reason = "Kelly >= 0.10 and < 0.20"
                base_skip_reason = None
            elif kelly < 0.35:
                decision = "NORMAL TRADE"
                pos_size = "100%"
                reason = "Kelly >= 0.20 and < 0.35"
                base_skip_reason = None
            else:
                decision = "HIGH CONFIDENCE"
                pos_size = "100%"
                reason = "Kelly >= 0.35"
                base_skip_reason = None
                
            # Additional Filters check
            filter_failed = False
            failed_reasons = []
            
            if rolling_wr < 0.55:
                filter_failed = True
                failed_reasons.append("Low Win Rate")
            if profit_factor < 1.20:
                filter_failed = True
                failed_reasons.append("Low Profit Factor")
            if max_loss_streak > 4:
                filter_failed = True
                failed_reasons.append("High Losing Streak")
                
            if filter_failed:
                decision = "SKIP TRADE"
                pos_size = "0%"
                reason = "Strategy quality below minimum threshold."
                # Increment the specific reason counts for the summary report
                if "Low Win Rate" in failed_reasons:
                    skip_win_rate += 1
                if "Low Profit Factor" in failed_reasons:
                    skip_profit_factor += 1
                if "High Losing Streak" in failed_reasons:
                    skip_losing_streak += 1
            else:
                if base_skip_reason == "Negative Kelly":
                    skip_neg_kelly += 1
            
            row_data.update({
                "Rolling Win Rate": rolling_wr,
                "Rolling Loss Rate": rolling_lr,
                "Average Win": avg_win,
                "Average Loss": avg_loss,
                "Reward Risk": reward_risk,
                "Gross Profit": gross_profit,
                "Gross Loss": gross_loss,
                "Profit Factor": profit_factor,
                "Expected Value": expected_val,
                "Kelly": kelly,
                "Kelly %": f"{kelly*100:.1f}%",
                "Winning Trades": num_wins,
                "Losing Trades": num_losses,
                "Max Winning Streak": max_win_streak,
                "Max Losing Streak": max_loss_streak,
                "Decision": decision,
                "Position Size": pos_size,
                "Reason": reason
            })
            
        results.append(row_data)
        
    res_df = pd.DataFrame(results)
    
    # Calculate Summary Report
    valid_decisions = res_df.iloc[window:].copy() # Decisions are only valid after the initialization window
    total_valid = len(valid_decisions)
    
    trades_taken = len(valid_decisions[valid_decisions['Decision'].isin(["TRADE SMALL SIZE", "NORMAL TRADE", "HIGH CONFIDENCE"])])
    trades_skipped = len(valid_decisions[valid_decisions['Decision'].isin(["SKIP TRADE", "AVOID TRADE"])])
    skip_pct = (trades_skipped / total_valid) * 100 if total_valid > 0 else 0
    
    overall_wr = (res_df['Trade Result'] == 'Win').sum() / len(res_df)
    
    taken_trades_df = valid_decisions[valid_decisions['Decision'].isin(["TRADE SMALL SIZE", "NORMAL TRADE", "HIGH CONFIDENCE"])]
    filtered_wr = (taken_trades_df['Trade Result'] == 'Win').sum() / len(taken_trades_df) if len(taken_trades_df) > 0 else 0
    
    overall_profit = df['PnL'].sum()
    filtered_profit = taken_trades_df['Net PnL'].sum()
    
    avg_kelly = valid_decisions['Kelly'].mean()
    highest_kelly = valid_decisions['Kelly'].max()
    lowest_kelly = valid_decisions['Kelly'].min()
    
    avg_pf = valid_decisions['Profit Factor'].replace([np.inf, -np.inf], np.nan).dropna().mean()
    avg_rr = valid_decisions['Reward Risk'].replace([np.inf, -np.inf], np.nan).dropna().mean()
    avg_roll_wr = valid_decisions['Rolling Win Rate'].mean()
    
    largest_win_streak = calculate_max_streak(df['PnL'].to_numpy(), target_win=True)
    largest_loss_streak = calculate_max_streak(df['PnL'].to_numpy(), target_win=False)
    
    # Percentages of skips
    pct_neg_kelly = (skip_neg_kelly / trades_skipped * 100) if trades_skipped > 0 else 0
    pct_low_wr = (skip_win_rate / trades_skipped * 100) if trades_skipped > 0 else 0
    pct_low_pf = (skip_profit_factor / trades_skipped * 100) if trades_skipped > 0 else 0
    pct_high_streak = (skip_losing_streak / trades_skipped * 100) if trades_skipped > 0 else 0
    
    summary_report = {
        "Total Trades": len(df),
        "Trades Taken": trades_taken,
        "Trades Skipped": trades_skipped,
        "Skip Percentage": f"{skip_pct:.1f}%",
        "Overall Win Rate": f"{overall_wr*100:.1f}%",
        "Filtered Win Rate": f"{filtered_wr*100:.1f}%",
        "Overall Profit": overall_profit,
        "Filtered Profit": filtered_profit,
        "Average Kelly": f"{avg_kelly*100:.1f}%",
        "Highest Kelly": f"{highest_kelly*100:.1f}%",
        "Lowest Kelly": f"{lowest_kelly*100:.1f}%",
        "Average Profit Factor": f"{avg_pf:.2f}",
        "Average Reward Risk": f"{avg_rr:.2f}",
        "Average Rolling Win Rate": f"{avg_roll_wr*100:.1f}%",
        "Largest Winning Streak": largest_win_streak,
        "Largest Losing Streak": largest_loss_streak,
        "Skipped: Negative/Low Kelly": f"{pct_neg_kelly:.1f}%",
        "Skipped: Low Win Rate": f"{pct_low_wr:.1f}%",
        "Skipped: Low Profit Factor": f"{pct_low_pf:.1f}%",
        "Skipped: High Losing Streak": f"{pct_high_streak:.1f}%"
    }
    
    print("\n--- Strategy Summary Report ---")
    for k, v in summary_report.items():
        print(f"{k}: {v}")
        
    # Write to Excel with formatting
    wb = Workbook()
    ws = wb.active
    ws.title = "Kelly Decisions"
    
    # Apply professional header formatting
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
    
    # Headers
    headers = list(res_df.columns)
    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font = font_bold
        cell.fill = header_fill
        cell.alignment = align_center
        cell.border = border_thin
        
    # Rows
    for row_idx, row_data in enumerate(res_df.values, 2):
        for col_idx, val in enumerate(row_data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.font = font_regular
            cell.border = border_thin
            
            # Format types
            col_name = headers[col_idx - 1]
            if col_name in ["Trade Date", "Reason", "Decision"]:
                cell.alignment = align_left
            else:
                cell.alignment = align_center
                
            if pd.isna(val):
                cell.value = "-"
                
    # Auto-adjust column width
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)
        
    # Create Summary Sheet
    ws_sum = wb.create_sheet("Summary Report")
    ws_sum.cell(row=1, column=1, value="Metric").font = font_bold
    ws_sum.cell(row=1, column=1).fill = header_fill
    ws_sum.cell(row=1, column=1).alignment = align_center
    
    ws_sum.cell(row=1, column=2, value="Value").font = font_bold
    ws_sum.cell(row=1, column=2).fill = header_fill
    ws_sum.cell(row=1, column=2).alignment = align_center
    
    for r_idx, (k, v) in enumerate(summary_report.items(), 2):
        c1 = ws_sum.cell(row=r_idx, column=1, value=k)
        c1.font = font_bold
        c1.border = border_thin
        c2 = ws_sum.cell(row=r_idx, column=2, value=v)
        c2.font = font_regular
        c2.border = border_thin
        c2.alignment = align_center
        
    ws_sum.column_dimensions['A'].width = 30
    ws_sum.column_dimensions['B'].width = 15
    
    wb.save(output_path)
    print(f"Results successfully saved to {output_path}!")

if __name__ == "__main__":
    # Usage: python rolling_kelly_decision_engine.py [input_file] [output_file] [sheet_name] [window]
    in_path = sys.argv[1] if len(sys.argv) > 1 else "option stgy tardes_WITH_HAWKES_AND_HMM.xlsx"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "option stgy tardes_WITH_KELLY_DECISIONS.xlsx"
    sheet = sys.argv[3] if len(sys.argv) > 3 else 0
    win = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    run_kelly_decision_engine(in_path, out_path, sheet, win)
