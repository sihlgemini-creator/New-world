"""
Kelly Criterion Position Sizing Engine
=====================================
Processes trade history from Excel, calculates rolling Kelly statistics,
applies custom position-sizing risk caps, and generates a formatted Excel report.

Enforces:
- No look-ahead bias (uses shifted window stats).
- Flexible rolling window sizes.
- Clean handling of breakeven, division-by-zero, and missing values.
- Professional openpyxl formatting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ---------------------------------------------------------------------------
# DEFAULT CONFIGURATION
# ---------------------------------------------------------------------------
INPUT_FILE = "3 min raw trades nacked_with_hawkes.xlsx"
DEFAULT_SHEET = "ITM2 TP 45 SL 50"
OUTPUT_FILE = "3 min raw trades nacked_with_hawkes_KELLY_SIZED.xlsx"

DEFAULT_CAPITAL = 500000.0  # ₹500,000
WINDOW_SIZE = 15
CLASSIFY_BREAKEVEN = "ignore"  # options: "ignore", "loss", "win"


# ---------------------------------------------------------------------------
# DATA LOADING & PRE-PROCESSING
# ---------------------------------------------------------------------------
def load_trade_data(file_path: Path, sheet_name: str) -> Tuple[pd.DataFrame, str]:
    """
    Read the trade log Excel sheet.
    Automatically detects the P&L column, checks for entry prices,
    handles missing values, and preserves original trade order.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found at: {file_path}")

    print(f"Loading sheet '{sheet_name}' from: {file_path}")
    df = pd.read_excel(file_path, sheet_name=sheet_name)

    # Clean leading/trailing spaces in column names
    df.columns = [str(col).strip() for col in df.columns]

    # 1. Automatically detect P&L column
    pnl_col = None
    pnl_candidates = ["pnl", "p&l", "profit_loss", "profit", "profit/loss", "gain", "loss", "points_pnl"]
    for col in df.columns:
        if col.lower() in pnl_candidates or any(cand in col.lower() for cand in pnl_candidates):
            pnl_col = col
            break

    # Secondary check if no match yet
    if not pnl_col:
        for col in df.columns:
            if "pnl" in col.lower() or "p&l" in col.lower():
                pnl_col = col
                break

    # 1.5 Robust fallback for headerless/unnamed columns
    if not pnl_col:
        print("P&L column not found by name candidates. Running heuristic checks...")
        for col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            if series.notna().sum() > 0.8 * len(df):
                if (series > 0).any() and (series < 0).any():
                    pnl_col = col
                    break
                    
    # Secondary index-based fallback for completely unnamed sheets
    if not pnl_col:
        unnamed_cols = [c for c in df.columns if "unnamed" in c.lower()]
        if len(unnamed_cols) >= 3:
            col_2 = df.columns[2]
            series = pd.to_numeric(df[col_2], errors="coerce")
            if series.notna().sum() > 0.8 * len(df):
                pnl_col = col_2

    if not pnl_col:
        raise ValueError(f"Could not automatically detect P&L column in sheet '{sheet_name}'. "
                         f"Available columns: {list(df.columns)}")

    print(f"Detected P&L column: '{pnl_col}'")

    # 2. Check for Timestamp/Date column
    time_col = None
    time_candidates = ["date_time", "entry_dt", "entry_time", "signal_time", "time", "date"]
    for col in df.columns:
        if col.lower() in time_candidates or any(cand in col.lower() for cand in time_candidates):
            time_col = col
            break

    # 2.5 Heuristic check for date/time columns in headerless sheets
    unnamed_cols = [c for c in df.columns if "unnamed" in c.lower()]
    if not time_col and len(unnamed_cols) >= 2:
        col_0 = df.columns[0]
        col_1 = df.columns[1]
        
        dt_date = pd.to_datetime(df[col_0], errors='coerce')
        dt_time = pd.to_timedelta(df[col_1].astype(str), errors='coerce')
        combined_dt = dt_date + dt_time
        
        if combined_dt.notna().sum() > 0.8 * len(df):
            df["Date_Time"] = combined_dt
            time_col = "Date_Time"
            print("Detected Date (column 0) and Time (column 1). Combined them into 'Date_Time'.")

    if time_col and time_col != "Date_Time":
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        print(f"Detected Date/Time column: '{time_col}'")

    # 3. Clean P&L: treat missing as 0 (breakeven)
    df[pnl_col] = pd.to_numeric(df[pnl_col], errors="coerce")
    missing_pnl = df[pnl_col].isna().sum()
    if missing_pnl > 0:
        print(f"Warning: Found {missing_pnl} missing P&L values; filling with 0.0 (breakeven).")
        df[pnl_col] = df[pnl_col].fillna(0.0)

    # Reset index to represent original chronological sequence (1-based index)
    df = df.reset_index(drop=True)
    df["Trade_No"] = df.index + 1

    return df, pnl_col


# ---------------------------------------------------------------------------
# KELLY FRACTION UTILITIES
# ---------------------------------------------------------------------------
def compute_kelly_vectorized(win_rate: pd.Series, rr: pd.Series, wins: pd.Series, losses: pd.Series) -> pd.Series:
    """
    Vectorized calculation of Kelly Criterion with edge-case protection:
    Kelly = WinRate - ((1 - WinRate) / RewardRisk)
    """
    # Initialize array
    kelly = win_rate - ((1.0 - win_rate) / rr)

    # Protect against edge cases:
    # 1. If zero losses but wins exist (WinRate = 100%): Kelly = 1.0 (100%)
    no_losses = (losses == 0) & (wins > 0)
    kelly = np.where(no_losses, 1.0, kelly)

    # 2. If zero wins but losses exist (WinRate = 0%): Kelly = -1.0 (indicating 100% loss conviction, i.e. Skip)
    no_wins = (wins == 0) & (losses > 0)
    kelly = np.where(no_wins, -1.0, kelly)

    # 3. If both wins and losses are 0 (no trades in window): Kelly = NaN
    invalid = (wins == 0) & (losses == 0)
    kelly = np.where(invalid, np.nan, kelly)

    # 4. If rr is <= 0: Kelly = -1.0 (Avoid division issues, indicate Skip)
    invalid_rr = (rr <= 0) & (wins > 0) & (losses > 0)
    kelly = np.where(invalid_rr, -1.0, kelly)

    # Clamp Kelly between -1.0 and 1.0 for risk sanity
    kelly = np.clip(kelly, -1.0, 1.0)

    return pd.Series(kelly, index=win_rate.index)


# ---------------------------------------------------------------------------
# ROLLING STATISTICS GENERATOR
# ---------------------------------------------------------------------------
def compute_rolling_statistics(df: pd.DataFrame, pnl_col: str, window_size: int = WINDOW_SIZE) -> pd.DataFrame:
    """
    Calculate sequential rolling window statistics.
    Ensures zero look-ahead bias by shifting rolling results by 1 row
    (so trade i uses statistics from trades i-N to i-1).
    """
    df = df.copy()
    pnl = df[pnl_col]

    # Create win/loss indicators based on breakeven rules
    if CLASSIFY_BREAKEVEN == "loss":
        is_win = (pnl > 0).astype(float)
        is_loss = (pnl <= 0).astype(float)
    elif CLASSIFY_BREAKEVEN == "win":
        is_win = (pnl >= 0).astype(float)
        is_loss = (pnl < 0).astype(float)
    else:  # "ignore"
        is_win = (pnl > 0).astype(float)
        is_loss = (pnl < 0).astype(float)

    # 1. Rolling Win and Loss counts (shifted to look back)
    wins = is_win.rolling(window=window_size, min_periods=window_size).sum().shift(1)
    losses = is_loss.rolling(window=window_size, min_periods=window_size).sum().shift(1)
    
    # 2. Rolling rates
    total_active = wins + losses
    win_rate = wins / total_active
    loss_rate = losses / total_active

    # 3. Rolling average win and loss
    # Using min_periods=1 inside rolling mean to calculate the average of non-NaN values in the window
    avg_win = pnl.where(pnl > 0).rolling(window=window_size, min_periods=1).mean().shift(1)
    avg_loss = pnl.where(pnl < 0).abs().rolling(window=window_size, min_periods=1).mean().shift(1)

    # 4. Reward-to-risk ratio
    rr = avg_win / avg_loss

    # 5. Kelly computations
    kelly = compute_kelly_vectorized(win_rate, rr, wins, losses)

    # Add rolling stats to DataFrame
    df["Rolling Win Rate"] = win_rate
    df["Rolling Average Win"] = avg_win
    df["Rolling Average Loss"] = avg_loss
    df["Rolling Reward Risk"] = rr
    df["Kelly Fraction"] = kelly
    df["Half Kelly"] = kelly / 2.0
    df["Quarter Kelly"] = kelly / 4.0

    # Add counts and loss rate as helper fields
    df["Rolling Wins"] = wins
    df["Rolling Losses"] = losses
    df["Rolling Loss Rate"] = loss_rate

    # Blank out warm-up rows (trades 1 to window_size)
    warm_up_mask = df["Trade_No"] <= window_size
    cols_to_nan = [
        "Rolling Win Rate", "Rolling Average Win", "Rolling Average Loss", "Rolling Reward Risk",
        "Kelly Fraction", "Half Kelly", "Quarter Kelly", "Rolling Wins", "Rolling Losses", "Rolling Loss Rate"
    ]
    df.loc[warm_up_mask, cols_to_nan] = np.nan

    return df


# ---------------------------------------------------------------------------
# POSITION SIZING UTILITIES
# ---------------------------------------------------------------------------
def apply_position_sizing(df: pd.DataFrame, capital: float = DEFAULT_CAPITAL) -> pd.DataFrame:
    """
    Applies the risk caps to convert Kelly Fraction into allocation percentages
    and rupee allocations.
    """
    df = df.copy()
    kelly = df["Kelly Fraction"]

    # Define conditions and corresponding allocations/skips
    conds = [
        kelly.isna(),
        kelly < 0,
        (kelly >= 0.0) & (kelly < 0.10),
        (kelly >= 0.10) & (kelly < 0.20),
        (kelly >= 0.20) & (kelly < 0.35),
        (kelly >= 0.35) & (kelly < 0.50),
        kelly >= 0.50
    ]

    alloc_pcts = [np.nan, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    skips = ["Yes (Warm-up)", "Yes", "No", "No", "No", "No", "No"]

    df["Recommended Allocation %"] = np.select(conds, alloc_pcts, default=np.nan)
    df["Capital Allocation"] = df["Recommended Allocation %"] * capital
    df["Skip Trade (Yes/No)"] = np.select(conds, skips, default="Yes")

    return df


# ---------------------------------------------------------------------------
# NON-OVERLAPPING BATCH SUMMARY GENERATOR (SHEET 2)
# ---------------------------------------------------------------------------
def compute_batch_summary(df: pd.DataFrame, pnl_col: str, window_size: int = WINDOW_SIZE) -> pd.DataFrame:
    """
    Generate the non-overlapping batch summary (Trades 1-15, 16-30, etc.)
    """
    batches = []
    num_trades = len(df)

    for i in range(0, num_trades, window_size):
        batch_df = df.iloc[i : i + window_size]
        start_trade = i + 1
        end_trade = min(i + window_size, num_trades)
        batch_label = f"Trades {start_trade}-{end_trade}"

        pnl = batch_df[pnl_col]

        wins = int((pnl > 0).sum())
        losses = int((pnl < 0).sum())
        total_active = wins + losses

        win_rate = wins / total_active if total_active > 0 else np.nan
        avg_win = pnl[pnl > 0].mean() if wins > 0 else np.nan
        avg_loss = pnl[pnl < 0].abs().mean() if losses > 0 else np.nan
        rr = avg_win / avg_loss if (wins > 0 and losses > 0) else np.nan

        # Kelly calculation for the batch
        if losses == 0 and wins > 0:
            kelly = 1.0
        elif wins == 0 and losses > 0:
            kelly = -1.0
        elif total_active == 0:
            kelly = np.nan
        else:
            kelly = win_rate - ((1.0 - win_rate) / rr)
            kelly = np.clip(kelly, -1.0, 1.0)

        batches.append({
            "Trade Range": batch_label,
            "Wins": wins,
            "Losses": losses,
            "Win Rate": win_rate,
            "Average Win": avg_win,
            "Average Loss": avg_loss,
            "Reward Risk": rr,
            "Kelly": kelly,
            "Half Kelly": kelly / 2.0 if not pd.isna(kelly) else np.nan,
            "Quarter Kelly": kelly / 4.0 if not pd.isna(kelly) else np.nan
        })

    return pd.DataFrame(batches)


# ---------------------------------------------------------------------------
# EQUITY CURVE AND PERFORMANCE COMPARISON (SHEET 3 DASHBOARD)
# ---------------------------------------------------------------------------
def compute_performance_comparison(df: pd.DataFrame, pnl_col: str, capital: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate performance comparison between Flat-Sizing strategy and Kelly-Sizing strategy.
    
    Flat Sizing Strategy:
      - Recommended Allocation % = 10% on every trade.
      - Capital Allocation = 10% * Capital = ₹50,000.
      
    Kelly Sizing Strategy:
      - Sized using recommended rolling Kelly allocation.
      - Warm-up period (first 15 trades) is skipped (allocation = 0).
      
    PnL (Rupees) calculation:
      - Rupee PnL = Allocation * (PnL / Entry_Price)
      - If Entry_Price is missing, it falls back to dividing by 100.0.
    """
    df = df.copy()

    # Find Entry Price column
    entry_col = None
    for col in df.columns:
        if col.lower() in ("entry_price", "entry price", "entryprice"):
            entry_col = col
            break

    if entry_col:
        df["Detected_Entry_Price"] = pd.to_numeric(df[entry_col], errors="coerce").fillna(100.0)
        print(f"Using entry price column '{entry_col}' for Rupee returns.")
    else:
        print("Warning: No entry price column detected. Falling back to default divisor 100.0.")
        df["Detected_Entry_Price"] = 100.0

    # Calculate returns in percentage
    df["Trade_Return_Pct"] = df[pnl_col] / df["Detected_Entry_Price"]

    # 1. Flat Sized Strategy: 10% capital per trade
    flat_allocation_pct = 0.10
    flat_alloc = capital * flat_allocation_pct
    
    # Flat PnL is computed from trade 16 onwards to keep it perfectly aligned with Kelly warmup
    flat_pnl = np.where(df["Trade_No"] <= WINDOW_SIZE, 0.0, flat_alloc * df["Trade_Return_Pct"])
    df["Flat P&L (₹)"] = flat_pnl
    df["Flat Cumulative Equity (₹)"] = capital + df["Flat P&L (₹)"].cumsum()

    # 2. Kelly Sized Strategy
    kelly_alloc = df["Capital Allocation"].fillna(0.0)
    kelly_pnl = np.where(df["Skip Trade (Yes/No)"].str.startswith("Yes"), 0.0, kelly_alloc * df["Trade_Return_Pct"])
    df["Kelly P&L (₹)"] = kelly_pnl
    df["Kelly Cumulative Equity (₹)"] = capital + df["Kelly P&L (₹)"].cumsum()

    # Drawdowns
    flat_equity = df["Flat Cumulative Equity (₹)"]
    flat_peaks = flat_equity.cummax()
    flat_dds = (flat_peaks - flat_equity) / flat_peaks
    df["Flat Drawdown %"] = flat_dds

    kelly_equity = df["Kelly Cumulative Equity (₹)"]
    kelly_peaks = kelly_equity.cummax()
    kelly_dds = (kelly_peaks - kelly_equity) / kelly_peaks
    df["Kelly Drawdown %"] = kelly_dds

    # 3. Overall performance metrics summary
    def get_stats(pnl_series: pd.Series, equity_series: pd.Series, skip_mask: pd.Series) -> Dict:
        active_trades = pnl_series[~skip_mask & (pnl_series != 0)]
        wins_count = (active_trades > 0).sum()
        losses_count = (active_trades < 0).sum()
        total_trades = len(active_trades)
        
        net_profit = pnl_series.sum()
        win_rate = wins_count / total_trades if total_trades > 0 else 0.0
        
        gross_profit = active_trades[active_trades > 0].sum()
        gross_loss = abs(active_trades[active_trades < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else 1.0)
        
        peaks = equity_series.cummax()
        max_dd_val = (peaks - equity_series).max()
        max_dd_pct = ((peaks - equity_series) / peaks).max()

        return {
            "Net Profit (₹)": net_profit,
            "Total Trades Taken": int(total_trades),
            "Wins": int(wins_count),
            "Losses": int(losses_count),
            "Win Rate": win_rate,
            "Profit Factor": profit_factor,
            "Max Drawdown (₹)": max_dd_val,
            "Max Drawdown (%)": max_dd_pct,
            "Final Equity (₹)": equity_series.iloc[-1]
        }

    flat_skipped = df["Trade_No"] <= WINDOW_SIZE
    kelly_skipped = df["Skip Trade (Yes/No)"].str.startswith("Yes")

    flat_stats = get_stats(df["Flat P&L (₹)"], df["Flat Cumulative Equity (₹)"], flat_skipped)
    kelly_stats = get_stats(df["Kelly P&L (₹)"], df["Kelly Cumulative Equity (₹)"], kelly_skipped)

    comparison_rows = []
    for metric_name in flat_stats.keys():
        flat_val = flat_stats[metric_name]
        kelly_val = kelly_stats[metric_name]
        diff_val = kelly_val - flat_val if not isinstance(flat_val, str) else np.nan
        comparison_rows.append({
            "Metric": metric_name,
            "Flat-Sized Strategy (10%)": flat_val,
            "Kelly-Sized Strategy": kelly_val,
            "Difference": diff_val
        })

    comparison_df = pd.DataFrame(comparison_rows)
    return df, comparison_df


# ---------------------------------------------------------------------------
# BEAUTIFIED EXCEL EXPORT (USING OPENPYXL)
# ---------------------------------------------------------------------------
def apply_professional_styling(writer: pd.ExcelWriter, sheet_name: str, has_dashboard: bool = False, table_start_row: int = 1):
    """
    Applies modern typography, navy/white headers, zebra striping, borders,
    and decision-based soft highlights.
    """
    ws = writer.sheets[sheet_name]
    
    font_family = "Segoe UI"
    thin_border = Border(
        left=Side(style='thin', color='E0E0E0'),
        right=Side(style='thin', color='E0E0E0'),
        top=Side(style='thin', color='E0E0E0'),
        bottom=Side(style='thin', color='E0E0E0')
    )
    
    # Common Fills
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(name=font_family, size=11, bold=True, color="FFFFFF")
    
    even_row_fill = PatternFill(start_color="F7F9FB", end_color="F7F9FB", fill_type="solid")
    white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    
    # Soft Alerts for Decisions
    take_fill = PatternFill(start_color="D4EFDF", end_color="D4EFDF", fill_type="solid")
    take_font = Font(name=font_family, size=11, color="1E8449", bold=True)
    
    skip_fill = PatternFill(start_color="FADBD8", end_color="FADBD8", fill_type="solid")
    skip_font = Font(name=font_family, size=11, color="78281F", bold=True)
    
    warmup_fill = PatternFill(start_color="E5E7E9", end_color="E5E7E9", fill_type="solid")
    warmup_font = Font(name=font_family, size=11, color="5D6D7E", italic=True)

    # 1. Format the Dashboard Summary (if sheet 3 and has_dashboard)
    if has_dashboard:
        # Title Styling
        ws.merge_cells("A2:D2")
        title_cell = ws["A2"]
        title_cell.value = "Kelly Sizing vs Flat Sizing Strategy Dashboard"
        title_cell.font = Font(name=font_family, size=15, bold=True, color="1F4E79")
        title_cell.alignment = Alignment(horizontal="left", vertical="center")
        
        # Subtitle
        ws.merge_cells("A3:D3")
        subtitle_cell = ws["A3"]
        subtitle_cell.value = f"Rolling Window: {WINDOW_SIZE} Trades | Starting Capital: ₹500,000 | Breakeven Class: {CLASSIFY_BREAKEVEN.capitalize()}"
        subtitle_cell.font = Font(name=font_family, size=10, italic=True, color="555555")
        
        # Summary Table Headers (Row 5)
        summary_headers = ["Metric", "Flat-Sized Strategy (10% Capital)", "Kelly-Sized Strategy", "Difference"]
        for col_num, h_val in enumerate(summary_headers, 1):
            cell = ws.cell(row=5, column=col_num)
            cell.value = h_val
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
            
        ws.row_dimensions[5].height = 28
        
        # Style Summary Table Cells (Rows 6-14)
        for r_idx in range(6, 15):
            metric_cell = ws.cell(row=r_idx, column=1)
            metric_name = metric_cell.value
            
            # Format and align all cells in row
            for c_idx in range(1, 5):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.font = Font(name=font_family, size=11)
                cell.border = thin_border
                cell.fill = even_row_fill if r_idx % 2 == 0 else white_fill
                
                # Check metric and format numbers
                if c_idx > 1 and cell.value is not None:
                    if "Rate" in str(metric_name) or "%" in str(metric_name):
                        cell.number_format = "0.0%"
                    elif "Ratio" in str(metric_name) or "Factor" in str(metric_name):
                        cell.number_format = "0.00"
                    elif "Trades" in str(metric_name) or "Wins" in str(metric_name) or "Losses" in str(metric_name):
                        cell.number_format = "#,##0"
                        cell.alignment = Alignment(horizontal="right")
                    else:  # Currency
                        cell.number_format = "[$₹-439] #,##,##0"
                        cell.alignment = Alignment(horizontal="right")
                        
            # Bold the Final Equity and Net Profit rows
            if metric_name in ("Net Profit (₹)", "Final Equity (₹)"):
                for c_idx in range(1, 5):
                    cell = ws.cell(row=r_idx, column=c_idx)
                    cell.font = Font(name=font_family, size=11, bold=True)
                    if c_idx == 3:  # Kelly cell green highlight if positive
                        cell.fill = PatternFill(start_color="E8F8F5", end_color="E8F8F5", fill_type="solid")

        # Set heights
        for r_idx in range(6, 15):
            ws.row_dimensions[r_idx].height = 20

    # 2. Format Table Headers
    header_row_idx = table_start_row
    max_cols = ws.max_column
    
    ws.row_dimensions[header_row_idx].height = 28
    
    for col_idx in range(1, max_cols + 1):
        cell = ws.cell(row=header_row_idx, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border

    # 3. Format Data Rows
    data_start_row = header_row_idx + 1
    max_rows = ws.max_row
    
    # Map headers to find specific columns for formatting
    col_names = {ws.cell(row=header_row_idx, column=c).value: c for c in range(1, max_cols + 1)}
    
    skip_col_idx = col_names.get("Skip Trade (Yes/No)")
    
    for row_idx in range(data_start_row, max_rows + 1):
        ws.row_dimensions[row_idx].height = 20
        is_even = (row_idx - data_start_row) % 2 == 0
        default_fill = even_row_fill if is_even else white_fill
        
        # Determine skip state for coloring
        skip_status = ""
        if skip_col_idx:
            val = ws.cell(row=row_idx, column=skip_col_idx).value
            if val:
                skip_status = str(val).strip()

        for col_idx in range(1, max_cols + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = Font(name=font_family, size=11)
            cell.border = thin_border
            cell.fill = default_fill
            
            col_name = ws.cell(row=header_row_idx, column=col_idx).value
            
            # Formatting values
            if cell.value is not None:
                # Text Alignments
                if col_name in ("Skip Trade (Yes/No)", "Trade Range", "Option_Type", "Type", "Exit_Type", "Batch"):
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif col_name in ("Trade_No", "Trade Index", "Wins", "Losses", "Rolling Wins", "Rolling Losses"):
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    cell.number_format = "#,##0"
                
                # Number Formats
                elif "Rate" in col_name or "Fraction" in col_name or "Kelly" in col_name or "Allocation %" in col_name or "Drawdown %" in col_name:
                    cell.number_format = "0.0%"
                    cell.alignment = Alignment(horizontal="right")
                elif "Average" in col_name or "Avg" in col_name or "Reward Risk" in col_name or "Ratio" in col_name:
                    cell.number_format = "0.00"
                    cell.alignment = Alignment(horizontal="right")
                elif "Allocation" in col_name or "Cumulative Equity" in col_name or "P&L (₹)" in col_name or "Equity" in col_name:
                    cell.number_format = "[$₹-439] #,##,##0.00"
                    cell.alignment = Alignment(horizontal="right")
                elif col_name in ("PnL", "Entry_Price", "Exit_Price", "Intraday_High", "Intraday_Low", "Spot_Nifty", "SL_Level", "TP_Level"):
                    cell.number_format = "#,##0.00"
                    cell.alignment = Alignment(horizontal="right")
                    
            # Skip Column Highlight overrides default row colors
            if skip_col_idx and col_idx == skip_col_idx:
                if "Warm-up" in skip_status:
                    cell.fill = warmup_fill
                    cell.font = warmup_font
                elif skip_status == "Yes":
                    cell.fill = skip_fill
                    cell.font = skip_font
                elif skip_status == "No":
                    cell.fill = take_fill
                    cell.font = take_font

    # 4. Auto-size columns to prevent clipping
    for col in ws.columns:
        max_length = 0
        col_letter = get_column_letter(col[0].column)
        
        # Calculate max string length in column
        for cell in col:
            # Skip merged cells and title cells to avoid huge column widths
            if cell.row < data_start_row and has_dashboard:
                continue
            try:
                if cell.value:
                    # Pad a little extra for formatted currencies/percentages
                    val_str = str(cell.value)
                    length = len(val_str)
                    if "₹" in val_str or cell.number_format and "₹" in cell.number_format:
                        length += 5
                    max_length = max(max_length, length)
            except Exception:
                pass
                
        # Apply width
        ws.column_dimensions[col_letter].width = min(max(max_length + 4, 11), 30)


def export_to_excel_with_formatting(sheet1_df: pd.DataFrame, sheet2_df: pd.DataFrame, sheet3_df: pd.DataFrame, dashboard_df: pd.DataFrame, output_path: Path):
    """
    Saves the dataframes to three sheets in a single Excel workbook
    and formats them professionally.
    """
    print(f"Writing structured results to: {output_path}")
    
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Sheet 1: Complete trade history
        sheet1_df.to_excel(writer, sheet_name="Complete_History", index=False)
        
        # Sheet 2: 15-trade batch summary
        sheet2_df.to_excel(writer, sheet_name="Batch_Summary", index=False)
        
        # Sheet 3: Rolling Kelly analysis with Dashboard at the top
        # We write the comparison dashboard dataframe first, starting at row 4 (1-indexed, i.e., index=False, header=False)
        # We will write the actual table starting at row 15
        dashboard_df.to_excel(writer, sheet_name="Rolling_Analysis", startrow=5, startcol=0, index=False, header=False)
        sheet3_df.to_excel(writer, sheet_name="Rolling_Analysis", startrow=14, startcol=0, index=False)

        # Apply professional styles to each sheet
        print("Applying professional formatting & colors...")
        apply_professional_styling(writer, "Complete_History", has_dashboard=False, table_start_row=1)
        apply_professional_styling(writer, "Batch_Summary", has_dashboard=False, table_start_row=1)
        apply_professional_styling(writer, "Rolling_Analysis", has_dashboard=True, table_start_row=15)
        
    print("Excel report generated successfully!")


# ---------------------------------------------------------------------------
# MAIN EXECUTION PIPELINE
# ---------------------------------------------------------------------------
def main():
    global CLASSIFY_BREAKEVEN, WINDOW_SIZE
    parser = argparse.ArgumentParser(description="Kelly Criterion Position Sizing Engine")
    parser.add_argument("--input", type=str, default=INPUT_FILE, help="Path to input Excel file")
    parser.add_argument("--sheet", type=str, default=DEFAULT_SHEET, help="Sheet name to process")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE, help="Path to output Excel file")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL, help="Configuration starting capital (₹)")
    parser.add_argument("--window", type=int, default=WINDOW_SIZE, help="Size of rolling window")
    parser.add_argument("--breakeven", type=str, default=CLASSIFY_BREAKEVEN, choices=["ignore", "loss", "win"], 
                        help="Breakeven trade classification style")
    
    args = parser.parse_args()
    
    # Establish absolute paths
    base_path = Path(__file__).parent
    input_path = base_path / args.input
    output_path = base_path / args.output
    
    # Globally update configuration from CLI arguments
    CLASSIFY_BREAKEVEN = args.breakeven
    WINDOW_SIZE = args.window
    
    print("\n========================================================")
    print("       KELLY CRITERION POSITION SIZING ENGINE")
    print("========================================================")
    print(f"Rolling Window Size      : {WINDOW_SIZE} Trades")
    print(f"Default Starting Capital : Rs. {args.capital:,.2f}")
    print(f"Breakeven Classification : {CLASSIFY_BREAKEVEN.upper()}")
    
    # 1. Load Data
    try:
        raw_df, pnl_col = load_trade_data(input_path, args.sheet)
    except Exception as e:
        print(f"\n[ERROR] Failed to load trade data: {e}")
        sys.exit(1)
        
    print(f"Successfully loaded {len(raw_df):,} trades.")

    # 2. Compute Rolling Statistics
    print("\nComputing rolling statistics (No look-ahead bias)...")
    stats_df = compute_rolling_statistics(raw_df, pnl_col, WINDOW_SIZE)

    # 3. Apply position sizing rules
    print("Applying step-based Kelly risk caps...")
    # First, let's create a sizing column.
    # The requirement says: "For every trade after the first 15 trades, calculate statistics...".
    # And: "Apply risk caps...".
    # Wait, the position sizing uses the rolling Kelly value from the previous completed trades.
    # So `stats_df["Kelly Fraction"]` is already shifted and represents the Kelly of the previous 15 completed trades.
    # We pass it to `apply_position_sizing`.
    sized_df = apply_position_sizing(stats_df, args.capital)

    # 4. Generate Sheet 2 Batch Summary
    print("Generating 15-trade non-overlapping batch summary...")
    batch_df = compute_batch_summary(raw_df, pnl_col, WINDOW_SIZE)

    # 5. Generate Sheet 3 Sizing Analysis & Strategy Comparison
    print("Analyzing strategy performance comparison...")
    # We want Sheet 3 to contain the rolling analysis starting from trade 16.
    # We will compute the sized P&L and equity curves for both Kelly-sizing and Flat-sizing (10% allocation).
    # Then we split off the comparison dashboard data.
    analysis_df, dashboard_df = compute_performance_comparison(sized_df, pnl_col, args.capital)

    # Clean columns for Sheet 3 (Rolling Analysis table)
    # We'll include the key columns to keep the sheet extremely focused and clear
    cols_to_keep = [
        "Trade_No", "Date_Time", pnl_col, "Detected_Entry_Price", 
        "Rolling Win Rate", "Rolling Average Win", "Rolling Average Loss", "Rolling Reward Risk",
        "Kelly Fraction", "Half Kelly", "Quarter Kelly", "Recommended Allocation %", 
        "Capital Allocation", "Skip Trade (Yes/No)", "Kelly P&L (₹)", "Kelly Cumulative Equity (₹)",
        "Flat P&L (₹)", "Flat Cumulative Equity (₹)"
    ]
    # Clean up column names for presentation in Sheet 3
    # Check if Date_Time is in analysis_df, if not use Trade_No
    existing_cols = [c for c in cols_to_keep if c in analysis_df.columns]
    sheet3_data = analysis_df[existing_cols].copy()
    
    # Rename some columns to match the user's exact specification
    rename_dict = {
        pnl_col: "PnL (Points)",
        "Detected_Entry_Price": "Entry Price",
        "Kelly Fraction": "Kelly Fraction",
        "Half Kelly": "Half Kelly",
        "Quarter Kelly": "Quarter Kelly"
    }
    sheet3_data = sheet3_data.rename(columns=rename_dict)

    # Sheet 1: The user asked for "Complete trade history with all calculated columns."
    # Let's write the complete trade history with all raw and calculated columns.
    # Rename calculated columns in Sheet 1 to match specifications
    sheet1_data = sized_df.copy()

    # 6. Save and Format Workbook
    export_to_excel_with_formatting(sheet1_data, batch_df, sheet3_data, dashboard_df, output_path)
    
    print("\n========================================================")
    print("              PROCESS COMPLETED SUCCESSFULLY!")
    print("========================================================")
    print(f"Results saved to: {output_path}")
    print("\nStrategy Summary Dashboard Preview:")
    preview_df = dashboard_df.copy()
    preview_df["Metric"] = preview_df["Metric"].apply(lambda x: str(x).replace("₹", "Rs."))
    print(preview_df.to_string(index=False))
    print("========================================================\n")


if __name__ == "__main__":
    main()
