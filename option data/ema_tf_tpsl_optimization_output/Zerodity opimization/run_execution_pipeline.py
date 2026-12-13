import os
import logging
import argparse
import datetime
import json
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from engine.config import load_config
from engine.execution_engine import ExecutionEngine
from engine.logger import setup_logger, get_logger

# Set up logging (console & file)
setup_logger(log_level=10) # DEBUG level
logger = get_logger()

def parse_date(date_str: str) -> datetime.date:
    try:
        return datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date format: {date_str}. Use YYYY-MM-DD.")

def calculate_analytics(daily_summaries: List[Dict[str, Any]], all_trades: List[Any]) -> Dict[str, Any]:
    """
    Computes institutional performance metrics from daily returns and trade logs.
    """
    df_daily = pd.DataFrame(daily_summaries)
    if df_daily.empty:
        return {}

    # Filter to completed days
    df_completed = df_daily[df_daily["Status"] == "COMPLETED"].copy()
    if df_completed.empty:
        return {}

    total_days = len(df_completed)
    pnl_series = df_completed["Portfolio PnL"].astype(float)
    profitable_days = (pnl_series > 0).sum()
    win_rate = (profitable_days / total_days) * 100.0 if total_days > 0 else 0.0
    total_pnl = pnl_series.sum()
    avg_daily_pnl = pnl_series.mean()
    daily_vol = pnl_series.std()

    # Sharpe Ratio (daily-based, assumed risk-free rate = 0)
    sharpe = (avg_daily_pnl / daily_vol * np.sqrt(252)) if daily_vol > 0 else 0.0

    # Drawdown calculation on equity curve
    equity_curve = pnl_series.cumsum()
    peak = equity_curve.cummax()
    drawdowns = equity_curve - peak
    max_dd = drawdowns.min()

    # Profit Factor
    gains = pnl_series[pnl_series > 0].sum()
    losses = abs(pnl_series[pnl_series < 0].sum())
    profit_factor = (gains / losses) if losses > 0 else (float('inf') if gains > 0 else 1.0)

    # Trade statistics
    total_trades = len(all_trades)
    winning_trades = sum(1 for t in all_trades if t.pnl > 0)
    trade_win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0

    return {
        "Total Trading Days": total_days,
        "Profitable Days": profitable_days,
        "Daily Win Rate (%)": round(win_rate, 2),
        "Total Strategy PnL (Points)": round(total_pnl, 2),
        "Average Daily PnL": round(avg_daily_pnl, 2),
        "Daily Volatility": round(daily_vol, 2) if not pd.isna(daily_vol) else 0.0,
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (Points)": round(max_dd, 2),
        "Profit Factor": round(profit_factor, 2) if profit_factor != float('inf') else "Infinity",
        "Total Trades Executed": total_trades,
        "Trade Win Rate (%)": round(trade_win_rate, 2)
    }

def main():
    parser = argparse.ArgumentParser(description="Institutional Options Strategy Execution Pipeline (Part 2)")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml", 
        help="Path to the YAML configuration file"
    )
    parser.add_argument(
        "--date", 
        type=parse_date, 
        help="Run strategy execution for a single date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan and execute strategy execution for all dates in 2019-2026"
    )
    parser.add_argument(
        "--demo", 
        action="store_true", 
        help="Run a demo backtest on pre-selected expiry dates in August 2024"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="output", 
        help="Directory to save execution output logs and excel report"
    )
    
    args = parser.parse_args()
    
    # 1. Load configuration
    config_path = args.config
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, args.config)
        
    config = load_config(config_path)
    logger.info(f"Loaded strategy configuration for symbol: {config.symbol}")
    
    # 2. Instantiate Execution Engine
    engine = ExecutionEngine(config)
    
    # 3. Determine run dates
    run_dates: List[datetime.date] = []
    if args.date:
        run_dates.append(args.date)
    elif args.all:
        logger.info(f"Scanning all option dates under: {config.options_data_root}...")
        import re
        rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
        dates = []
        for root, _, files in os.walk(config.options_data_root):
            for file in files:
                m = rx.match(file)
                if m:
                    try:
                        day = int(m.group(2))
                        month = int(m.group(3))
                        year = int(m.group(4))
                        if 2019 <= year <= 2026:
                            dates.append(datetime.date(year, month, day))
                    except ValueError:
                        pass
        run_dates = sorted(list(set(dates)))
        logger.info(f"Found {len(run_dates)} unique option dates in directory between 2019 and 2026.")
    elif args.demo:
        logger.info("Demo mode active. Selecting 0DTE weekly expiry dates in August 2024.")
        run_dates = [
            datetime.date(2024, 8, 1),
            datetime.date(2024, 8, 8),
            datetime.date(2024, 8, 14),
            datetime.date(2024, 8, 22),
            datetime.date(2024, 8, 29)
        ]
    else:
        logger.info("No execution date specified. Defaulting to demo mode with August 2024 dates.")
        run_dates = [
            datetime.date(2024, 8, 1),
            datetime.date(2024, 8, 8),
            datetime.date(2024, 8, 14),
            datetime.date(2024, 8, 22),
            datetime.date(2024, 8, 29)
        ]

    # 4. Run Backtest loop
    daily_summaries = []
    all_trades = []
    detailed_logs = {}

    for idx, run_date in enumerate(run_dates):
        try:
            if args.all:
                if idx == 0:
                    logger.info("Reducing logger level to WARNING to prevent console spam during batch run...")
                    for handler in logger.handlers:
                        handler.setLevel(logging.WARNING)
                if (idx + 1) % 10 == 0 or idx == 0 or idx == len(run_dates) - 1:
                    print(f"[{idx+1}/{len(run_dates)}] Processing date: {run_date}...")
            
            # Execute trade simulation for this day
            # If args.all is set, run silent to avoid console pollution
            silent_flag = args.all
            day_result = engine.execute_day(run_date, silent=silent_flag)
            
            summary_row = {
                "Date": run_date.strftime("%Y-%m-%d"),
                "Status": day_result["status"],
                "Portfolio PnL": day_result["portfolio_pnl"],
                "Trades Count": len(day_result["trades"])
            }
            daily_summaries.append(summary_row)
            
            # Save trades and logs
            all_trades.extend(day_result["trades"])
            detailed_logs[run_date.strftime("%Y-%m-%d")] = day_result["logs"]
            
        except Exception as e:
            logger.exception(f"Unhandled exception running engine on {run_date}: {e}")
            daily_summaries.append({
                "Date": run_date.strftime("%Y-%m-%d"),
                "Status": f"FAILED_EXCEPTION: {str(e)[:50]}",
                "Portfolio PnL": 0.0,
                "Trades Count": 0
            })

    # Restore logger level
    if args.all:
        for handler in logger.handlers:
            handler.setLevel(logging.INFO)

    # 5. Compute performance statistics
    metrics = calculate_analytics(daily_summaries, all_trades)
    print("\n" + "="*50)
    print("BACKTEST PERFORMANCE SUMMARY")
    print("="*50)
    for k, v in metrics.items():
        print(f"{k:32s}: {v}")
    print("="*50 + "\n")

    # 6. Save Excel Report with custom styling (WOW factor)
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "backtest_execution_report.xlsx")
    
    # Compile DataFrames
    df_metrics = pd.DataFrame(list(metrics.items()), columns=["Performance Metric", "Value"])
    df_daily = pd.DataFrame(daily_summaries)
    
    trade_rows = []
    for t in all_trades:
        trade_rows.append({
            "Trade ID": t.trade_id,
            "Parent Trade ID": t.parent_trade_id or "N/A",
            "Leg ID": t.leg_id,
            "Option Type": t.option_type.value,
            "Position Type": t.position_type.value,
            "Strike": t.strike,
            "Expiry": t.expiry.strftime("%Y-%m-%d") if t.expiry else "N/A",
            "Entry Time": t.entry_time.strftime("%H:%M:%S") if t.entry_time else "N/A",
            "Exit Time": t.exit_time.strftime("%H:%M:%S") if t.exit_time else "N/A",
            "Entry Premium": t.entry_premium,
            "Exit Premium": t.exit_premium,
            "Exit Reason": t.exit_reason,
            "Holding Mins": t.holding_time,
            "PnL": t.pnl,
            "MFE": t.mfe,
            "MAE": t.mae
        })
    df_trades = pd.DataFrame(trade_rows)

    try:
        with pd.ExcelWriter(report_path, engine="xlsxwriter") as writer:
            # 1. Performance Dashboard Sheet
            df_metrics.to_excel(writer, sheet_name="Performance_Dashboard", index=False)
            # 2. Daily Summary Sheet
            df_daily.to_excel(writer, sheet_name="Daily_Portfolio_Summary", index=False)
            # 3. Detailed Trade Log Sheet
            df_trades.to_excel(writer, sheet_name="Trade_Log", index=False)
            
            # Format workbook sheets beautifully
            workbook = writer.book
            
            # Design tokens (Glassmorphic dark blue theme)
            header_format = workbook.add_format({
                'bold': True,
                'font_name': 'Segoe UI',
                'font_size': 11,
                'bg_color': '#112233',
                'font_color': '#FFFFFF',
                'border': 1,
                'border_color': '#445566',
                'align': 'center',
                'valign': 'vcenter'
            })
            
            cell_format = workbook.add_format({
                'font_name': 'Segoe UI',
                'font_size': 10,
                'border': 1,
                'border_color': '#E0E0E0',
                'align': 'center',
                'valign': 'vcenter'
            })

            pnl_positive_format = workbook.add_format({
                'font_name': 'Segoe UI',
                'font_size': 10,
                'border': 1,
                'border_color': '#E0E0E0',
                'font_color': '#008000',
                'bg_color': '#E8F5E9',
                'align': 'center',
                'valign': 'vcenter'
            })

            pnl_negative_format = workbook.add_format({
                'font_name': 'Segoe UI',
                'font_size': 10,
                'border': 1,
                'border_color': '#E0E0E0',
                'font_color': '#D32F2F',
                'bg_color': '#FFEBEE',
                'align': 'center',
                'valign': 'vcenter'
            })

            # Formatting sheets
            for sheet_name in ["Performance_Dashboard", "Daily_Portfolio_Summary", "Trade_Log"]:
                worksheet = writer.sheets[sheet_name]
                df_to_format = df_metrics if sheet_name == "Performance_Dashboard" else (df_daily if sheet_name == "Daily_Portfolio_Summary" else df_trades)
                
                # Set column headers
                for col_num, value in enumerate(df_to_format.columns.values):
                    worksheet.write(0, col_num, value, header_format)
                
                # Apply cell grid formatting
                for row_num in range(1, len(df_to_format) + 1):
                    for col_num in range(len(df_to_format.columns)):
                        val = df_to_format.iloc[row_num - 1, col_num]
                        # Nice conditional colors for PnL column
                        is_pnl_col = (sheet_name == "Daily_Portfolio_Summary" and col_num == 2) or (sheet_name == "Trade_Log" and col_num == 13)
                        if is_pnl_col and isinstance(val, (int, float)):
                            fmt = pnl_positive_format if val >= 0 else pnl_negative_format
                        else:
                            fmt = cell_format
                        worksheet.write(row_num, col_num, val, fmt)
                
                # Autofit column widths
                for i, col in enumerate(df_to_format.columns):
                    val_lens = [len(str(val)) for val in df_to_format[col] if pd.notna(val)]
                    max_len = max(val_lens + [len(col)]) + 4
                    worksheet.set_column(i, i, max_len)

        logger.info(f"Successfully generated styled Excel report at: {report_path}")
    except Exception as e:
        logger.error(f"Failed to generate Excel report: {e}")

    # 7. Write out JSON logs
    json_logs_path = os.path.join(args.output_dir, "backtest_execution_logs.json")
    try:
        with open(json_logs_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_logs, f, indent=4)
        logger.info(f"Saved complete session timeline logs to: {json_logs_path}")
    except Exception as e:
        logger.error(f"Failed to save JSON execution logs: {e}")

if __name__ == "__main__":
    main()
