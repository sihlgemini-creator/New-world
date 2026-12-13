import os
import sys

# Reconfigure stdout/stderr for Unicode support on Windows terminals
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import datetime
import json
import logging
import pandas as pd
import numpy as np
import yaml

# Ensure workspace directory is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Monkeypatch DataLoader to use our fast caches
import engine.data_loader
from strategy_optimizer import (
    cached_load_daily_options_data,
    cached_load_spot_data,
    build_strategy_config,
    evaluate_strategy
)
engine.data_loader.DataLoader.load_daily_options_data = cached_load_daily_options_data
engine.data_loader.DataLoader.load_spot_data = cached_load_spot_data

from engine.execution_engine import ExecutionEngine
from engine.logger import setup_logger, get_logger

# Setup logger to ERROR to prevent console spam
setup_logger(log_level=40)
logger = get_logger()

def main():
    print("====================================================")
    print("RUNNING BEST OPTIMIZED STRATEGY ON ALL 2021-2026 DATES")
    print("====================================================")
    
    # 1. Kill any active Excel process to prevent file lock issues
    try:
        print("Terminating Excel processes to release file locks...")
        import subprocess
        subprocess.run(["powershell", "-Command", "Stop-Process -Name 'EXCEL' -Force -ErrorAction SilentlyContinue"], capture_output=True)
    except Exception:
        pass

    # 2. Load best parameters from history.json
    history_path = "output/study_opt_run_20260729_114148_final_reports/history.json"
    if not os.path.exists(history_path):
        print(f"Error: Could not find history file at {history_path}")
        sys.exit(1)
        
    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)
        
    best_params = history["best_params"]
    print("\nBest Parameters Loaded:")
    for k, v in best_params.items():
        print(f"  {k:22s}: {v}")
    print()

    # 3. Load date range and config
    config_path = "optimizer_config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        opt_cfg = yaml.safe_load(f)
        
    initial_cap = float(opt_cfg.get("initial_capital", 2000.0))
    mult = float(opt_cfg.get("multiplier", 50.0))
    
    # Scan all option dates
    print("Scanning available option dates...")
    import re
    rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
    all_dates = []
    options_root = r"f:\Exit time option\Algotest 0DTElogic and data\Option data"
    for root, _, files in os.walk(options_root):
        for file in files:
            m = rx.match(file)
            if m:
                try:
                    day = int(m.group(2))
                    month = int(m.group(3))
                    year = int(m.group(4))
                    # Filter for 2021-2026 as requested
                    if 2021 <= year <= 2026:
                        all_dates.append(datetime.date(year, month, day))
                except ValueError:
                    pass
                    
    all_dates = sorted(list(set(all_dates)))
    
    # Filter for weekly expiry dates
    from engine.expiry_engine import ExpiryEngine
    ee = ExpiryEngine()
    holidays = ee.holidays
    get_expiry = lambda d: holidays.get(d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()), d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()))
    run_dates = [d for d in all_dates if d == get_expiry(d)]
    
    print(f"Found {len(run_dates)} weekly option expiry dates from 2021 to 2026.")
    
    # 4. Build strategy configuration
    config = build_strategy_config(best_params, run_dates, mult)
    engine_inst = ExecutionEngine(config)
    
    # 5. Execute backtest loop
    daily_summaries = []
    all_trades = []
    
    print("\nExecuting backtest simulation...")
    for idx, run_date in enumerate(run_dates):
        if (idx + 1) % 10 == 0 or idx == 0 or idx == len(run_dates) - 1:
            print(f"  [{idx+1}/{len(run_dates)}] Processing date: {run_date}...")
            
        try:
            day_result = engine_inst.execute_day(run_date, silent=True)
            if day_result["status"] in ["COMPLETED", "INITIALIZED"]:
                daily_summaries.append({
                    "Date": run_date.strftime("%Y-%m-%d"),
                    "Status": day_result["status"],
                    "Portfolio PnL": day_result["portfolio_pnl"],
                    "Trades Count": len(day_result["trades"])
                })
                all_trades.extend(day_result["trades"])
        except Exception as e:
            logger.warning(f"Error executing on {run_date}: {e}")
            
    print("Simulation complete! Computing detailed metrics...")
    
    # 6. Compute highly detailed institutional metrics
    df_daily = pd.DataFrame(daily_summaries)
    if df_daily.empty:
        print("Error: No backtest data generated.")
        sys.exit(1)
        
    df_daily['Date'] = pd.to_datetime(df_daily['Date'])
    df_daily.set_index('Date', inplace=True)
    df_daily.sort_index(inplace=True)
    
    pnl_series = df_daily['Portfolio PnL'].astype(float)
    trade_pnls = [t.pnl for t in all_trades]
    total_trades = len(trade_pnls)
    
    winning_trades = [p for p in trade_pnls if p > 0]
    losing_trades = [p for p in trade_pnls if p < 0]
    flat_trades = [p for p in trade_pnls if p == 0]
    
    win_rate = (len(winning_trades) / total_trades * 100.0) if total_trades > 0 else 0.0
    loss_rate = (len(losing_trades) / total_trades * 100.0) if total_trades > 0 else 0.0
    
    total_pnl_pts = sum(trade_pnls)
    total_pnl_inr = total_pnl_pts * mult
    
    avg_winner = np.mean(winning_trades) if winning_trades else 0.0
    avg_loser = np.mean(losing_trades) if losing_trades else 0.0
    max_winner = max(trade_pnls) if trade_pnls else 0.0
    max_loser = min(trade_pnls) if trade_pnls else 0.0
    
    profit_factor = sum(winning_trades) / abs(sum(losing_trades)) if losing_trades else float('inf')
    expectancy = total_pnl_pts / total_trades if total_trades > 0 else 0.0
    
    # Equity curve stats
    equity_curve_pts = pnl_series.cumsum() + initial_cap
    peak_pts = equity_curve_pts.cummax()
    drawdowns_pts = equity_curve_pts - peak_pts
    max_dd_pts = drawdowns_pts.min()
    
    drawdowns_pct = (equity_curve_pts - peak_pts) / peak_pts * 100.0
    max_dd_pct = drawdowns_pct.min()
    
    # CAGR
    years = (df_daily.index[-1] - df_daily.index[0]).days / 365.25
    final_cap = equity_curve_pts.iloc[-1]
    cagr = ((final_cap / initial_cap) ** (1 / years) - 1) * 100.0 if final_cap > 0 else -100.0
    
    # Daily returns vol & Sharpe
    daily_returns = pnl_series / initial_cap
    daily_vol = daily_returns.std()
    avg_daily_return = daily_returns.mean()
    sharpe = (avg_daily_return / daily_vol * np.sqrt(252)) if daily_vol > 0 else 0.0
    
    # Risk Reward
    rr_ratio = abs(avg_winner / avg_loser) if avg_loser != 0 else 0.0
    
    metrics = {
        "Total Trading Days": len(df_daily),
        "Total Trades Executed": total_trades,
        "Winning Trades": len(winning_trades),
        "Losing Trades": len(losing_trades),
        "Flat Trades": len(flat_trades),
        "Trade Win Rate (%)": round(win_rate, 2),
        "Trade Loss Rate (%)": round(loss_rate, 2),
        "Total PnL (Points)": round(total_pnl_pts, 2),
        "Total PnL (Rupees)": round(total_pnl_inr, 2),
        "Max Drawdown (Points)": round(max_dd_pts, 2),
        "Max Drawdown (%)": round(max_dd_pct, 2),
        "CAGR (%)": round(cagr, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Profit Factor": round(profit_factor, 2) if profit_factor != float('inf') else "Infinity",
        "Expectancy (Points)": round(expectancy, 2),
        "Average Winner (Points)": round(avg_winner, 2),
        "Average Loser (Points)": round(avg_loser, 2),
        "Risk-Reward Ratio (Avg W/L)": round(rr_ratio, 2),
        "Largest Winner (Points)": round(max_winner, 2),
        "Largest Loser (Points)": round(max_loser, 2),
        "Average Holding Time (Mins)": round(np.mean([t.holding_time for t in all_trades]), 1) if all_trades else 0.0
    }
    
    print("\n" + "="*50)
    print("BEST OPTIMIZED STRATEGY BACKTEST RESULTS (2021-2026)")
    print("="*50)
    for k, v in metrics.items():
        print(f"  {k:30s}: {v}")
    print("="*50 + "\n")
    
    # 7. Compile trade log rows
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
    
    # 8. Export to beautiful styled Excel report
    report_path = "output/backtest_execution_report.xlsx"
    df_metrics = pd.DataFrame(list(metrics.items()), columns=["Performance Metric", "Value"])
    df_daily_sum = pd.DataFrame(daily_summaries)
    
    with pd.ExcelWriter(report_path, engine="xlsxwriter") as writer:
        df_metrics.to_excel(writer, sheet_name="Performance_Dashboard", index=False)
        df_daily_sum.to_excel(writer, sheet_name="Daily_Portfolio_Summary", index=False)
        df_trades.to_excel(writer, sheet_name="Trade_Log", index=False)
        
        workbook = writer.book
        
        # Style formatting
        header_format = workbook.add_format({
            'bold': True, 'font_name': 'Segoe UI', 'font_size': 11, 'bg_color': '#112233',
            'font_color': '#FFFFFF', 'border': 1, 'border_color': '#445566', 'align': 'center', 'valign': 'vcenter'
        })
        cell_format = workbook.add_format({
            'font_name': 'Segoe UI', 'font_size': 10, 'border': 1, 'border_color': '#E0E0E0', 'align': 'center', 'valign': 'vcenter'
        })
        pnl_positive_format = workbook.add_format({
            'font_name': 'Segoe UI', 'font_size': 10, 'border': 1, 'border_color': '#E0E0E0', 'font_color': '#008000',
            'bg_color': '#E8F5E9', 'align': 'center', 'valign': 'vcenter'
        })
        pnl_negative_format = workbook.add_format({
            'font_name': 'Segoe UI', 'font_size': 10, 'border': 1, 'border_color': '#E0E0E0', 'font_color': '#D32F2F',
            'bg_color': '#FFEBEE', 'align': 'center', 'valign': 'vcenter'
        })
        
        for sheet_name in ["Performance_Dashboard", "Daily_Portfolio_Summary", "Trade_Log"]:
            worksheet = writer.sheets[sheet_name]
            df_to_format = df_metrics if sheet_name == "Performance_Dashboard" else (df_daily_sum if sheet_name == "Daily_Portfolio_Summary" else df_trades)
            
            # Write headers
            for col_num, value in enumerate(df_to_format.columns.values):
                worksheet.write(0, col_num, value, header_format)
                
            # Write data rows
            for row_num in range(1, len(df_to_format) + 1):
                for col_num in range(len(df_to_format.columns)):
                    val = df_to_format.iloc[row_num - 1, col_num]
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
                
    print(f"Successfully exported final styled Excel report to: {report_path}")
    print("Execution pipeline finished successfully!")

if __name__ == "__main__":
    main()
