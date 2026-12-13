import os
import sys
import datetime
import json
import pandas as pd

# Ensure workspace is in the import path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from engine.models import StrategyConfig, LegConfig, PositionType, OptionType
from engine.execution_engine import ExecutionEngine
from strategy_optimizer import build_strategy_config, DEFAULT_PARAMS

def run_s1_51_backtest():
    print("="*60)
    print("RUNNING BACKTEST FOR TRIAL S1_51")
    print("="*60)
    
    # 1. Define S1_51 parameters
    s1_51_params = {
        'main_premium': 48,
        'main_sl': 10,
        'main_target': 20,
        'main_momentum': 5,
        'main_reentry_type': 'RE MOMENTUM',
        'main_reentry_limit': 3,
        'lazy_premium': 20,
        'lazy_sl': 15,
        'lazy_target': 20,
        'lazy_momentum': 2,
        'lazy_reentry_type': 'OFF',
        'lazy_reentry_limit': 0,
        'portfolio_sl': 'OFF',
        'portfolio_target': 'OFF',
        'strike_selection': 'Closest Premium',
        'execution_price': 'Close',
        'session_close': 'Force Close',
        'profit_trigger': 20,
        'lock_profit': 5
    }
    
    # 2. Scan all available weekly expiry dates (exactly matching the optimizer)
    symbol = "NIFTY"
    temp_config = StrategyConfig(
        symbol=symbol,
        legs=[LegConfig(leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1, target_premium=25.0)]
    )
    
    import re
    rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
    all_dates = []
    for root, _, files in os.walk(temp_config.options_data_root):
        for file in files:
            m = rx.match(file)
            if m:
                try:
                    day = int(m.group(2))
                    month = int(m.group(3))
                    year = int(m.group(4))
                    if 2019 <= year <= 2026:
                        all_dates.append(datetime.date(year, month, day))
                except ValueError:
                    pass
    all_dates = sorted(list(set(all_dates)))
    
    from engine.expiry_engine import ExpiryEngine
    ee = ExpiryEngine()
    holidays = ee.holidays
    get_expiry = lambda d: holidays.get(
        d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()), 
        d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday())
    )
    expiry_dates = [d for d in all_dates if d == get_expiry(d)]
    print(f"Loaded {len(expiry_dates)} expiry dates for backtesting.")
    
    # 3. Build StrategyConfig
    initial_capital = 2000.0
    multiplier = 50.0
    config = build_strategy_config(s1_51_params, expiry_dates, multiplier)
    
    # 4. Execute Backtest
    engine_inst = ExecutionEngine(config)
    
    daily_summaries = []
    all_trades = []
    
    print("Executing strategy day by day...")
    for idx, run_date in enumerate(expiry_dates):
        if idx % 20 == 0:
            print(f"  Processed {idx}/{len(expiry_dates)} days...")
        try:
            day_result = engine_inst.execute_day(run_date, silent=True)
            if day_result["status"] in ["COMPLETED", "INITIALIZED"]:
                daily_summaries.append({
                    "Date": run_date.strftime("%Y-%m-%d"),
                    "Status": day_result["status"],
                    "Portfolio PnL (pts)": day_result["portfolio_pnl"],
                    "Trades Count": len(day_result["trades"])
                })
                # Collect trade details
                for t in day_result["trades"]:
                    all_trades.append({
                        "Date": run_date.strftime("%Y-%m-%d"),
                        "Trade ID": t.trade_id,
                        "Parent Trade ID": t.parent_trade_id or "",
                        "Leg ID": t.leg_id,
                        "Position Type": t.position_type.value,
                        "Option Type": t.option_type.value,
                        "Strike": t.strike,
                        "Entry Premium": t.entry_premium,
                        "Entry Time": t.entry_time.strftime("%H:%M:%S") if t.entry_time else "",
                        "Exit Premium": t.exit_premium,
                        "Exit Time": t.exit_time.strftime("%H:%M:%S") if t.exit_time else "",
                        "Exit Reason": t.exit_reason,
                        "PnL (Points)": t.pnl,
                        "PnL (Rupees)": t.pnl * multiplier
                    })
        except Exception as e:
            # print(f"Error on {run_date}: {e}")
            pass
            
    # 5. Export to Excel & CSV
    output_dir = "output/opt_run_s1_51_mom"
    os.makedirs(output_dir, exist_ok=True)
    
    df_trades = pd.DataFrame(all_trades)
    df_days = pd.DataFrame(daily_summaries)
    
    excel_path = os.path.join(output_dir, "s1_51_momentum_backtest_report.xlsx")
    csv_path = os.path.join(output_dir, "s1_51_momentum_backtest_report.csv")
    
    try:
        df_trades.to_csv(csv_path, index=False)
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_trades.to_excel(writer, sheet_name='Detailed Trades', index=False)
            df_days.to_excel(writer, sheet_name='Daily Summaries', index=False)
    except PermissionError:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_path = os.path.join(output_dir, f"s1_51_momentum_backtest_report_{timestamp}.xlsx")
        csv_path = os.path.join(output_dir, f"s1_51_momentum_backtest_report_{timestamp}.csv")
        print(f"Warning: Default files were locked/open. Saving to unique paths instead:\n  - {excel_path}\n  - {csv_path}")
        df_trades.to_csv(csv_path, index=False)
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_trades.to_excel(writer, sheet_name='Detailed Trades', index=False)
            df_days.to_excel(writer, sheet_name='Daily Summaries', index=False)
        
    print("="*60)
    print("BACKTEST COMPLETE!")
    print(f"Total Trades: {len(df_trades)}")
    print(f"Total Net PnL (Points): {df_trades['PnL (Points)'].sum():.2f}")
    print(f"Results successfully saved to:\n  - {excel_path}\n  - {csv_path}")
    print("="*60)

if __name__ == "__main__":
    run_s1_51_backtest()
