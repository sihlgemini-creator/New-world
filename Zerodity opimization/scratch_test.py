import datetime
import sys
import os

# Ensure the workspace directory is in the import path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from engine.models import StrategyConfig, LegConfig, PositionType, OptionType
from engine.execution_engine import ExecutionEngine
from strategy_optimizer import build_strategy_config

def test_s1_51_day():
    print("="*60)
    print("TESTING S1_51 MOMENTUM ON 2021-04-01")
    print("="*60)
    
    s1_51_params = {
        'main_premium': 48,
        'main_sl': 10,
        'main_target': 20,
        'main_momentum': 5, # 5 points initial/reentry momentum for main legs
        'main_reentry_type': 'RE MOMENTUM',
        'main_reentry_limit': 3,
        'lazy_premium': 20,
        'lazy_sl': 15,
        'lazy_target': 20,
        'lazy_momentum': 5, # 5 points momentum for lazy legs too!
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
    
    # Expiry list for building config
    expiry_dates = [datetime.date(2021, 4, 1)]
    multiplier = 50.0
    config = build_strategy_config(s1_51_params, expiry_dates, multiplier)
    
    # Instantiate the execution engine
    engine = ExecutionEngine(config)
    
    # Run the backtest for the day
    run_date = datetime.date(2021, 4, 1)
    result = engine.execute_day(run_date, silent=False)
    
    print("\n=== TRADES RECORDED ===")
    for idx, t in enumerate(result['trades']):
        print(f"Trade {idx+1}: {t.trade_id} | Leg {t.leg_id} | {t.option_type.value} | Entry: {t.entry_premium:.2f} @ {t.entry_time} | Exit: {t.exit_premium:.2f} @ {t.exit_time} ({t.exit_reason}) | PnL: {t.pnl:.2f} pts")

if __name__ == "__main__":
    test_s1_51_day()
