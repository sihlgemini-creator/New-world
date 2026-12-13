import sys
import os
import datetime
import pandas as pd

sys.path.append(r"f:\Exit time option\Algotest 0DTElogic and data")

from engine.config import load_config
from engine.execution_engine import ExecutionEngine
from strategy_optimizer import build_strategy_config, evaluate_strategy

def run_comparison():
    print("--- 1. Standalone Execution Engine Run ---")
    config = load_config("config.yaml")
    engine = ExecutionEngine(config)
    test_date = datetime.date(2019, 2, 21)
    
    res_direct = engine.execute_day(test_date, silent=True)
    print(f"Direct Run PnL: {res_direct['portfolio_pnl']:.2f}")
    print(f"Direct Run Trades: {len(res_direct['trades'])}")
    for t in res_direct['trades']:
        print(f"  Leg {t.leg_id} | Type {t.option_type.value} | Strike {t.strike} | Entry Px {t.entry_premium:.2f} | Exit Px {t.exit_premium:.2f} | PnL {t.pnl:.2f} | Reason {t.exit_reason}")

    print("\n--- 2. Optimizer Evaluation Run ---")
    # Map config.yaml to optimizer parameter format
    params = {
        "main_premium": 25.0,
        "main_sl": 15.0,
        "main_target": 90.0,
        "main_momentum": 2.0,
        "main_reentry_type": "RE MOMENTUM",
        "main_reentry_limit": 1,
        "lazy_premium": 20.0,
        "lazy_sl": 10.0,
        "lazy_target": 15.0,
        "lazy_momentum": 0.0,
        "lazy_reentry_type": "OFF",
        "lazy_reentry_limit": 0,
        "strike_selection": "Lower Strike",
        "execution_price": "Close",
        "portfolio_sl": "OFF",
        "portfolio_target": "OFF",
        "profit_trigger": 15.0,
        "lock_profit": 5.0,
        "session_close": "Force Close"
    }
    
    # Run optimizer evaluator
    res_opt = evaluate_strategy(params, [test_date], 2000.0, 50.0)
    print(f"Optimizer Run Net Profit (Rupees): {res_opt['net_profit']:.2f}")
    print(f"Optimizer Run Trades: {res_opt['trade_count']}")
    
if __name__ == "__main__":
    run_comparison()
