import datetime
import sys
import os

# Ensure the workspace directory is in the import path
sys.path.append(r"f:\Exit time option\Algotest 0DTElogic and data")

from engine.models import StrategyConfig, LegConfig, PositionType, OptionType
from engine.execution_engine import ExecutionEngine
from engine.logger import get_logger

logger = get_logger()

def test_single_day_execution():
    logger.info("Setting up strategy configuration for execution test...")
    
    # 1. Configure the strategy legs exactly matching the AlgoTest setup
    legs = [
        # Main CE leg (Leg 1)
        LegConfig(
            leg_id=1,
            position_type=PositionType.SELL,
            option_type=OptionType.CE,
            lots=1,
            target_premium=25.0,
            stop_loss_value=5.0,
            stop_loss_type="POINTS",
            target_profit_value=100.0,
            target_profit_type="POINTS",
            reentry_limit=1,
            reentry_type="PREMIUM_DIFFERENCE",
            reentry_momentum_pts=2.0
        ),
        # Main PE leg (Leg 2)
        LegConfig(
            leg_id=2,
            position_type=PositionType.SELL,
            option_type=OptionType.PE,
            lots=1,
            target_premium=25.0,
            stop_loss_value=5.0,
            stop_loss_type="POINTS",
            target_profit_value=100.0,
            target_profit_type="POINTS",
            reentry_limit=1,
            reentry_type="PREMIUM_DIFFERENCE",
            reentry_momentum_pts=2.0
        ),
        # Lazy PE leg (Leg 3) - Triggered when main CE (Leg 1) hits SL
        LegConfig(
            leg_id=3,
            position_type=PositionType.SELL,
            option_type=OptionType.PE,
            lots=1,
            target_premium=20.0,
            lazy_trigger_leg_id=1,
            stop_loss_value=10.0,
            stop_loss_type="POINTS",
            target_profit_value=100.0,
            target_profit_type="POINTS"
        ),
        # Lazy CE leg (Leg 4) - Triggered when main PE (Leg 2) hits SL
        LegConfig(
            leg_id=4,
            position_type=PositionType.SELL,
            option_type=OptionType.CE,
            lots=1,
            target_premium=20.0,
            lazy_trigger_leg_id=2,
            stop_loss_value=10.0,
            stop_loss_type="POINTS",
            target_profit_value=100.0,
            target_profit_type="POINTS"
        )
    ]
    
    config = StrategyConfig(
        symbol="NIFTY",
        entry_time="09:25:00",
        exit_time="15:25:00",
        no_new_reentry_after="14:30:00",
        options_data_root=r"f:\Exit time option\Algotest 0DTElogic and data\Option data",
        spot_data_path=r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv",
        dte=0,
        legs=legs,
        premium_tolerance=15.0
    )
    
    # 2. Instantiate the Execution Engine
    engine = ExecutionEngine(config)
    
    # 3. Choose a test date (2024-05-02 is a known weekly expiry Thursday)
    test_date = datetime.date(2024, 5, 2)
    
    logger.info(f"Running execution engine for {test_date}...")
    
    try:
        result = engine.execute_day(test_date, silent=False)
        
        print("\n=== EXECUTION RUN METRICS ===")
        print(f"Date: {result['date']}")
        print(f"Status: {result['status']}")
        print(f"Total Portfolio PnL: {result['portfolio_pnl']:.2f} points")
        print(f"Number of closed trades recorded: {len(result['trades'])}")
        for idx, trade in enumerate(result['trades']):
            print(f"Trade {idx+1}: ID={trade.trade_id}, Parent={trade.parent_trade_id}, Leg={trade.leg_id}, Type={trade.option_type.value}, EntryPx={trade.entry_premium:.2f}, ExitPx={trade.exit_premium:.2f}, Reason={trade.exit_reason}, PnL={trade.pnl:.2f}")
            
    except Exception as e:
        logger.exception(f"Execution failed with exception: {e}")

if __name__ == "__main__":
    test_single_day_execution()
