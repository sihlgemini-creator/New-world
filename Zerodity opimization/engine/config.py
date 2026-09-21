import os
import yaml
from typing import Dict, Any, List
from engine.models import StrategyConfig, LegConfig, PositionType, OptionType
from engine.logger import get_logger

logger = get_logger()

def load_config(config_path: str) -> StrategyConfig:
    """Loads options strategy config from a YAML file, with validation."""
    if not os.path.exists(config_path):
        logger.warning(f"Config file {config_path} not found. Loading default settings.")
        return get_default_config()

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
    except Exception as e:
        logger.error(f"Failed to read or parse YAML from {config_path}: {e}. Returning default config.")
        return get_default_config()

    # Parse and validate StrategyConfig
    try:
        symbol = str(data.get("symbol", "NIFTY")).upper().strip()
        entry_time = str(data.get("entry_time", "09:25:00")).strip()
        exit_time = str(data.get("exit_time", "15:25:00")).strip()
        no_new_reentry_after = str(data.get("no_new_reentry_after", "14:30:00")).strip()
        options_data_root = os.path.abspath(data.get("options_data_root", r"f:\Exit time option\Algotest 0DTElogic and data\Option data"))
        spot_data_path = os.path.abspath(data.get("spot_data_path", r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv"))
        dte = int(data.get("dte", 0))
        premium_tolerance = float(data.get("premium_tolerance", 15.0))

        # Parse LegConfigs
        legs_data = data.get("legs", [])
        legs: List[LegConfig] = []
        for idx, leg_data in enumerate(legs_data):
            leg_id = int(leg_data.get("leg_id", idx + 1))
            pos_type_str = str(leg_data.get("position_type", "SELL")).upper().strip()
            opt_type_str = str(leg_data.get("option_type", "CE")).upper().strip()
            lots = int(leg_data.get("lots", 1))
            target_premium = float(leg_data.get("target_premium", 25.0))

            position_type = PositionType(pos_type_str)
            option_type = OptionType(opt_type_str)

            # Execution parameters
            stop_loss_value = leg_data.get("stop_loss_value")
            if stop_loss_value is not None:
                stop_loss_value = float(stop_loss_value)
            stop_loss_type = leg_data.get("stop_loss_type")

            target_profit_value = leg_data.get("target_profit_value")
            if target_profit_value is not None:
                target_profit_value = float(target_profit_value)
            target_profit_type = leg_data.get("target_profit_type")

            trail_sl_value = leg_data.get("trail_sl_value")
            if trail_sl_value is not None:
                trail_sl_value = float(trail_sl_value)
            trail_sl_step = leg_data.get("trail_sl_step")
            if trail_sl_step is not None:
                trail_sl_step = float(trail_sl_step)

            lazy_trigger_leg_id = leg_data.get("lazy_trigger_leg_id")
            if lazy_trigger_leg_id is not None:
                lazy_trigger_leg_id = int(lazy_trigger_leg_id)
            reentry_limit = int(leg_data.get("reentry_limit", 0))
            reentry_type = str(leg_data.get("reentry_type", "IMMEDIATE")).upper().strip()
            reentry_momentum_pts = float(leg_data.get("reentry_momentum_pts", 2.0))

            strike_selection_policy = str(leg_data.get("strike_selection_policy", "LOWER_STRIKE")).strip()
            parent_trade_policy = str(leg_data.get("parent_trade_policy", "ROOT_PARENT")).strip()

            legs.append(LegConfig(
                leg_id=leg_id,
                position_type=position_type,
                option_type=option_type,
                lots=lots,
                target_premium=target_premium,
                stop_loss_value=stop_loss_value,
                stop_loss_type=stop_loss_type,
                target_profit_value=target_profit_value,
                target_profit_type=target_profit_type,
                trail_sl_value=trail_sl_value,
                trail_sl_step=trail_sl_step,
                lazy_trigger_leg_id=lazy_trigger_leg_id,
                reentry_limit=reentry_limit,
                reentry_type=reentry_type,
                reentry_momentum_pts=reentry_momentum_pts,
                strike_selection_policy=strike_selection_policy,
                parent_trade_policy=parent_trade_policy
            ))

        # If no legs specified in config, populate default CE/PE short leg pair
        if not legs:
            logger.info("No legs defined in YAML config. Building default 25-premium Sell CE and Sell PE weekly legs.")
            legs = [
                LegConfig(leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1, target_premium=25.0),
                LegConfig(leg_id=2, position_type=PositionType.SELL, option_type=OptionType.PE, lots=1, target_premium=25.0)
            ]

        # Root policy/risk parameters
        strike_selection_policy_root = str(data.get("strike_selection_policy", "LOWER_STRIKE")).strip()
        session_close_policy = str(data.get("session_close_policy", "FORCE_CLOSE")).strip()
        execution_price_source = str(data.get("execution_price_source", "CLOSE")).strip()
        
        portfolio_target_value = data.get("portfolio_target_value")
        if portfolio_target_value is not None:
            portfolio_target_value = float(portfolio_target_value)
        portfolio_target_type = data.get("portfolio_target_type", "POINTS")
        
        portfolio_sl_value = data.get("portfolio_sl_value")
        if portfolio_sl_value is not None:
            portfolio_sl_value = float(portfolio_sl_value)
        portfolio_sl_type = data.get("portfolio_sl_type", "POINTS")
        
        portfolio_lock_min_pnl = data.get("portfolio_lock_min_pnl")
        if portfolio_lock_min_pnl is not None:
            portfolio_lock_min_pnl = float(portfolio_lock_min_pnl)
        portfolio_lock_profit = data.get("portfolio_lock_profit")
        if portfolio_lock_profit is not None:
            portfolio_lock_profit = float(portfolio_lock_profit)
            
        trail_portfolio_sl_step = data.get("trail_portfolio_sl_step")
        if trail_portfolio_sl_step is not None:
            trail_portfolio_sl_step = float(trail_portfolio_sl_step)
        trail_portfolio_sl_value = data.get("trail_portfolio_sl_value")
        if trail_portfolio_sl_value is not None:
            trail_portfolio_sl_value = float(trail_portfolio_sl_value)

        config = StrategyConfig(
            symbol=symbol,
            entry_time=entry_time,
            exit_time=exit_time,
            no_new_reentry_after=no_new_reentry_after,
            options_data_root=options_data_root,
            spot_data_path=spot_data_path,
            dte=dte,
            legs=legs,
            premium_tolerance=premium_tolerance,
            strike_selection_policy=strike_selection_policy_root,
            session_close_policy=session_close_policy,
            execution_price_source=execution_price_source,
            portfolio_target_value=portfolio_target_value,
            portfolio_target_type=portfolio_target_type,
            portfolio_sl_value=portfolio_sl_value,
            portfolio_sl_type=portfolio_sl_type,
            portfolio_lock_min_pnl=portfolio_lock_min_pnl,
            portfolio_lock_profit=portfolio_lock_profit,
            trail_portfolio_sl_step=trail_portfolio_sl_step,
            trail_portfolio_sl_value=trail_portfolio_sl_value
        )
        
        # Validation checks
        if not os.path.exists(config.spot_data_path):
            logger.warning(f"Spot data path does not exist: {config.spot_data_path}")
        if not os.path.exists(config.options_data_root):
            logger.warning(f"Options data root directory does not exist: {config.options_data_root}")

        return config

    except Exception as e:
        logger.error(f"Error parsing config content: {e}. Falling back to default config.")
        return get_default_config()

def get_default_config() -> StrategyConfig:
    """Returns default institutional Nifty 0DTE short straddle selection config."""
    return StrategyConfig(
        symbol="NIFTY",
        entry_time="09:25:00",
        exit_time="15:25:00",
        no_new_reentry_after="14:30:00",
        options_data_root=r"f:\Exit time option\Algotest 0DTElogic and data\Option data",
        spot_data_path=r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv",
        dte=0,
        legs=[
            LegConfig(leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1, target_premium=25.0),
            LegConfig(leg_id=2, position_type=PositionType.SELL, option_type=OptionType.PE, lots=1, target_premium=25.0)
        ],
        premium_tolerance=15.0
    )
