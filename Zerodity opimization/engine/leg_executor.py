import datetime
from engine.logger import get_logger
from engine.models import LegExecutionState, PositionType, LegState

logger = get_logger()

class LegExecutor:
    @staticmethod
    def get_target_premium(leg: LegExecutionState) -> float:
        """
        Calculates the target profit premium level for the leg.
        """
        tp_val = leg.metadata.get("target_profit_value")
        tp_type = leg.metadata.get("target_profit_type") # 'PERCENT' or 'POINTS'
        
        if tp_val is None or tp_type is None:
            return 0.0 if leg.position_type == PositionType.SELL else float('inf')

        if leg.position_type == PositionType.SELL:
            if tp_type == "PERCENT":
                return leg.entry_premium * (1.0 - tp_val / 100.0)
            else: # POINTS
                return leg.entry_premium - tp_val
        else: # BUY
            if tp_type == "PERCENT":
                return leg.entry_premium * (1.0 + tp_val / 100.0)
            else: # POINTS
                return leg.entry_premium + tp_val

    @staticmethod
    def get_sl_premium(leg: LegExecutionState) -> float:
        """
        Calculates the stop loss premium level for the leg, accounting for trailing SL if configured.
        """
        sl_val = leg.metadata.get("stop_loss_value")
        sl_type = leg.metadata.get("stop_loss_type") # 'PERCENT' or 'POINTS'
        
        if sl_val is None or sl_type is None:
            return float('inf') if leg.position_type == PositionType.SELL else 0.0

        # Calculate base SL premium
        if leg.position_type == PositionType.SELL:
            if sl_type == "PERCENT":
                base_sl = leg.entry_premium * (1.0 + sl_val / 100.0)
            else: # POINTS
                base_sl = leg.entry_premium + sl_val
        else: # BUY
            if sl_type == "PERCENT":
                base_sl = leg.entry_premium * (1.0 - sl_val / 100.0)
            else: # POINTS
                base_sl = leg.entry_premium - sl_val

        # Apply Trailing SL based on MFE (Maximum Favourable Excursion)
        trail_val = leg.metadata.get("trail_sl_value")
        trail_step = leg.metadata.get("trail_sl_step")

        if trail_val and trail_step and trail_step > 0:
            # How many complete trail_step intervals have been gained in P&L
            steps = int(leg.mfe / trail_step)
            if steps > 0:
                if leg.position_type == PositionType.SELL:
                    # For SELL, trailing SL shifts down
                    return base_sl - (steps * trail_val)
                else:
                    # For BUY, trailing SL shifts up
                    return base_sl + (steps * trail_val)
                    
        return base_sl

    @classmethod
    def evaluate_target(cls, leg: LegExecutionState, current_premium: float) -> bool:
        """
        Evaluates if the target profit has been hit.
        """
        if leg.status != LegState.ACTIVE:
            return False

        target_premium = cls.get_target_premium(leg)
        if leg.position_type == PositionType.SELL:
            if current_premium <= target_premium:
                logger.info(f"Leg {leg.trade_id} hit Target Profit: Current premium {current_premium} <= Target {target_premium:.2f}")
                return True
        else: # BUY
            if current_premium >= target_premium:
                logger.info(f"Leg {leg.trade_id} hit Target Profit: Current premium {current_premium} >= Target {target_premium:.2f}")
                return True
        return False

    @classmethod
    def evaluate_stop_loss(cls, leg: LegExecutionState, current_premium: float) -> bool:
        """
        Evaluates if the stop loss (or trailing stop loss) has been hit.
        """
        if leg.status != LegState.ACTIVE:
            return False

        sl_premium = cls.get_sl_premium(leg)
        if leg.position_type == PositionType.SELL:
            if current_premium >= sl_premium:
                logger.info(f"Leg {leg.trade_id} hit Stop Loss: Current premium {current_premium} >= SL {sl_premium:.2f}")
                return True
        else: # BUY
            if current_premium <= sl_premium:
                logger.info(f"Leg {leg.trade_id} hit Stop Loss: Current premium {current_premium} <= SL {sl_premium:.2f}")
                return True
        return False

    @staticmethod
    def evaluate_time_exit(leg: LegExecutionState, current_time: datetime.time, exit_time: datetime.time) -> bool:
        """
        Evaluates if the strategy time exit has been reached.
        """
        if leg.status != LegState.ACTIVE:
            return False

        if current_time >= exit_time:
            logger.info(f"Leg {leg.trade_id} hit Time Exit at {current_time} (Exit threshold: {exit_time})")
            return True
        return False
