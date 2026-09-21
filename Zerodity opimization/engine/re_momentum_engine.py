from typing import Tuple, Optional, Any, Callable
from engine.models import LegExecutionState, PositionType

class ReMomentumEngine:
    @staticmethod
    def should_reenter(
        leg: LegExecutionState,
        current_premium: float,
        current_spot: float,
        reentry_type: str,
        reentry_value: float,
        stopped_premium: float,
        stopped_spot: float,
        custom_callback: Optional[Callable[[LegExecutionState, float, float], Tuple[bool, float, str]]] = None
    ) -> Tuple[bool, float, str]:
        """
        Determines whether a trade should re-enter based on momentum.
        
        Returns:
            (should_reenter: bool, trigger_price: float, reason: str)
        """
        reentry_type_upper = reentry_type.upper() if reentry_type else "IMMEDIATE"
        
        # 1. IMMEDIATE: Always re-enter immediately
        if reentry_type_upper == "IMMEDIATE":
            return True, current_premium, "IMMEDIATE"
            
        # 2. PREMIUM_DIFFERENCE: Re-enter when premium moves in favor by reentry_value points
        elif reentry_type_upper == "PREMIUM_DIFFERENCE":
            if leg.position_type == PositionType.SELL:
                # Short: Profit if premium falls. Reenter if premium falls below trigger.
                trigger_price = stopped_premium - reentry_value
                if current_premium <= trigger_price:
                    return True, trigger_price, f"PREMIUM_DIFFERENCE: {current_premium:.2f} <= {trigger_price:.2f}"
            else:
                # Long: Profit if premium rises. Reenter if premium rises above trigger.
                trigger_price = stopped_premium + reentry_value
                if current_premium >= trigger_price:
                    return True, trigger_price, f"PREMIUM_DIFFERENCE: {current_premium:.2f} >= {trigger_price:.2f}"
            return False, 0.0, ""
            
        # 3. PREMIUM_PERCENT: Re-enter when premium moves by reentry_value %
        elif reentry_type_upper == "PREMIUM_PERCENT":
            if leg.position_type == PositionType.SELL:
                trigger_price = stopped_premium * (1.0 - reentry_value / 100.0)
                if current_premium <= trigger_price:
                    return True, trigger_price, f"PREMIUM_PERCENT: {current_premium:.2f} <= {trigger_price:.2f}"
            else:
                trigger_price = stopped_premium * (1.0 + reentry_value / 100.0)
                if current_premium >= trigger_price:
                    return True, trigger_price, f"PREMIUM_PERCENT: {current_premium:.2f} >= {trigger_price:.2f}"
            return False, 0.0, ""
            
        # 4. UNDERLYING_PRICE: Re-enter when spot moves in favor by reentry_value points
        elif reentry_type_upper == "UNDERLYING_PRICE":
            if leg.position_type == PositionType.SELL:
                # Short CE (bearish): enters when spot drops
                if leg.option_type.value == "CE":
                    trigger_price = stopped_spot - reentry_value
                    if current_spot <= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PRICE CE: Spot {current_spot:.2f} <= {trigger_price:.2f}"
                # Short PE (bullish): enters when spot rises
                else:
                    trigger_price = stopped_spot + reentry_value
                    if current_spot >= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PRICE PE: Spot {current_spot:.2f} >= {trigger_price:.2f}"
            else: # BUY
                # Long CE (bullish): enters when spot rises
                if leg.option_type.value == "CE":
                    trigger_price = stopped_spot + reentry_value
                    if current_spot >= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PRICE CE: Spot {current_spot:.2f} >= {trigger_price:.2f}"
                # Long PE (bearish): enters when spot drops
                else:
                    trigger_price = stopped_spot - reentry_value
                    if current_spot <= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PRICE PE: Spot {current_spot:.2f} <= {trigger_price:.2f}"
            return False, 0.0, ""
            
        # 5. UNDERLYING_PERCENT: Re-enter when spot moves by reentry_value %
        elif reentry_type_upper == "UNDERLYING_PERCENT":
            if leg.position_type == PositionType.SELL:
                if leg.option_type.value == "CE":
                    trigger_price = stopped_spot * (1.0 - reentry_value / 100.0)
                    if current_spot <= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PERCENT CE: Spot {current_spot:.2f} <= {trigger_price:.2f}"
                else:
                    trigger_price = stopped_spot * (1.0 + reentry_value / 100.0)
                    if current_spot >= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PERCENT PE: Spot {current_spot:.2f} >= {trigger_price:.2f}"
            else: # BUY
                if leg.option_type.value == "CE":
                    trigger_price = stopped_spot * (1.0 + reentry_value / 100.0)
                    if current_spot >= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PERCENT CE: Spot {current_spot:.2f} >= {trigger_price:.2f}"
                else:
                    trigger_price = stopped_spot * (1.0 - reentry_value / 100.0)
                    if current_spot <= trigger_price:
                        return True, trigger_price, f"UNDERLYING_PERCENT PE: Spot {current_spot:.2f} <= {trigger_price:.2f}"
            return False, 0.0, ""
            
        # 6. RE_COST: Re-enter when premium returns to original entry cost
        elif reentry_type_upper == "RE_COST":
            if leg.position_type == PositionType.SELL:
                trigger_price = leg.entry_premium
                if current_premium <= trigger_price:
                    return True, trigger_price, f"RE_COST: {current_premium:.2f} <= {trigger_price:.2f}"
            else:
                trigger_price = leg.entry_premium
                if current_premium >= trigger_price:
                    return True, trigger_price, f"RE_COST: {current_premium:.2f} >= {trigger_price:.2f}"
            return False, 0.0, ""
            
        # 7. CUSTOM: Call custom callback
        elif reentry_type_upper == "CUSTOM" and custom_callback is not None:
            return custom_callback(leg, current_premium, current_spot)
            
        return False, 0.0, ""
