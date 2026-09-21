from typing import Optional, Dict, Any, Tuple, List
from engine.models import LegConfig, StrategyLeg, PositionType, OptionType
from engine.logger import get_logger
import datetime

logger = get_logger()

class LegBuilder:
    def __init__(self, premium_tolerance: float = 15.0):
        self.premium_tolerance = premium_tolerance

    def build_leg(
        self,
        leg_config: LegConfig,
        selection_result: Dict[str, Any],
        expiry_date: datetime.date
    ) -> Tuple[StrategyLeg, List[str]]:
        """
        Constructs a StrategyLeg object from the selection results and validates the leg.
        """
        logs = []
        leg_id = leg_config.leg_id
        pos_type = leg_config.position_type
        opt_type = leg_config.option_type
        lots = leg_config.lots
        target_prem = leg_config.target_premium
        
        ticker = selection_result['ticker']
        strike = selection_result['strike']
        close_price = selection_result['close']
        
        # 1. Premium Tolerance Check
        lower_bound = max(0.0, target_prem - self.premium_tolerance)
        upper_bound = target_prem + self.premium_tolerance
        
        if not (lower_bound <= close_price <= upper_bound):
            msg = (
                f"Leg {leg_id} ({opt_type.value}) premium {close_price:.2f} is outside "
                f"the acceptable tolerance range [{lower_bound:.2f}, {upper_bound:.2f}] "
                f"for target premium {target_prem:.2f}."
            )
            logger.warning(msg)
            logs.append(msg)
        else:
            logs.append(
                f"Leg {leg_id} ({opt_type.value}) premium {close_price:.2f} is within "
                f"the tolerance range [{lower_bound:.2f}, {upper_bound:.2f}]."
            )

        # 2. Liquidity Checks (warning only)
        volume = selection_result.get('volume', 0)
        oi = selection_result.get('open_interest', 0)
        
        if volume == 0:
            msg = f"Warning: Leg {leg_id} selected contract {ticker} has 0 volume."
            logger.warning(msg)
            logs.append(msg)
            
        if oi == 0:
            msg = f"Warning: Leg {leg_id} selected contract {ticker} has 0 open interest."
            logger.warning(msg)
            logs.append(msg)

        # Create StrategyLeg object
        metadata = {
            'abs_diff': selection_result.get('abs_diff'),
            'distance_pts': selection_result.get('distance_pts'),
            'distance_pct': selection_result.get('distance_pct'),
            'volume': volume,
            'open_interest': oi,
            'open': selection_result.get('open'),
            'high': selection_result.get('high'),
            'low': selection_result.get('low'),
            'stop_loss_value': leg_config.stop_loss_value,
            'stop_loss_type': leg_config.stop_loss_type,
            'target_profit_value': leg_config.target_profit_value,
            'target_profit_type': leg_config.target_profit_type,
            'trail_sl_value': leg_config.trail_sl_value,
            'trail_sl_step': leg_config.trail_sl_step,
            'lazy_trigger_leg_id': leg_config.lazy_trigger_leg_id,
            'reentry_limit': leg_config.reentry_limit,
            'reentry_type': leg_config.reentry_type,
            'reentry_momentum_pts': leg_config.reentry_momentum_pts,
            'strike_selection_policy': leg_config.strike_selection_policy,
            'parent_trade_policy': leg_config.parent_trade_policy
        }

        leg = StrategyLeg(
            leg_id=leg_id,
            position_type=pos_type,
            option_type=opt_type,
            lots=lots,
            strike=strike,
            ticker=ticker,
            entry_premium=close_price,
            expiry_date=expiry_date,
            metadata=metadata
        )

        return leg, logs
