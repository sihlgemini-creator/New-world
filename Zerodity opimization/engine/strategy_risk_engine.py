import datetime
from typing import Tuple, Optional

class StrategyRiskEngine:
    def __init__(
        self,
        portfolio_target_value: Optional[float] = None,
        portfolio_target_type: Optional[str] = "POINTS", # 'POINTS' or 'PERCENT'
        portfolio_sl_value: Optional[float] = None,
        portfolio_sl_type: Optional[str] = "POINTS", # 'POINTS' or 'PERCENT'
        portfolio_lock_min_pnl: Optional[float] = None,
        portfolio_lock_profit: Optional[float] = None,
        trail_portfolio_sl_step: Optional[float] = None,
        trail_portfolio_sl_value: Optional[float] = None,
        exit_time: Optional[datetime.time] = None
    ):
        self.portfolio_target_value = portfolio_target_value
        self.portfolio_target_type = portfolio_target_type.upper() if portfolio_target_type else "POINTS"
        self.portfolio_sl_value = portfolio_sl_value
        self.portfolio_sl_type = portfolio_sl_type.upper() if portfolio_sl_type else "POINTS"
        self.portfolio_lock_min_pnl = portfolio_lock_min_pnl
        self.portfolio_lock_profit = portfolio_lock_profit
        self.trail_portfolio_sl_step = trail_portfolio_sl_step
        self.trail_portfolio_sl_value = trail_portfolio_sl_value
        self.exit_time = exit_time
        
        # Internal state
        self.max_pnl = 0.0
        self.lock_triggered = False

    def update_metrics(self, portfolio_pnl: float, current_time: datetime.time) -> None:
        """
        Updates the internal risk tracking state (e.g. peak profit).
        """
        if portfolio_pnl > self.max_pnl:
            self.max_pnl = portfolio_pnl
            
        if self.portfolio_lock_min_pnl is not None:
            if portfolio_pnl >= self.portfolio_lock_min_pnl:
                self.lock_triggered = True

    def should_exit_portfolio(
        self,
        portfolio_pnl: float,
        current_time: datetime.time,
        initial_portfolio_value: float = 0.0
    ) -> Tuple[bool, str]:
        """
        Evaluates portfolio-wide rules: Overall Target, SL, Trailing SL, Lock, and Time.
        Returns:
            (should_exit: bool, reason: str)
        """
        # 1. Overall Time Exit
        if self.exit_time is not None and current_time >= self.exit_time:
            return True, f"PORTFOLIO_TIME_EXIT: {current_time} >= {self.exit_time}"

        # 2. Overall Target Profit
        if self.portfolio_target_value is not None:
            target_limit = self.portfolio_target_value
            if self.portfolio_target_type == "PERCENT" and initial_portfolio_value > 0:
                target_limit = initial_portfolio_value * (self.portfolio_target_value / 100.0)
            if portfolio_pnl >= target_limit:
                return True, f"PORTFOLIO_TARGET_HIT: PnL {portfolio_pnl:.2f} >= Target {target_limit:.2f}"

        # 3. Portfolio Lock
        if self.lock_triggered and self.portfolio_lock_profit is not None:
            if portfolio_pnl <= self.portfolio_lock_profit:
                return True, f"PORTFOLIO_LOCK_TRIGGERED: PnL {portfolio_pnl:.2f} fell below Lock Profit {self.portfolio_lock_profit:.2f}"

        # 4. Trailing Stop Loss
        current_sl = None
        if self.portfolio_sl_value is not None:
            base_sl = -abs(self.portfolio_sl_value)
            if self.portfolio_sl_type == "PERCENT" and initial_portfolio_value > 0:
                base_sl = -abs(initial_portfolio_value * (self.portfolio_sl_value / 100.0))
            
            # Apply trailing if configured
            if self.trail_portfolio_sl_step is not None and self.trail_portfolio_sl_value is not None and self.trail_portfolio_sl_step > 0:
                steps = int(self.max_pnl / self.trail_portfolio_sl_step)
                if steps > 0:
                    current_sl = base_sl + (steps * self.trail_portfolio_sl_value)
                else:
                    current_sl = base_sl
            else:
                current_sl = base_sl

        if current_sl is not None and portfolio_pnl <= current_sl:
            return True, f"PORTFOLIO_SL_HIT: PnL {portfolio_pnl:.2f} <= SL {current_sl:.2f}"

        return False, ""
