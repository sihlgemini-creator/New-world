import datetime
import re
from typing import Dict, Any
from engine.logger import get_logger
from engine.models import LegExecutionState, PositionType, LegState, OptionType

logger = get_logger()

class PLMonitoringEngine:
    ticker_rx = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$', re.IGNORECASE)

    @classmethod
    def validate_contract_details(cls, ticker: str, strike: float, expiry: datetime.date, option_type: OptionType) -> None:
        """
        Validates that the ticker string corresponds to the expected strike, expiry, and option type.
        Raises ValueError if validation fails.
        """
        m = cls.ticker_rx.match(ticker)
        if not m:
            raise ValueError(f"Ticker format is invalid: {ticker}")
        
        day_str = m.group(1)
        month_str = m.group(2)
        year_str = m.group(3)
        strike_str = m.group(4)
        opt_type_str = m.group(5)
        
        # 1. Validate Option Type
        if opt_type_str.upper() != option_type.value:
            raise ValueError(f"Option type mismatch for ticker {ticker}: Ticker has {opt_type_str}, expected {option_type.value}")
            
        # 2. Validate Strike
        ticker_strike = float(strike_str)
        if ticker_strike != strike:
            raise ValueError(f"Strike mismatch for ticker {ticker}: Ticker has {ticker_strike}, expected {strike}")
            
        # 3. Validate Expiry
        try:
            date_str = f"{day_str}{month_str}{year_str}"
            ticker_expiry = datetime.datetime.strptime(date_str, "%d%b%y").date()
        except ValueError:
            raise ValueError(f"Failed to parse expiry date from ticker: {ticker}")
            
        if ticker_expiry != expiry:
            raise ValueError(f"Expiry mismatch for ticker {ticker}: Ticker has {ticker_expiry}, expected {expiry}")

    @classmethod
    def update_leg_pnl(
        cls,
        leg_state: LegExecutionState,
        close_premium: float,
        timestamp: datetime.datetime
    ) -> LegExecutionState:
        """
        Tracks and updates the real-time MTM, MFE, MAE, and holding duration of a single leg.
        Performs strict validation checks.
        """
        # Validate that the contract details match the ticker
        cls.validate_contract_details(
            ticker=leg_state.ticker,
            strike=leg_state.strike,
            expiry=leg_state.expiry_date,
            option_type=leg_state.option_type
        )
        
        # Validate timestamp and premium bounds
        if timestamp is None:
            raise ValueError(f"Current timestamp is missing for leg {leg_state.trade_id}")
            
        if close_premium is None or close_premium <= 0:
            raise ValueError(f"Invalid option premium: {close_premium} for leg {leg_state.trade_id} at {timestamp}")

        # If already closed, do not perform MTM updates
        if leg_state.status in (LegState.EXITED, LegState.COMPLETED):
            return leg_state

        # Update Current Premium
        leg_state.current_premium = close_premium
        
        # Calculate Running MTM (per option point)
        if leg_state.position_type == PositionType.BUY:
            pnl_per_option = close_premium - leg_state.entry_premium
        elif leg_state.position_type == PositionType.SELL:
            pnl_per_option = leg_state.entry_premium - close_premium
        else:
            raise ValueError(f"Invalid position type: {leg_state.position_type}")

        # Total points scaled by lots (if lots is specified)
        lots = leg_state.metadata.get("lots", 1)
        pnl = pnl_per_option * lots
        
        leg_state.running_mtm = pnl
        leg_state.unrealized_pnl = pnl
        leg_state.realized_pnl = 0.0

        # Update MFE and MAE (excursion metrics)
        leg_state.mfe = max(leg_state.mfe, pnl)
        leg_state.mae = min(leg_state.mae, pnl)

        # Update Holding Time
        entry_dt = datetime.datetime.combine(leg_state.entry_date, leg_state.entry_time)
        delta = timestamp - entry_dt
        leg_state.holding_time_mins = max(0, int(delta.total_seconds() / 60))

        return leg_state
