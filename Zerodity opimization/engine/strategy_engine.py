import datetime
import pandas as pd
from typing import Tuple, List, Optional
from engine.models import StrategyConfig, StrategyState, StrategyLeg, OptionType
from engine.data_loader import DataLoader
from engine.expiry_engine import ExpiryEngine
from engine.strike_selection import StrikeSelectionEngine
from engine.leg_builder import LegBuilder
from engine.logger import get_logger

logger = get_logger()

class StrategyEngine:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.data_loader = DataLoader(
            spot_data_path=config.spot_data_path,
            options_data_root=config.options_data_root
        )
        self.expiry_engine = ExpiryEngine()
        self.strike_selector = StrikeSelectionEngine()
        self.leg_builder = LegBuilder(premium_tolerance=config.premium_tolerance)

    def execute_entry(self, entry_date: datetime.date) -> StrategyState:
        """
        Executes the initial entry contract selection logic for the options strategy
        on a specific trading date. Stops immediately after selecting the contracts.
        """
        logger.info(f"==================================================")
        logger.info(f"Executing Strategy Entry for Date: {entry_date}")
        logger.info(f"==================================================")

        validation_logs: List[str] = []
        
        # 1. Parse target entry time
        try:
            entry_time_obj = datetime.datetime.strptime(self.config.entry_time, "%H:%M:%S").time()
        except ValueError:
            msg = f"Invalid entry time format in config: {self.config.entry_time}. Expected HH:MM:SS."
            logger.error(msg)
            return StrategyState(
                entry_date=entry_date,
                entry_time=datetime.time(9, 25),
                spot_price=None,
                expiry_date=None,
                status="FAILED_CONFIG",
                validation_logs=[msg]
            )

        state = StrategyState(
            entry_date=entry_date,
            entry_time=entry_time_obj,
            spot_price=None,
            expiry_date=None,
            status="PENDING",
            validation_logs=validation_logs
        )

        # 2. Get Spot Price
        try:
            # Load spot data
            self.data_loader.load_spot_data()
            
            # Look up spot close price at 09:25:00 (minute candle close)
            # Combine entry date and entry time
            entry_dt = datetime.datetime.combine(entry_date, entry_time_obj)
            spot_price = self.data_loader.get_spot_price(entry_dt)
            
            if spot_price is None or spot_price <= 0:
                msg = f"Failed to retrieve valid spot price for {entry_dt}."
                logger.error(msg)
                state.status = "FAILED_SPOT_LOOKUP"
                state.validation_logs.append(msg)
                return state
                
            state.spot_price = spot_price
            msg = f"Resolved NIFTY spot price at {entry_dt}: {spot_price:.2f}"
            logger.info(msg)
            state.validation_logs.append(msg)
        except Exception as e:
            msg = f"Exception loading spot price: {e}"
            logger.error(msg)
            state.status = "FAILED_SPOT_LOOKUP"
            state.validation_logs.append(msg)
            return state

        # 3. Locate options file
        options_filepath = self.data_loader.get_options_filepath(entry_date)
        if not options_filepath:
            msg = f"Options data file not found for date {entry_date}."
            logger.error(msg)
            state.status = "FAILED_FILE_DISCOVERY"
            state.validation_logs.append(msg)
            return state
            
        state.metadata['options_file'] = options_filepath
        msg = f"Resolved options chain CSV: {options_filepath}"
        logger.info(msg)
        state.validation_logs.append(msg)

        # 4. Load options snapshot at target time
        # Strike selection uses the Close price of the previous minute candle (e.g. HH:MM-1:59)
        temp_dt = datetime.datetime.combine(entry_date, entry_time_obj) - datetime.timedelta(minutes=1)
        snapshot_time_str = temp_dt.time().strftime("%H:%M:59")
        snapshot_df = self.data_loader.load_options_snapshot(options_filepath, snapshot_time_str)
        
        if snapshot_df.empty:
            msg = f"Options snapshot is empty at {snapshot_time_str} in {options_filepath}."
            logger.error(msg)
            state.status = "FAILED_SNAPSHOT_LOAD"
            state.validation_logs.append(msg)
            return state
            
        state.validation_logs.append(f"Loaded options chain snapshot of {len(snapshot_df)} rows at {snapshot_time_str}.")

        # 5. Resolve Expiry Date
        resolved_expiry, expiry_logs = self.expiry_engine.resolve_expiry(
            entry_date=entry_date,
            df=snapshot_df,
            expected_dte=self.config.dte
        )
        state.validation_logs.extend(expiry_logs)

        if not resolved_expiry:
            state.status = "FAILED_EXPIRY_RESOLUTION"
            return state

        state.expiry_date = resolved_expiry
        
        # Check 0 DTE requirement
        if self.config.dte == 0 and resolved_expiry != entry_date:
            msg = f"Skipping trading day {entry_date} as it is not the expiry date {resolved_expiry} (DTE is non-zero)."
            logger.info(msg)
            state.status = "SKIPPED_NOT_EXPIRY"
            state.validation_logs.append(msg)
            return state

        # 6. Select Strikes & Build Legs
        legs: List[StrategyLeg] = []
        for leg_config in self.config.legs:
            logger.info(f"Selecting contract for Leg {leg_config.leg_id}: {leg_config.position_type.value} {leg_config.option_type.value} | Target Premium: {leg_config.target_premium}")
            
            # Determine policy and calculate target_strike for hedge legs
            target_strike = None
            policy = getattr(leg_config, "strike_selection_policy", "CLOSEST_PREMIUM") or getattr(self.config, "strike_selection_policy", "CLOSEST_PREMIUM")
            
            if getattr(leg_config, 'hedge_for_leg_id', None) is not None and getattr(leg_config, 'target_distance', None) is not None:
                short_leg = next((l for l in legs if l.leg_id == leg_config.hedge_for_leg_id), None)
                if short_leg:
                    if leg_config.option_type == OptionType.CE:
                        target_strike = short_leg.strike + leg_config.target_distance
                    else:
                        target_strike = short_leg.strike - leg_config.target_distance
                    policy = "NEAREST_STRIKE"

            selection_result, select_logs = self.strike_selector.select_strike(
                df=snapshot_df,
                option_type=leg_config.option_type,
                expiry_date=resolved_expiry,
                target_premium=leg_config.target_premium,
                spot_price=spot_price,
                target_strike=target_strike,
                policy=policy
            )
            state.validation_logs.extend(select_logs)

            if not selection_result:
                msg = f"Failed to select strike for Leg {leg_config.leg_id} ({leg_config.option_type.value})."
                logger.error(msg)
                state.status = "FAILED_STRIKE_SELECTION"
                state.validation_logs.append(msg)
                return state

            # Build and validate StrategyLeg
            leg, leg_logs = self.leg_builder.build_leg(
                leg_config=leg_config,
                selection_result=selection_result,
                expiry_date=resolved_expiry
            )
            state.validation_logs.extend(leg_logs)
            legs.append(leg)

        state.legs = legs

        # 7. Final State Validation Audits
        # Validate that Call and Put strikes are distinct or verify OTM conditions
        ce_leg = next((l for l in legs if l.option_type == OptionType.CE), None)
        pe_leg = next((l for l in legs if l.option_type == OptionType.PE), None)
        
        if ce_leg and pe_leg:
            # Check OTM condition: CE strike should be >= Spot, PE strike should be <= Spot
            if ce_leg.strike < spot_price:
                msg = f"Caution: Selected CE leg {ce_leg.ticker} strike {ce_leg.strike} is ITM (Spot: {spot_price:.2f})."
                logger.warning(msg)
                state.validation_logs.append(msg)
            if pe_leg.strike > spot_price:
                msg = f"Caution: Selected PE leg {pe_leg.ticker} strike {pe_leg.strike} is ITM (Spot: {spot_price:.2f})."
                logger.warning(msg)
                state.validation_logs.append(msg)

        state.status = "INITIALIZED"
        logger.info(f"Strategy successfully initialized on {entry_date} with {len(legs)} legs.")
        return state
