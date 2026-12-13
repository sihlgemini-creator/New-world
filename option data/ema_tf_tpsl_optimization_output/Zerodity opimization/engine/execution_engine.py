import datetime
import pandas as pd
from typing import Dict, List, Any, Optional
from engine.logger import get_logger
from engine.models import (
    StrategyConfig, LegConfig, LegExecutionState, PositionType, 
    OptionType, LegState, TradeRecord, OrderStatus
)
from engine.data_loader import DataLoader
from engine.strategy_engine import StrategyEngine
from engine.pl_monitoring import PLMonitoringEngine
from engine.position_manager import PositionManager
from engine.order_manager import OrderManager
from engine.tradebook_manager import TradebookManager
from engine.execution_logger import ExecutionLogger
from engine.leg_executor import LegExecutor

# New modular engine imports
from engine.price_resolver import PriceResolver
from engine.re_momentum_engine import ReMomentumEngine
from engine.strategy_risk_engine import StrategyRiskEngine
from engine.parent_policy_engine import ParentPolicyEngine
from engine.session_close_engine import SessionCloseEngine
from engine.trade_id_validator import TradeIDValidator

logger = get_logger()

class ExecutionEngine:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.strategy_engine = StrategyEngine(config)
        self.data_loader = self.strategy_engine.data_loader

    def create_trade_record(
        self,
        leg: LegExecutionState,
        exit_reason: str,
        exit_premium: float,
        exit_time: datetime.time
    ) -> TradeRecord:
        """
        Helper method to generate a fully populated TradeRecord from a leg and its exit details.
        No duplicated TradeRecord construction code remains.
        """
        # Calculate final PnL based on actual entry and exit premiums
        pnl_per_option = leg.entry_premium - exit_premium if leg.position_type == PositionType.SELL else exit_premium - leg.entry_premium
        lots = leg.metadata.get("lots", 1)
        final_pnl = pnl_per_option * lots

        return TradeRecord(
            trade_id=leg.trade_id,
            parent_trade_id=leg.parent_trade_id,
            leg_id=leg.leg_id,
            strategy_id=leg.strategy_id,
            strike=leg.strike,
            expiry=leg.expiry_date,
            option_type=leg.option_type,
            position_type=leg.position_type,
            entry_time=leg.entry_time,
            exit_time=exit_time,
            entry_premium=leg.entry_premium,
            exit_premium=exit_premium,
            exit_reason=exit_reason,
            holding_time=leg.holding_time_mins,
            pnl=final_pnl,
            mfe=leg.mfe,
            mae=leg.mae,
            margin_used=leg.metadata.get("margin_used", 115000.0 if leg.position_type == PositionType.SELL else 0.0),
            metadata=leg.metadata.copy()
        )

    def execute_day(self, run_date: datetime.date, silent: bool = False) -> Dict[str, Any]:
        """
        Executes the event-driven options strategy backtest for a single date.
        """
        # 1. Run Strike Selection (Phase 1)
        entry_state = self.strategy_engine.execute_entry(run_date)
        if entry_state.status != "INITIALIZED":
            logger.warning(f"Strategy execution aborted for {run_date}: Selection status is {entry_state.status}")
            return {
                "date": run_date,
                "status": entry_state.status,
                "trades": [],
                "portfolio_pnl": 0.0,
                "logs": entry_state.validation_logs
            }

        options_filepath = entry_state.metadata.get('options_file')
        if not options_filepath:
            logger.error(f"Options file path missing from entry selection metadata on {run_date}")
            return {
                "date": run_date,
                "status": "FAILED_FILE_DISCOVERY",
                "trades": [],
                "portfolio_pnl": 0.0,
                "logs": ["Options file path missing from entry selection metadata"]
            }

        # 2. Cache options data for O(1) minute lookups
        options_lookup = self.data_loader.load_daily_options_data(options_filepath)
        if not options_lookup:
            logger.error(f"Options lookup cache is empty for {run_date}")
            return {
                "date": run_date,
                "status": "FAILED_SNAPSHOT_LOAD",
                "trades": [],
                "portfolio_pnl": 0.0,
                "logs": ["Options lookup cache is empty"]
            }

        # 3. Setup core execution components
        position_manager = PositionManager()
        order_manager = OrderManager()
        tradebook_manager = TradebookManager()
        exec_logger = ExecutionLogger(silent=silent)

        # 4. Initialize time parameters
        entry_time_obj = datetime.datetime.strptime(self.config.entry_time, "%H:%M:%S").time()
        exit_time_obj = datetime.datetime.strptime(self.config.exit_time, "%H:%M:%S").time()
        no_reentry_time_obj = datetime.datetime.strptime(self.config.no_new_reentry_after, "%H:%M:%S").time()

        # Initialize Strategy Risk Engine
        risk_engine = StrategyRiskEngine(
            portfolio_target_value=self.config.portfolio_target_value,
            portfolio_target_type=self.config.portfolio_target_type,
            portfolio_sl_value=self.config.portfolio_sl_value,
            portfolio_sl_type=self.config.portfolio_sl_type,
            portfolio_lock_min_pnl=self.config.portfolio_lock_min_pnl,
            portfolio_lock_profit=self.config.portfolio_lock_profit,
            trail_portfolio_sl_step=self.config.trail_portfolio_sl_step,
            trail_portfolio_sl_value=self.config.trail_portfolio_sl_value,
            exit_time=exit_time_obj
        )

        # 5. Populate initial main leg positions at entry time
        entry_time_str = entry_time_obj.strftime("%H:%M")
        exec_logger.log_event(entry_time_str, f"Initializing strategy entry selection...")
        
        # Get spot price at initial entry
        entry_dt = datetime.datetime.combine(run_date, entry_time_obj)
        initial_spot = self.data_loader.get_spot_price(entry_dt) or entry_state.spot_price or 0.0

        for leg in entry_state.legs:
            leg_config = next((lc for lc in self.config.legs if lc.leg_id == leg.leg_id), None)
            if leg_config and leg_config.lazy_trigger_leg_id is not None:
                continue

            trade_id = tradebook_manager.generate_trade_id()
            
            meta = {
                "leg_config_id": leg.leg_id,
                "lots": leg.lots,
                "stop_loss_value": leg_config.stop_loss_value if leg_config else None,
                "stop_loss_type": leg_config.stop_loss_type if leg_config else None,
                "target_profit_value": leg_config.target_profit_value if leg_config else None,
                "target_profit_type": leg_config.target_profit_type if leg_config else None,
                "trail_sl_value": leg_config.trail_sl_value if leg_config else None,
                "trail_sl_step": leg_config.trail_sl_step if leg_config else None,
                "reentry_limit": leg_config.reentry_limit if leg_config else 0,
                "reentry_type": leg_config.reentry_type if leg_config else "IMMEDIATE",
                "reentry_momentum_pts": leg_config.reentry_momentum_pts if leg_config else 2.0,
                "initial_momentum_pts": leg_config.initial_momentum_pts if leg_config else None,
                "hedge_policy": leg_config.hedge_policy if leg_config else "CLOSE_BOTH",
                "hedge_for_leg_id": leg_config.hedge_for_leg_id if leg_config else None,
                "strike_selection_policy": getattr(leg_config, "strike_selection_policy", "LOWER_STRIKE") if leg_config else "LOWER_STRIKE",
                "parent_trade_policy": getattr(leg_config, "parent_trade_policy", "ROOT_PARENT") if leg_config else "ROOT_PARENT",
                "root_trade_id": trade_id,
                "stopped_spot": initial_spot
            }

            is_mom = leg_config and leg_config.initial_momentum_pts is not None and leg_config.initial_momentum_pts > 0
            initial_status = LegState.INITIAL_MOMENTUM_WAIT if is_mom else LegState.ENTERED

            leg_state = LegExecutionState(
                trade_id=trade_id,
                parent_trade_id=None,
                leg_id=leg.leg_id,
                strategy_id="0DTE_STRADDLE",
                position_type=leg.position_type,
                option_type=leg.option_type,
                strike=leg.strike,
                expiry_date=leg.expiry_date,
                ticker=leg.ticker,
                entry_premium=leg.entry_premium,
                entry_time=entry_time_obj,
                entry_date=run_date,
                current_premium=leg.entry_premium,
                status=initial_status,
                metadata=meta
            )
            position_manager.add_leg(leg_state)
            
            if initial_status == LegState.INITIAL_MOMENTUM_WAIT:
                exec_logger.log_event(
                    entry_time_str,
                    f"Selected {leg.option_type.value} Strike {int(leg.strike)}. Waiting for {leg_config.initial_momentum_pts} pt momentum breakout..."
                )
            else:
                exec_logger.log_event(
                    entry_time_str,
                    f"Entered {leg.option_type.value}\nStrike {int(leg.strike)}\nPremium {leg.entry_premium:.2f}"
                )

        # Resolve initial baseline premium using 09:25 Open price
        baseline_time_str = entry_time_obj.strftime("%H:%M:59")
        for leg in list(position_manager.legs.values()):
            if leg.status == LegState.INITIAL_MOMENTUM_WAIT:
                if leg.ticker in options_lookup and baseline_time_str in options_lookup[leg.ticker]:
                    ohlc = options_lookup[leg.ticker][baseline_time_str]
                    open_price = ohlc.get("Open", leg.entry_premium)
                    logger.info(f"Leg {leg.trade_id} ({leg.option_type.value}) baseline updated to {entry_time_str} Open price: {open_price:.2f} (Close at selection was {leg.entry_premium:.2f})")
                    leg.entry_premium = open_price
                    leg.current_premium = open_price

        # Initialize Lazy Legs in WAITING state if defined in config
        for leg_config in self.config.legs:
            if leg_config.lazy_trigger_leg_id is not None:
                lazy_trade_id = f"Lazy_{leg_config.leg_id}"
                meta = {
                    "leg_config_id": leg_config.leg_id,
                    "lots": leg_config.lots,
                    "stop_loss_value": leg_config.stop_loss_value,
                    "stop_loss_type": leg_config.stop_loss_type,
                    "target_profit_value": leg_config.target_profit_value,
                    "target_profit_type": leg_config.target_profit_type,
                    "trail_sl_value": leg_config.trail_sl_value,
                    "trail_sl_step": leg_config.trail_sl_step,
                    "lazy_trigger_leg_id": leg_config.lazy_trigger_leg_id,
                    "reentry_limit": leg_config.reentry_limit,
                    "reentry_type": leg_config.reentry_type,
                    "reentry_momentum_pts": leg_config.reentry_momentum_pts,
                    "initial_momentum_pts": leg_config.initial_momentum_pts,
                    "hedge_policy": leg_config.hedge_policy,
                    "hedge_for_leg_id": leg_config.hedge_for_leg_id,
                    "strike_selection_policy": getattr(leg_config, "strike_selection_policy", "LOWER_STRIKE"),
                    "parent_trade_policy": getattr(leg_config, "parent_trade_policy", "ROOT_PARENT"),
                    "root_trade_id": lazy_trade_id,
                    "stopped_spot": initial_spot
                }
                
                lazy_state = LegExecutionState(
                    trade_id=lazy_trade_id,
                    parent_trade_id=None,
                    leg_id=leg_config.leg_id,
                    strategy_id="0DTE_STRADDLE",
                    position_type=leg_config.position_type,
                    option_type=leg_config.option_type,
                    strike=0.0,
                    expiry_date=entry_state.expiry_date,
                    ticker="",
                    entry_premium=0.0,
                    entry_time=entry_time_obj,
                    entry_date=run_date,
                    current_premium=0.0,
                    status=LegState.WAITING,
                    metadata=meta
                )
                position_manager.add_leg(lazy_state)
                logger.info(f"Initialized Lazy Leg {leg_config.leg_id} ({leg_config.option_type.value}) in WAITING state. Trigger: Leg {leg_config.lazy_trigger_leg_id}")

        # 6. Run minute-by-minute simulation loop
        current_time = datetime.datetime.combine(run_date, entry_time_obj)
        end_time = datetime.datetime.combine(run_date, exit_time_obj)
        delta_min = datetime.timedelta(minutes=1)

        max_margin_required = 0.0
        current_time += delta_min  # Step to 09:26:00
        
        # Pre-extract spot prices for the day for fast dict lookup
        spot_dict = {}
        if self.data_loader._spot_df is not None:
            try:
                sub_spot = self.data_loader._spot_df.loc[current_time:end_time]
                for ts_idx, row in sub_spot.iterrows():
                    spot_dict[ts_idx.time()] = float(row['close'])
            except Exception:
                pass

        while current_time <= end_time:
            time_obj = current_time.time()
            time_str = time_obj.strftime("%H:%M")
            query_time_str = f"{time_obj.hour:02d}:{time_obj.minute:02d}:59"
            current_spot = spot_dict.get(time_obj) or entry_state.spot_price or 0.0

            # Step 0: Evaluate Initial and Lazy Legs waiting for Momentum trigger
            for leg in list(position_manager.legs.values()):
                if leg.status in (LegState.INITIAL_MOMENTUM_WAIT, LegState.LAZY_MOMENTUM_WAIT):
                    if leg.ticker not in options_lookup or query_time_str not in options_lookup[leg.ticker]:
                        continue
                    
                    ohlc = options_lookup[leg.ticker][query_time_str]
                    current_prem = PriceResolver.resolve_price(ohlc, self.config.execution_price_source)
                    
                    # 1. Check if next-candle open entry is pending
                    if leg.metadata.get("pending_next_candle_entry"):
                        open_price = ohlc.get("Open", leg.entry_premium)
                        leg.entry_premium = open_price
                        leg.current_premium = open_price
                        leg.entry_time = time_obj
                        
                        position_manager.update_leg_status(leg.trade_id, LegState.ENTERED)
                        leg.metadata.pop("pending_next_candle_entry", None)
                        
                        log_prefix = "Initial Momentum" if leg.status == LegState.INITIAL_MOMENTUM_WAIT else "Lazy Momentum"
                        exec_logger.log_event(
                            time_str,
                            f"{log_prefix} Entered (Next Candle Open) ({leg.option_type.value})\nStrike {int(leg.strike)}\nPremium {leg.entry_premium:.2f}"
                        )
                        continue
                    
                    # 2. Update baseline for lazy legs at the first candle after trigger
                    if leg.status == LegState.LAZY_MOMENTUM_WAIT and leg.metadata.get("lazy_baseline_needs_update"):
                        open_price = ohlc.get("Open", leg.entry_premium)
                        leg.entry_premium = open_price
                        leg.current_premium = open_price
                        leg.metadata.pop("lazy_baseline_needs_update", None)
                        logger.info(f"Lazy Leg {leg.trade_id} ({leg.option_type.value}) baseline updated to {time_str} Open price: {open_price:.2f}")

                    # 3. Check for momentum trigger in current candle
                    momentum_pts = leg.metadata.get("reentry_momentum_pts", 5.0)
                    baseline = leg.entry_premium
                    
                    triggered = False
                    trigger_price = baseline
                    
                    if leg.position_type == PositionType.SELL:
                        # SELL: We profit when premium drops, so entry is in favor of trade (dropping)
                        trigger_price = baseline - momentum_pts
                        check_price = ohlc.get("Low", current_prem)
                        if check_price <= trigger_price:
                            triggered = True
                    else: # BUY
                        # BUY: We profit when premium rises, so entry is in favor of trade (rising)
                        trigger_price = baseline + momentum_pts
                        check_price = ohlc.get("High", current_prem)
                        if check_price >= trigger_price:
                            triggered = True
                            
                    if triggered:
                        log_prefix = "Initial Momentum" if leg.status == LegState.INITIAL_MOMENTUM_WAIT else "Lazy Momentum"
                        leg.metadata["pending_next_candle_entry"] = True
                        exec_logger.log_event(
                            time_str,
                            f"{log_prefix} Triggered ({leg.option_type.value}) at trigger {trigger_price:.2f}. Will enter at next candle Open."
                        )

            # Step 1 & 2: Read current option premium & update MTM (Use Safe Snapshot iteration)
            active_legs = position_manager.get_active_and_entered_legs_snapshot()
            for leg in active_legs:
                if leg.ticker not in options_lookup or query_time_str not in options_lookup[leg.ticker]:
                    # Forward-fill using last known current premium if available
                    if leg.current_premium is not None and leg.current_premium > 0:
                        current_price = leg.current_premium
                        logger.debug(f"Option price missing for {leg.ticker} at {query_time_str}. Forward-filled with last price {current_price}.")
                    else:
                        raise ValueError(f"Missing option price for contract {leg.ticker} at timestamp {run_date} {query_time_str} and no previous price available to forward-fill.")
                else:
                    ohlc = options_lookup[leg.ticker][query_time_str]
                    current_price = PriceResolver.resolve_price(ohlc, self.config.execution_price_source)
                
                PLMonitoringEngine.update_leg_pnl(leg, current_price, current_time)

            # Strategy-wide Risk Engine Evaluation
            portfolio_pnl = sum(t.pnl for t in tradebook_manager.get_all_trades()) + sum(l.running_mtm for l in position_manager.get_legs_by_status(LegState.ACTIVE))
            risk_engine.update_metrics(portfolio_pnl, time_obj)
            should_portfolio_exit, risk_reason = risk_engine.should_exit_portfolio(portfolio_pnl, time_obj)
            
            if should_portfolio_exit:
                logger.info(f"Strategy Risk Engine triggered portfolio exit. Reason: {risk_reason}")
                active_legs = position_manager.get_active_and_entered_legs_snapshot()
                for leg in active_legs:
                    leg.exit_premium = leg.current_premium
                    leg.exit_time = time_obj
                    leg.exit_reason = risk_reason
                    leg.metadata["stopped_spot"] = current_spot
                    position_manager.update_leg_status(leg.trade_id, LegState.EXITED)
                    position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
                    
                    record = self.create_trade_record(leg, risk_reason, leg.exit_premium, time_obj)
                    tradebook_manager.record_trade(record)
                    
                    exec_logger.log_event(
                        time_str,
                        f"Risk Engine Exit for {leg.option_type.value}\nExit Premium {leg.exit_premium:.2f}\nTrade Closed"
                    )
                break

            # Step 3: Evaluate Target (Safe Snapshot iteration)
            active_legs = position_manager.get_active_and_entered_legs_snapshot()
            for leg in active_legs:
                if leg.status == LegState.ACTIVE:
                    # Resolve Target price: Low for SELL, High for BUY
                    if leg.ticker in options_lookup and query_time_str in options_lookup[leg.ticker]:
                        ohlc = options_lookup[leg.ticker][query_time_str]
                        target_check_price = ohlc.get("Low" if leg.position_type == PositionType.SELL else "High", leg.current_premium)
                    else:
                        target_check_price = leg.current_premium

                    if LegExecutor.evaluate_target(leg, target_check_price):
                        leg.exit_premium = LegExecutor.get_target_premium(leg)
                        leg.exit_time = time_obj
                        leg.exit_reason = "TARGET"
                        leg.metadata["stopped_spot"] = current_spot
                        position_manager.update_leg_status(leg.trade_id, LegState.EXITED)
                        
                        record = self.create_trade_record(leg, "TARGET", leg.exit_premium, time_obj)
                        tradebook_manager.record_trade(record)
                        
                        exec_logger.log_event(
                            time_str,
                            f"Target Hit for {leg.option_type.value}\nExit Premium {leg.exit_premium:.2f}\nTrade Closed"
                        )

            # Step 4: Evaluate Stop Loss (Safe Snapshot iteration)
            active_legs = position_manager.get_active_and_entered_legs_snapshot()
            sl_triggered_legs = []
            for leg in active_legs:
                if leg.status == LegState.ACTIVE:
                    # Resolve SL price: High for SELL, Low for BUY
                    if leg.ticker in options_lookup and query_time_str in options_lookup[leg.ticker]:
                        ohlc = options_lookup[leg.ticker][query_time_str]
                        sl_check_price = ohlc.get("High" if leg.position_type == PositionType.SELL else "Low", leg.current_premium)
                        close_price = ohlc.get("Close", leg.current_premium)
                    else:
                        sl_check_price = leg.current_premium
                        close_price = leg.current_premium

                    if LegExecutor.evaluate_stop_loss(leg, sl_check_price):
                        leg.exit_premium = close_price  # Exit at the close price of the candle
                        leg.exit_time = time_obj
                        leg.exit_reason = "SL"
                        leg.metadata["stopped_spot"] = current_spot
                        position_manager.update_leg_status(leg.trade_id, LegState.EXITED)
                        
                        record = self.create_trade_record(leg, "SL", leg.exit_premium, time_obj)
                        tradebook_manager.record_trade(record)
                        sl_triggered_legs.append(leg)
                        
                        exec_logger.log_event(
                            time_str,
                            f"Stop Loss Hit for {leg.option_type.value}\nExit Premium {leg.exit_premium:.2f}\nTrade Closed"
                        )

                        # Apply Hedge Policy
                        hp = leg.metadata.get("hedge_policy", "CLOSE_BOTH")
                        if hp == "CLOSE_BOTH":
                            for hl in active_legs:
                                if hl.status == LegState.ACTIVE and hl.metadata.get("hedge_for_leg_id") == leg.leg_id:
                                    hl_close_price = hl.current_premium
                                    if hl.ticker in options_lookup and query_time_str in options_lookup[hl.ticker]:
                                        hl_close_price = options_lookup[hl.ticker][query_time_str].get("Close", hl.current_premium)
                                    hl.exit_premium = hl_close_price
                                    hl.exit_time = time_obj
                                    hl.exit_reason = "HEDGE_CLOSE_ON_SL"
                                    position_manager.update_leg_status(hl.trade_id, LegState.EXITED)
                                    hrec = self.create_trade_record(hl, "HEDGE_CLOSE_ON_SL", hl.exit_premium, time_obj)
                                    tradebook_manager.record_trade(hrec)
                                    exec_logger.log_event(time_str, f"Closed Hedge Leg {hl.trade_id} (Linked to {leg.trade_id})")


            # Step 5: Evaluate Time Exit (Safe Snapshot iteration)
            active_legs = position_manager.get_active_and_entered_legs_snapshot()
            for leg in active_legs:
                if leg.status == LegState.ACTIVE:
                    if LegExecutor.evaluate_time_exit(leg, time_obj, exit_time_obj):
                        leg.exit_premium = leg.current_premium
                        leg.exit_time = time_obj
                        leg.exit_reason = "TIME_EXIT"
                        leg.metadata["stopped_spot"] = current_spot
                        position_manager.update_leg_status(leg.trade_id, LegState.EXITED)
                        
                        record = self.create_trade_record(leg, "TIME_EXIT", leg.exit_premium, time_obj)
                        tradebook_manager.record_trade(record)
                        
                        exec_logger.log_event(
                            time_str,
                            f"Time Exit hit for {leg.option_type.value}\nExit Premium {leg.exit_premium:.2f}\nTrade Closed"
                        )

            # Step 6: Evaluate Lazy Leg Activation (from SL triggers in this minute)
            for leg in sl_triggered_legs:
                waiting_legs = position_manager.get_legs_by_status(LegState.WAITING)
                for w_leg in waiting_legs:
                    trigger_id = w_leg.metadata.get("lazy_trigger_leg_id")
                    if trigger_id == leg.leg_id:
                        logger.info(f"Triggering Lazy Leg {w_leg.leg_id} ({w_leg.option_type.value}) due to Leg {leg.leg_id} SL exit.")
                        leg.metadata["triggered_lazy"] = True
                        
                        snapshot_rows = []
                        for ticker, time_pxs in options_lookup.items():
                            if query_time_str in time_pxs:
                                m = PLMonitoringEngine.ticker_rx.match(ticker)
                                if m:
                                    day_str, month_str, year_str, strike_str, opt_type_str = m.groups()
                                    try:
                                        date_str = f"{day_str}{month_str}{year_str}"
                                        exp_date = datetime.datetime.strptime(date_str, "%d%b%y").date()
                                    except ValueError:
                                        continue
                                    
                                    if opt_type_str.upper() == w_leg.option_type.value and exp_date == entry_state.expiry_date:
                                        snapshot_rows.append({
                                            "Ticker": ticker,
                                            "Open": time_pxs[query_time_str].get("Open", time_pxs[query_time_str]["Close"]),
                                            "High": time_pxs[query_time_str].get("High", time_pxs[query_time_str]["Close"]),
                                            "Low": time_pxs[query_time_str].get("Low", time_pxs[query_time_str]["Close"]),
                                            "Close": time_pxs[query_time_str]["Close"],
                                            "Strike": float(strike_str)
                                        })
                                        
                        if not snapshot_rows:
                            raise ValueError(f"No option contracts found to resolve Lazy Leg {w_leg.leg_id} at {query_time_str}")
                            
                        df_snap = pd.DataFrame(snapshot_rows)
                        lazy_leg_config = next((lc for lc in self.config.legs if lc.leg_id == w_leg.leg_id), None)
                        target_prem = lazy_leg_config.target_premium if lazy_leg_config else 20.0
                        policy = getattr(lazy_leg_config, "strike_selection_policy", "LOWER_STRIKE") or getattr(self.config, "strike_selection_policy", "LOWER_STRIKE")
                        
                        selection_result, select_logs = self.strategy_engine.strike_selector.select_strike(
                            df=df_snap,
                            option_type=w_leg.option_type,
                            expiry_date=entry_state.expiry_date,
                            target_premium=target_prem,
                            spot_price=current_spot,
                            policy=policy
                        )
                        
                        if not selection_result:
                            raise ValueError(f"Failed to resolve contract for Lazy Leg {w_leg.leg_id} using policy {policy}")

                        w_leg.ticker = selection_result["ticker"]
                        w_leg.strike = selection_result["strike"]
                        w_leg.entry_premium = selection_result["close"]
                        w_leg.current_premium = selection_result["close"]
                        w_leg.entry_time = time_obj
                        w_leg.entry_date = run_date
                        
                        old_trade_id = w_leg.trade_id
                        lazy_trade_id = tradebook_manager.generate_trade_id()
                        position_manager.rename_leg(old_trade_id, lazy_trade_id)
                        
                        w_leg.parent_trade_id = None
                        w_leg.metadata["root_trade_id"] = lazy_trade_id
                        w_leg.metadata["stopped_spot"] = current_spot
                        
                        is_lazy_mom = lazy_leg_config and lazy_leg_config.reentry_momentum_pts > 0
                        lazy_status = LegState.LAZY_MOMENTUM_WAIT if is_lazy_mom else LegState.ENTERED
                        
                        if is_lazy_mom:
                            w_leg.metadata["lazy_baseline_needs_update"] = True
                            
                        position_manager.update_leg_status(lazy_trade_id, lazy_status)
                        
                        if lazy_status == LegState.LAZY_MOMENTUM_WAIT:
                            exec_logger.log_event(
                                time_str,
                                f"Lazy Leg Triggered ({w_leg.option_type.value}) - Strike {int(w_leg.strike)}. Waiting for {lazy_leg_config.reentry_momentum_pts} pt momentum breakout from {w_leg.entry_premium:.2f}..."
                            )
                        else:
                            exec_logger.log_event(
                                time_str,
                                f"Lazy Leg Triggered ({w_leg.option_type.value})\nEntered {w_leg.option_type.value}\nStrike {int(w_leg.strike)}\nPremium {w_leg.entry_premium:.2f}"
                            )

            # Step 7: Evaluate Re-entry
            exited_legs = position_manager.get_legs_by_status(LegState.EXITED)
            for leg in exited_legs:
                if leg.metadata.get("triggered_lazy", False):
                    position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
                    logger.info(f"Leg {leg.trade_id} triggered a lazy leg. No reentries allowed. Finalized as COMPLETED.")
                    continue
                
                re_limit = leg.metadata.get("reentry_limit", 0)
                if leg.reentry_count < re_limit and time_obj < no_reentry_time_obj:
                    position_manager.update_leg_status(leg.trade_id, LegState.REENTRY_WAIT)
                    logger.info(f"Leg {leg.trade_id} moved to REENTRY_WAIT. Reentry count: {leg.reentry_count}/{re_limit}")
                else:
                    position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
                    logger.info(f"Leg {leg.trade_id} finalized as COMPLETED. No reentries remaining.")

            reentry_waiting_legs = position_manager.get_legs_by_status(LegState.REENTRY_WAIT)
            for leg in reentry_waiting_legs:
                if time_obj >= no_reentry_time_obj:
                    position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
                    logger.info(f"Leg {leg.trade_id} window for reentry closed. Moved to COMPLETED.")
                    continue

                if leg.ticker not in options_lookup or query_time_str not in options_lookup[leg.ticker]:
                    continue
                
                ohlc = options_lookup[leg.ticker][query_time_str]
                current_prem = PriceResolver.resolve_price(ohlc, self.config.execution_price_source)

                # 1. Check if next-candle open re-entry is pending
                if leg.metadata.get("pending_next_candle_reentry"):
                    open_price = ohlc.get("Open", leg.entry_premium)
                    
                    parent_policy = leg.metadata.get("parent_trade_policy", "ROOT_PARENT")
                    root_trade_id = leg.metadata.get("root_trade_id", leg.trade_id)
                    parent_id = ParentPolicyEngine.resolve_parent_id(
                        policy=parent_policy,
                        current_trade_id=leg.trade_id,
                        parent_trade_id=leg.parent_trade_id,
                        root_trade_id=root_trade_id
                    )
                    
                    new_trade_id = tradebook_manager.generate_trade_id(parent_trade_id=parent_id)
                    
                    new_meta = leg.metadata.copy()
                    new_meta["root_trade_id"] = root_trade_id
                    new_meta["stopped_spot"] = current_spot
                    new_meta.pop("pending_next_candle_reentry", None)
                    
                    new_leg_state = LegExecutionState(
                        trade_id=new_trade_id,
                        parent_trade_id=parent_id,
                        leg_id=leg.leg_id,
                        strategy_id=leg.strategy_id,
                        position_type=leg.position_type,
                        option_type=leg.option_type,
                        strike=leg.strike,
                        expiry_date=leg.expiry_date,
                        ticker=leg.ticker,
                        entry_premium=open_price,
                        entry_time=time_obj,
                        entry_date=run_date,
                        current_premium=open_price,
                        status=LegState.ENTERED,
                        reentry_count=leg.reentry_count + 1,
                        metadata=new_meta
                    )
                    
                    position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
                    position_manager.add_leg(new_leg_state)
                    
                    exec_logger.log_event(
                        time_str,
                        f"Re-entered (Next Candle Open) {new_leg_state.option_type.value} ({new_leg_state.trade_id})\nStrike {int(new_leg_state.strike)}\nPremium {new_leg_state.entry_premium:.2f}"
                    )
                    continue

                re_type = leg.metadata.get("reentry_type", "IMMEDIATE")
                re_val = leg.metadata.get("reentry_momentum_pts", 2.0)
                stopped_prem = leg.exit_premium if leg.exit_premium is not None else leg.entry_premium
                stopped_spot = leg.metadata.get("stopped_spot", 0.0)

                trigger_reentry, trigger_px, reason = ReMomentumEngine.should_reenter(
                    leg=leg,
                    current_premium=current_prem,
                    current_spot=current_spot,
                    reentry_type=re_type,
                    reentry_value=re_val,
                    stopped_premium=stopped_prem,
                    stopped_spot=stopped_spot
                )

                if trigger_reentry:
                    if re_type.upper() == "IMMEDIATE":
                        parent_policy = leg.metadata.get("parent_trade_policy", "ROOT_PARENT")
                        root_trade_id = leg.metadata.get("root_trade_id", leg.trade_id)
                        parent_id = ParentPolicyEngine.resolve_parent_id(
                            policy=parent_policy,
                            current_trade_id=leg.trade_id,
                            parent_trade_id=leg.parent_trade_id,
                            root_trade_id=root_trade_id
                        )
                        
                        new_trade_id = tradebook_manager.generate_trade_id(parent_trade_id=parent_id)
                        
                        new_meta = leg.metadata.copy()
                        new_meta["root_trade_id"] = root_trade_id
                        new_meta["stopped_spot"] = current_spot
                        
                        new_leg_state = LegExecutionState(
                            trade_id=new_trade_id,
                            parent_trade_id=parent_id,
                            leg_id=leg.leg_id,
                            strategy_id=leg.strategy_id,
                            position_type=leg.position_type,
                            option_type=leg.option_type,
                            strike=leg.strike,
                            expiry_date=leg.expiry_date,
                            ticker=leg.ticker,
                            entry_premium=current_prem,
                            entry_time=time_obj,
                            entry_date=run_date,
                            current_premium=current_prem,
                            status=LegState.ENTERED,
                            reentry_count=leg.reentry_count + 1,
                            metadata=new_meta
                        )
                        
                        position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
                        position_manager.add_leg(new_leg_state)
                        
                        exec_logger.log_event(
                            time_str,
                            f"Re-entered {new_leg_state.option_type.value} ({new_leg_state.trade_id})\nStrike {int(new_leg_state.strike)}\nPremium {new_leg_state.entry_premium:.2f}"
                        )
                    else:
                        leg.metadata["pending_next_candle_reentry"] = True
                        exec_logger.log_event(
                            time_str,
                            f"Re-entry Triggered ({leg.option_type.value}) at trigger {trigger_px:.2f}. Will enter at next candle Open."
                        )

            # Step 8: Update Strategy State (Transition ENTERED to ACTIVE)
            entered_legs = position_manager.get_legs_by_status(LegState.ENTERED)
            for leg in entered_legs:
                position_manager.update_leg_status(leg.trade_id, LegState.ACTIVE)

            # Track Maximum Portfolio Margin
            current_margin = 0.0
            active_margin_legs = position_manager.get_active_and_entered_legs_snapshot()
            sell_legs = [l for l in active_margin_legs if l.position_type == PositionType.SELL]
            buy_legs = [l for l in active_margin_legs if l.position_type == PositionType.BUY]
            
            for sl in sell_legs:
                is_hedged = any(bl for bl in buy_legs if bl.metadata.get('hedge_for_leg_id') == sl.leg_id)
                lots = sl.metadata.get("lots", 1)
                if is_hedged:
                    current_margin += 50000.0 * lots
                else:
                    current_margin += 115000.0 * lots
            
            if current_margin > max_margin_required:
                max_margin_required = current_margin

            # Step 9: Generate execution log
            current_active_legs = position_manager.get_legs_by_status(LegState.ACTIVE)
            if current_active_legs and not silent:
                msg_parts = ["Premium Updated"]
                for leg in current_active_legs:
                    sign = "+" if leg.running_mtm >= 0 else ""
                    msg_parts.append(f"{leg.option_type.value} Premium\n{leg.current_premium:.2f}\nRunning MTM\n{sign}{leg.running_mtm:.2f}")
                exec_logger.log_event(time_str, "\n".join(msg_parts))

            current_time += delta_min

        # End of session session close policy logic
        final_active_legs = position_manager.get_legs_by_status(LegState.ACTIVE) + position_manager.get_legs_by_status(LegState.ENTERED)
        final_time_str = exit_time_obj.strftime("%H:%M")
        
        session_policy = self.config.session_close_policy
        for leg in final_active_legs:
            action = SessionCloseEngine.get_exit_action(session_policy, leg)
            
            if action == "FORCE_CLOSE":
                exit_reason = "FORCE_CLOSE"
            elif action == "HOLD":
                exit_reason = "HOLD_POSITION"
            elif action == "ROLL":
                exit_reason = "ROLL_OVER"
            else:
                exit_reason = "FORCE_CLOSE"
                
            leg.exit_premium = leg.current_premium
            leg.exit_time = exit_time_obj
            leg.exit_reason = exit_reason
            leg.metadata["stopped_spot"] = current_spot
            
            position_manager.update_leg_status(leg.trade_id, LegState.EXITED)
            position_manager.update_leg_status(leg.trade_id, LegState.COMPLETED)
            
            record = self.create_trade_record(leg, exit_reason, leg.exit_premium, exit_time_obj)
            tradebook_manager.record_trade(record)
            
            exec_logger.log_event(
                final_time_str,
                f"Session End Exit ({exit_reason}) for {leg.option_type.value}\nExit Premium {leg.exit_premium:.2f}\nTrade Closed"
            )

        # Calculate final metrics and validate trade IDs
        all_closed_trades = tradebook_manager.get_all_trades()
        TradeIDValidator.validate_trades(all_closed_trades)
        
        total_pnl = sum(t.pnl for t in all_closed_trades)
        logger.info(f"Strategy execution completed on {run_date}. Total PnL: {total_pnl:.2f}. Recorded trades: {len(all_closed_trades)}")
        
        return {
            "date": run_date,
            "status": "COMPLETED",
            "trades": all_closed_trades,
            "portfolio_pnl": total_pnl,
            "max_margin": max_margin_required,
            "logs": exec_logger.logs
        }
