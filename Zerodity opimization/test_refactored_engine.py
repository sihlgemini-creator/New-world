import unittest
import datetime
import pandas as pd
from engine.models import LegExecutionState, PositionType, OptionType, LegState, TradeRecord
from engine.price_resolver import PriceResolver
from engine.re_momentum_engine import ReMomentumEngine
from engine.strategy_risk_engine import StrategyRiskEngine
from engine.parent_policy_engine import ParentPolicyEngine
from engine.session_close_engine import SessionCloseEngine
from engine.trade_id_validator import TradeIDValidator, TradeIDValidationError
from engine.strike_selection import StrikeSelectionEngine

class TestRefactoredEngine(unittest.TestCase):
    
    def test_price_resolver(self):
        ohlc = {"Open": 10.0, "High": 20.0, "Low": 5.0, "Close": 15.0}
        
        self.assertEqual(PriceResolver.resolve_price(ohlc, "OPEN"), 10.0)
        self.assertEqual(PriceResolver.resolve_price(ohlc, "HIGH"), 20.0)
        self.assertEqual(PriceResolver.resolve_price(ohlc, "LOW"), 5.0)
        self.assertEqual(PriceResolver.resolve_price(ohlc, "CLOSE"), 15.0)
        self.assertEqual(PriceResolver.resolve_price(ohlc, "OHLC AVERAGE"), 12.5) # (10+20+5+15)/4
        self.assertEqual(PriceResolver.resolve_price(ohlc, "TYPICAL PRICE"), 13.333333333333334) # (20+5+15)/3
        self.assertEqual(PriceResolver.resolve_price(ohlc, "WEIGHTED PRICE"), 13.75) # (20+5+2*15)/4

    def test_strike_selection_policy(self):
        engine = StrikeSelectionEngine()
        
        # Build options dataframe
        df = pd.DataFrame([
            {"Ticker": "NIFTY22AUG2424700CE.NFO", "Close": 24.5, "Open": 24.5, "High": 25.0, "Low": 24.0, "Volume": 100, "Open Interest": 1000},
            {"Ticker": "NIFTY22AUG2424800CE.NFO", "Close": 25.5, "Open": 25.5, "High": 26.0, "Low": 25.0, "Volume": 100, "Open Interest": 1000},
        ])
        
        # Test tie break policies: 24.5 and 25.5 both have abs_diff = 0.5 from target 25.0
        expiry = pd.Timestamp("2024-08-22")
        
        # LOWER_STRIKE: should select 24700
        res_l, _ = engine.select_strike(df, OptionType.CE, expiry, 25.0, spot_price=24750.0, policy="LOWER_STRIKE")
        self.assertEqual(res_l["strike"], 24700.0)
        
        # HIGHER_STRIKE: should select 24800
        res_h, _ = engine.select_strike(df, OptionType.CE, expiry, 25.0, spot_price=24750.0, policy="HIGHER_STRIKE")
        self.assertEqual(res_h["strike"], 24800.0)
        
        # NEAREST_ATM: spot is 24780. 24800 is closer to spot (20 pts) than 24700 (80 pts)
        res_atm, _ = engine.select_strike(df, OptionType.CE, expiry, 25.0, spot_price=24780.0, policy="NEAREST_ATM")
        self.assertEqual(res_atm["strike"], 24800.0)

    def test_re_momentum_engine(self):
        # Create dummy leg state
        leg = LegExecutionState(
            trade_id="Trade_1",
            parent_trade_id=None,
            leg_id=1,
            strategy_id="Dummy",
            position_type=PositionType.SELL,
            option_type=OptionType.CE,
            strike=25000.0,
            expiry_date=datetime.date(2024, 8, 22),
            ticker="DummyTickerCE",
            entry_premium=25.0,
            entry_time=datetime.time(9, 25),
            entry_date=datetime.date(2024, 8, 22)
        )
        
        # PREMIUM_DIFFERENCE: SHORT CE
        # Stopped out premium = 25.0. Re-enter if premium falls by 5 pts (i.e. <= 20.0)
        should_re, trig_px, reason = ReMomentumEngine.should_reenter(
            leg=leg,
            current_premium=19.5,
            current_spot=25000.0,
            reentry_type="PREMIUM_DIFFERENCE",
            reentry_value=5.0,
            stopped_premium=25.0,
            stopped_spot=25000.0
        )
        self.assertTrue(should_re)
        self.assertEqual(trig_px, 20.0)
        
        # UNDERLYING_PRICE: SHORT CE
        # Re-enter if spot drops by 100 points (i.e. <= 24900.0)
        should_re_spot, trig_px_spot, reason_spot = ReMomentumEngine.should_reenter(
            leg=leg,
            current_premium=22.0,
            current_spot=24890.0,
            reentry_type="UNDERLYING_PRICE",
            reentry_value=100.0,
            stopped_premium=25.0,
            stopped_spot=25000.0
        )
        self.assertTrue(should_re_spot)
        self.assertEqual(trig_px_spot, 24900.0)

    def test_strategy_risk_engine(self):
        # Target 50 points, SL 30 points
        risk = StrategyRiskEngine(
            portfolio_target_value=50.0,
            portfolio_sl_value=30.0,
            portfolio_lock_min_pnl=40.0,
            portfolio_lock_profit=20.0,
            trail_portfolio_sl_step=10.0,
            trail_portfolio_sl_value=5.0,
            exit_time=datetime.time(15, 25)
        )
        
        # Time exit check
        exit_triggered, reason = risk.should_exit_portfolio(10.0, datetime.time(15, 30))
        self.assertTrue(exit_triggered)
        self.assertIn("PORTFOLIO_TIME_EXIT", reason)
        
        # Target hit check
        exit_triggered, reason = risk.should_exit_portfolio(55.0, datetime.time(10, 0))
        self.assertTrue(exit_triggered)
        self.assertIn("PORTFOLIO_TARGET_HIT", reason)
        
        # Lock profit check: first reach min pnl, then drop below lock profit
        risk.update_metrics(45.0, datetime.time(10, 5))
        exit_triggered, reason = risk.should_exit_portfolio(18.0, datetime.time(10, 10))
        self.assertTrue(exit_triggered)
        self.assertIn("PORTFOLIO_LOCK_TRIGGERED", reason)

    def test_parent_policy_engine(self):
        # ROOT_PARENT
        parent_id = ParentPolicyEngine.resolve_parent_id(
            policy="ROOT_PARENT",
            current_trade_id="Trade_1.1",
            parent_trade_id="Trade_1",
            root_trade_id="Trade_1"
        )
        self.assertEqual(parent_id, "Trade_1")
        
        # DIRECT_PARENT
        parent_id_direct = ParentPolicyEngine.resolve_parent_id(
            policy="DIRECT_PARENT",
            current_trade_id="Trade_1.1",
            parent_trade_id="Trade_1",
            root_trade_id="Trade_1"
        )
        self.assertEqual(parent_id_direct, "Trade_1.1")

    def test_session_close_engine(self):
        # HOLD
        action = SessionCloseEngine.get_exit_action("HOLD_POSITION", None)
        self.assertEqual(action, "HOLD")
        
        # FORCE_CLOSE
        action_force = SessionCloseEngine.get_exit_action("FORCE_CLOSE", None)
        self.assertEqual(action_force, "FORCE_CLOSE")

    def test_trade_id_validator(self):
        # Valid trade records
        t1 = TradeRecord(
            trade_id="T1", parent_trade_id=None, leg_id=1, strategy_id="S",
            strike=24000.0, expiry=datetime.date.today(), option_type=OptionType.CE,
            position_type=PositionType.SELL, entry_time=datetime.time(9,25),
            exit_time=datetime.time(10,0), entry_premium=25.0, exit_premium=10.0,
            exit_reason="TARGET", holding_time=35, pnl=15.0, mfe=15.0, mae=0.0
        )
        t2 = TradeRecord(
            trade_id="T2", parent_trade_id="T1", leg_id=1, strategy_id="S",
            strike=24000.0, expiry=datetime.date.today(), option_type=OptionType.CE,
            position_type=PositionType.SELL, entry_time=datetime.time(10,5),
            exit_time=datetime.time(11,0), entry_premium=20.0, exit_premium=5.0,
            exit_reason="TARGET", holding_time=55, pnl=15.0, mfe=15.0, mae=0.0
        )
        
        # Should not raise exception
        TradeIDValidator.validate_trades([t1, t2])
        
        # Duplicate trade ID
        t3 = TradeRecord(
            trade_id="T1", parent_trade_id=None, leg_id=2, strategy_id="S",
            strike=24000.0, expiry=datetime.date.today(), option_type=OptionType.PE,
            position_type=PositionType.SELL, entry_time=datetime.time(9,25),
            exit_time=datetime.time(10,0), entry_premium=25.0, exit_premium=10.0,
            exit_reason="TARGET", holding_time=35, pnl=15.0, mfe=15.0, mae=0.0
        )
        with self.assertRaises(TradeIDValidationError):
            TradeIDValidator.validate_trades([t1, t3])
            
        # Orphan child ID
        t4 = TradeRecord(
            trade_id="T4", parent_trade_id="NON_EXISTENT", leg_id=1, strategy_id="S",
            strike=24000.0, expiry=datetime.date.today(), option_type=OptionType.CE,
            position_type=PositionType.SELL, entry_time=datetime.time(10,5),
            exit_time=datetime.time(11,0), entry_premium=20.0, exit_premium=5.0,
            exit_reason="TARGET", holding_time=55, pnl=15.0, mfe=15.0, mae=0.0
        )
        with self.assertRaises(TradeIDValidationError):
            TradeIDValidator.validate_trades([t1, t4])

if __name__ == '__main__':
    unittest.main()
