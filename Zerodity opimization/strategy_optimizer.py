import os
import sys
import time
import datetime
import json
import yaml
import sqlite3
import argparse
import numpy as np
import pandas as pd
import optuna
from collections import OrderedDict
from typing import Dict, List, Any, Tuple, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Bounded Cache to prevent OOM while speeding up options daily data parsing
class BoundedCache:
    def __init__(self, maxsize=100):
        self.cache = OrderedDict()
        self.maxsize = maxsize

    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def set(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)

# Initialize logging early to WARNING level and disable file logging to avoid multi-process file locking I/ bottlenecks
from engine.logger import setup_logger
import logging
setup_logger(log_level=logging.ERROR, log_to_file=False)

# Global options daily data cache
options_data_cache = BoundedCache(maxsize=600)

# Global spot data cache
cached_spot_df = None

# Monkeypatch the DataLoader to use our BoundedCache before importing the engine
import engine.data_loader
original_load_daily = engine.data_loader.DataLoader.load_daily_options_data
original_load_spot = engine.data_loader.DataLoader.load_spot_data

def filter_options_data(res, filepath):
    import re
    import datetime
    basename = os.path.basename(filepath)
    m_digits = re.search(r'\d{8}', basename)
    if not m_digits:
        return res
    try:
        run_date = datetime.datetime.strptime(m_digits.group(0), "%d%m%Y").date()
    except Exception:
        return res
        
    filtered_res = {}
    ticker_rx = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$', re.IGNORECASE)
    for ticker, time_pxs in res.items():
        if ticker.startswith("NIFTY") and not ticker.startswith("BANKNIFTY"):
            m = ticker_rx.match(ticker)
            if m:
                try:
                    day_str, month_str, year_str = m.group(1), m.group(2), m.group(3)
                    exp_date = datetime.datetime.strptime(f"{day_str}{month_str}{year_str}", "%d%b%y").date()
                    if exp_date == run_date:
                        filtered_res[ticker] = time_pxs
                except Exception:
                    pass
    return filtered_res

def cached_load_daily_options_data(self, filepath):
    import pickle
    # 1. Check in-memory cache first
    cached = options_data_cache.get(filepath)
    if cached is not None:
        return cached

    # 2. Check disk pickle cache next
    db_dir = os.path.join(os.path.dirname(filepath), "pickle_cache")
    os.makedirs(db_dir, exist_ok=True)
    cache_filename = os.path.basename(filepath).replace(".csv", ".pkl")
    cache_filepath = os.path.join(db_dir, cache_filename)

    res = None
    if os.path.exists(cache_filepath):
        try:
            with open(cache_filepath, 'rb') as f:
                res = pickle.load(f)
            # Filter the loaded dictionary to optimize memory usage
            res = filter_options_data(res, filepath)
        except Exception:
            res = None

    if res is None:
        # 3. Load from original CSV and save to pickle cache
        res = original_load_daily(self, filepath)
        # Filter the loaded dictionary
        res = filter_options_data(res, filepath)
        try:
            temp_filepath = cache_filepath + ".tmp"
            with open(temp_filepath, 'wb') as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temp_filepath, cache_filepath)
        except Exception:
            if os.path.exists(temp_filepath):
                try: os.remove(temp_filepath)
                except: pass

    options_data_cache.set(filepath, res)
    return res

def cached_load_spot_data(self):
    global cached_spot_df
    if cached_spot_df is not None:
        self._spot_df = cached_spot_df
        return
    original_load_spot(self)
    cached_spot_df = self._spot_df

engine.data_loader.DataLoader.load_daily_options_data = cached_load_daily_options_data
engine.data_loader.DataLoader.load_spot_data = cached_load_spot_data

# Import framework engines
from engine.config import StrategyConfig
from engine.models import LegConfig, PositionType, OptionType
from engine.execution_engine import ExecutionEngine

# Ensure directory structures are initialized
os.makedirs("output", exist_ok=True)

# ----------------------------------------------------
# 1. Parameter Space Definitions & Defaults
# ----------------------------------------------------

DEFAULT_PARAMS = {
    # Main leg
    "main_premium": 25,
    "main_sl": 15,
    "main_target": 80,
    "main_momentum": 2,
    "main_reentry_type": "OFF",
    "main_reentry_limit": 0,
    
    # Lazy leg
    "lazy_premium": 20,
    "lazy_sl": 15,
    "lazy_target": 20,
    "lazy_momentum": 2,
    "lazy_reentry_type": "OFF",
    "lazy_reentry_limit": 0,
    
    # Portfolio
    "portfolio_sl": "OFF",
    "portfolio_target": "OFF",
    "strike_selection": "Closest Premium",
    "execution_price": "Close",
    "session_close": "Force Close",
    
    # Trailing Lock
    "profit_trigger": 20,
    "lock_profit": 5,
}

STAGE_1_SPACE = {
    "main_premium": [10, 12, 14, 16, 18, 20, 22, 24, 25, 26, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50],
    "main_sl": [5, 8, 10, 12, 15, 18, 20, 22, 25, 30, 35, 40],
    "main_target": [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 150],
    "main_momentum": [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15],
    "main_reentry_type": ["OFF", "RE ASAP", "RE MOMENTUM"],
    "main_reentry_limit": [0, 1, 2, 3, 4, 5]
}

STAGE_2_SPACE = {
    "lazy_premium": [10, 12, 15, 18, 20, 22, 25, 28, 30, 35, 40, 45, 50],
    "lazy_sl": [5, 8, 10, 12, 15, 18, 20, 25, 30],
    "lazy_target": [5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40],
    "lazy_momentum": [0, 1, 2, 3, 4, 5, 6, 8, 10],
    "lazy_reentry_type": ["OFF", "RE ASAP", "RE MOMENTUM"],
    "lazy_reentry_limit": [0, 1, 2, 3, 4]
}

STAGE_3_SPACE = {
    "portfolio_sl": ["OFF", "₹500", "₹1000", "₹1500", "₹2000", "₹2500", "₹3000", "₹3500", "₹4000", "₹5000"],
    "portfolio_target": ["OFF", "₹500", "₹1000", "₹1500", "₹2000", "₹2500", "₹3000", "₹3500", "₹4000", "₹5000", "₹6000", "₹7000"],
    "strike_selection": ["Closest Premium", "Lower Strike", "Higher Strike", "Nearest ATM", "Far OTM"],
    "execution_price": ["Open", "High", "Low", "Close", "OHLC Average", "Typical Price", "Weighted Price"],
    "session_close": ["Force Close", "Hold Position", "Roll Position", "BTST", "Positional"]
}

STAGE_4_SPACE = {
    "profit_trigger": [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150],
    "lock_profit": [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100]
}

# ----------------------------------------------------
# 2. Metric Calculations
# ----------------------------------------------------

def calculate_streaks(trade_pnls: List[float]) -> Tuple[int, int]:
    max_win_streak = 0
    max_loss_streak = 0
    current_win_streak = 0
    current_loss_streak = 0
    for pnl in trade_pnls:
        if pnl > 0:
            current_win_streak += 1
            current_loss_streak = 0
            max_win_streak = max(max_win_streak, current_win_streak)
        elif pnl < 0:
            current_loss_streak += 1
            current_win_streak = 0
            max_loss_streak = max(max_loss_streak, current_loss_streak)
    return max_win_streak, max_loss_streak

def calculate_recovery_time(equity_curve: np.ndarray) -> int:
    if len(equity_curve) == 0:
        return 0
    peak = equity_curve[0]
    drawdown_duration = 0
    max_drawdown_duration = 0
    for val in equity_curve:
        if val >= peak:
            peak = val
            if drawdown_duration > max_drawdown_duration:
                max_drawdown_duration = drawdown_duration
            drawdown_duration = 0
        else:
            drawdown_duration += 1
    if drawdown_duration > max_drawdown_duration:
        max_drawdown_duration = drawdown_duration
    return max_drawdown_duration

def calculate_smoothness(equity_curve: np.ndarray) -> float:
    if len(equity_curve) < 3:
        return 1.0
    x = np.arange(len(equity_curve))
    y = equity_curve
    try:
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        if ss_tot == 0:
            return 0.0
        r_squared = 1.0 - (ss_res / ss_tot)
        return float(r_squared)
    except Exception:
        return 0.0

def compute_detailed_metrics(daily_summaries: List[Dict[str, Any]], all_trades: List[Any], initial_capital: float) -> Dict[str, Any]:
    if not daily_summaries:
        return {"cagr": -100.0, "max_drawdown_pct": 100.0, "sharpe_ratio": -99.0, "net_profit": -9999.0, "trade_count": 0}

    df_daily = pd.DataFrame(daily_summaries)
    df_daily['Date'] = pd.to_datetime(df_daily['Date'])
    df_daily.set_index('Date', inplace=True)
    df_daily.sort_index(inplace=True)
    
    daily_pnl = df_daily['Portfolio PnL'].astype(float)
    trade_pnls = [t.pnl for t in all_trades]
    trade_count = len(trade_pnls)
    
    # Default outputs if no trades executed
    if trade_count == 0:
        return {"cagr": -100.0, "max_drawdown_pct": 100.0, "sharpe_ratio": -99.0, "net_profit": 0.0, "trade_count": 0}
        
    winners = [p for p in trade_pnls if p > 0]
    losers = [p for p in trade_pnls if p < 0]
    win_rate = len(winners) / trade_count * 100.0
    
    gross_profit = sum(winners)
    gross_loss = sum(abs(p) for p in losers)
    net_profit = sum(trade_pnls)
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
    expectancy = net_profit / trade_count
    
    avg_winner = np.mean(winners) if winners else 0.0
    avg_loser = np.mean(losers) if losers else 0.0
    largest_winner = max(trade_pnls) if trade_pnls else 0.0
    largest_loser = min(trade_pnls) if trade_pnls else 0.0
    
    holding_times = [getattr(t, "holding_time", 0) for t in all_trades]
    avg_holding_time = np.mean(holding_times) if holding_times else 0.0
    
    win_streak, loss_streak = calculate_streaks(trade_pnls)
    
    # Equity curve and drawdown
    equity_curve = initial_capital + daily_pnl.cumsum()
    peaks = equity_curve.cummax()
    drawdowns = peaks - equity_curve
    max_dd_pts = drawdowns.max()
    max_dd_pct = (drawdowns / peaks).max() * 100.0
    
    # CAGR
    start_date = df_daily.index.min()
    end_date = df_daily.index.max()
    days = max((end_date - start_date).days, 1)
    years = max(days / 365.25, 0.01)
    ending_capital = max(equity_curve.iloc[-1], 1.0)
    cagr = ((ending_capital / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    
    # Sharpe & Sortino
    daily_returns = daily_pnl / initial_capital
    avg_return = daily_returns.mean()
    vol = daily_returns.std()
    sharpe = (avg_return / vol * np.sqrt(252)) if vol > 0 else 0.0
    
    downside_returns = daily_returns[daily_returns < 0]
    downside_vol = downside_returns.std()
    sortino = (avg_return / downside_vol * np.sqrt(252)) if downside_vol > 0 else 0.0
    
    calmar = cagr / max_dd_pct if max_dd_pct > 0 else 0.0
    recovery_factor = net_profit / max_dd_pts if max_dd_pts > 0 else 0.0
    ulcer_index = np.sqrt(np.mean((drawdowns / peaks * 100.0) ** 2))
    recovery_time = calculate_recovery_time(equity_curve.values)
    smoothness = calculate_smoothness(equity_curve.values)
    return_dd = net_profit / max_dd_pts if max_dd_pts > 0 else 0.0
    
    try:
        monthly_pnl = daily_pnl.resample('ME').sum()
        yearly_pnl = daily_pnl.resample('YE').sum()
    except ValueError:
        monthly_pnl = daily_pnl.resample('M').sum()
        yearly_pnl = daily_pnl.resample('Y').sum()
    
    return {
        "net_profit": round(net_profit, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "max_drawdown_points": round(max_dd_pts, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "cagr": round(cagr, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy": round(expectancy, 2),
        "win_rate": round(win_rate, 2),
        "trade_count": trade_count,
        "avg_winner": round(avg_winner, 2),
        "avg_loser": round(avg_loser, 2),
        "largest_winner": round(largest_winner, 2),
        "largest_loser": round(largest_loser, 2),
        "avg_holding_time_mins": round(avg_holding_time, 2),
        "win_streak": win_streak,
        "loss_streak": loss_streak,
        "ulcer_index": round(ulcer_index, 2),
        "recovery_factor": round(recovery_factor, 2),
        "recovery_time_days": recovery_time,
        "smoothness_r2": round(smoothness, 2),
        "return_dd_ratio": round(return_dd, 2),
        "equity_curve": equity_curve.tolist(),
        "dates": [d.strftime("%Y-%m-%d") for d in df_daily.index],
        "monthly_returns": {m.strftime("%Y-%m"): round(val / initial_capital * 100.0, 2) for m, val in monthly_pnl.items()},
        "yearly_returns": {y.strftime("%Y"): round(val / initial_capital * 100.0, 2) for y, val in yearly_pnl.items()}
    }

# ----------------------------------------------------
# 3. Strategy Config Builder & Evaluator
# ----------------------------------------------------

def build_strategy_config(params: Dict[str, Any], date_list: List[datetime.date], multiplier: float) -> StrategyConfig:
    policy_map = {
        "Closest Premium": "LOWER_STRIKE",
        "Lower Strike": "LOWER_STRIKE",
        "Higher Strike": "HIGHER_STRIKE",
        "Nearest ATM": "NEAREST_ATM",
        "Far OTM": "FARTHEST_OTM"
    }
    strike_policy = policy_map.get(params["strike_selection"], "LOWER_STRIKE")
    
    price_map = {
        "Open": "OPEN", "High": "HIGH", "Low": "LOW", "Close": "CLOSE",
        "OHLC Average": "OHLC AVERAGE", "Typical Price": "TYPICAL PRICE", "Weighted Price": "WEIGHTED PRICE"
    }
    price_source = price_map.get(params["execution_price"], "CLOSE")
    
    close_map = {
        "Force Close": "FORCE_CLOSE", "Hold Position": "HOLD_POSITION",
        "Roll Position": "ROLL_TO_NEXT_SESSION", "BTST": "BTST", "Positional": "POSITIONAL"
    }
    session_close = close_map.get(params["session_close"], "FORCE_CLOSE")
    
    portfolio_sl_val = None
    if params["portfolio_sl"] != "OFF":
        val = float(params["portfolio_sl"].replace("₹", ""))
        portfolio_sl_val = val / multiplier
        
    portfolio_target_val = None
    if params["portfolio_target"] != "OFF":
        val = float(params["portfolio_target"].replace("₹", ""))
        portfolio_target_val = val / multiplier

    main_reentry_type = "IMMEDIATE" if params["main_reentry_type"] == "RE ASAP" else "PREMIUM_DIFFERENCE"
    main_reentry_lim = int(params["main_reentry_limit"]) if params["main_reentry_type"] != "OFF" else 0
    
    lazy_reentry_type = "IMMEDIATE" if params["lazy_reentry_type"] == "RE ASAP" else "PREMIUM_DIFFERENCE"
    lazy_reentry_lim = int(params["lazy_reentry_limit"]) if params["lazy_reentry_type"] != "OFF" else 0

    legs = [
        # Leg 1: Sell CE
        LegConfig(
            leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1,
            target_premium=float(params["main_premium"]),
            stop_loss_value=float(params["main_sl"]), stop_loss_type="POINTS",
            target_profit_value=float(params["main_target"]), target_profit_type="PERCENT",
            reentry_limit=main_reentry_lim, reentry_type=main_reentry_type,
            reentry_momentum_pts=float(params["main_momentum"]), strike_selection_policy=strike_policy
        ),
        # Leg 2: Sell PE
        LegConfig(
            leg_id=2, position_type=PositionType.SELL, option_type=OptionType.PE, lots=1,
            target_premium=float(params["main_premium"]),
            stop_loss_value=float(params["main_sl"]), stop_loss_type="POINTS",
            target_profit_value=float(params["main_target"]), target_profit_type="PERCENT",
            reentry_limit=main_reentry_lim, reentry_type=main_reentry_type,
            reentry_momentum_pts=float(params["main_momentum"]), strike_selection_policy=strike_policy
        ),
        # Leg 3: Lazy Sell PE (triggered by Leg 1 SL exit)
        LegConfig(
            leg_id=3, position_type=PositionType.SELL, option_type=OptionType.PE, lots=1,
            target_premium=float(params["lazy_premium"]), lazy_trigger_leg_id=1,
            stop_loss_value=float(params["lazy_sl"]), stop_loss_type="POINTS",
            target_profit_value=float(params["lazy_target"]), target_profit_type="POINTS",
            reentry_limit=lazy_reentry_lim, reentry_type=lazy_reentry_type,
            reentry_momentum_pts=float(params["lazy_momentum"]), strike_selection_policy=strike_policy
        ),
        # Leg 4: Lazy Sell CE (triggered by Leg 2 SL exit)
        LegConfig(
            leg_id=4, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1,
            target_premium=float(params["lazy_premium"]), lazy_trigger_leg_id=2,
            stop_loss_value=float(params["lazy_sl"]), stop_loss_type="POINTS",
            target_profit_value=float(params["lazy_target"]), target_profit_type="POINTS",
            reentry_limit=lazy_reentry_lim, reentry_type=lazy_reentry_type,
            reentry_momentum_pts=float(params["lazy_momentum"]), strike_selection_policy=strike_policy
        )
    ]

    return StrategyConfig(
        symbol="NIFTY",
        entry_time="09:25:00",
        exit_time="15:25:00",
        no_new_reentry_after="14:30:00",
        options_data_root=r"f:\Exit time option\Algotest 0DTElogic and data\Option data",
        spot_data_path=r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv",
        dte=0,
        legs=legs,
        strike_selection_policy=strike_policy,
        session_close_policy=session_close,
        execution_price_source=price_source,
        portfolio_target_value=portfolio_target_val,
        portfolio_target_type="POINTS",
        portfolio_sl_value=portfolio_sl_val,
        portfolio_sl_type="POINTS",
        portfolio_lock_min_pnl=float(params["profit_trigger"]),
        portfolio_lock_profit=float(params["lock_profit"])
    )

def evaluate_strategy(params: Dict[str, Any], date_list: List[datetime.date], initial_capital: float, multiplier: float) -> Dict[str, Any]:
    try:
        config = build_strategy_config(params, date_list, multiplier)
        engine_inst = ExecutionEngine(config)
        
        daily_summaries = []
        all_trades = []
        
        for run_date in date_list:
            try:
                day_result = engine_inst.execute_day(run_date, silent=True)
                if day_result["status"] in ["COMPLETED", "INITIALIZED"]:
                    daily_summaries.append({
                        "Date": run_date.strftime("%Y-%m-%d"),
                        "Status": day_result["status"],
                        "Portfolio PnL": day_result["portfolio_pnl"],
                        "Trades Count": len(day_result["trades"])
                    })
                    all_trades.extend(day_result["trades"])
            except Exception as e:
                pass
                
        metrics = compute_detailed_metrics(daily_summaries, all_trades, initial_capital)
        return metrics
    except Exception as e:
        return {"cagr": -100.0, "max_drawdown_pct": 100.0, "sharpe_ratio": -99.0, "net_profit": -9999.0, "trade_count": 0}

# ----------------------------------------------------
# 4. Sorting & Acceptance Utilities
# ----------------------------------------------------

def make_sorting_key(metrics: Dict[str, Any]) -> Tuple[float, ...]:
    cagr = metrics.get("cagr", -100.0)
    profit = metrics.get("net_profit", -9999.0)
    ret_dd = metrics.get("return_dd_ratio", 0.0)
    pf = metrics.get("profit_factor", 0.0)
    if isinstance(pf, str):
        pf = 999.0
    sharpe = metrics.get("sharpe_ratio", -99.0)
    sortino = metrics.get("sortino_ratio", -99.0)
    calmar = metrics.get("calmar_ratio", 0.0)
    expectancy = metrics.get("expectancy", -99.0)
    win_rate = metrics.get("win_rate", 0.0)
    
    vol = -float(metrics.get("max_drawdown_points", 9999.0))
    rec_time = -float(metrics.get("recovery_time_days", 9999.0))
    smoothness = metrics.get("smoothness_r2", -1.0)
    
    # Minimize target key values by negating metric parameters
    return (
        -cagr, -profit, -ret_dd, -pf, -sharpe, -sortino, -calmar, -expectancy, -win_rate, -vol, -rec_time, -smoothness
    )

def passes_acceptance_criteria(metrics: Dict[str, Any]) -> Tuple[bool, str]:
    max_dd_pct = abs(metrics.get("max_drawdown_pct", 100.0))
    trade_count = metrics.get("trade_count", 0)
    pf = metrics.get("profit_factor", 0.0)
    if isinstance(pf, str):
        pf = 999.0
    sharpe = metrics.get("sharpe_ratio", -99.0)
    expectancy = metrics.get("expectancy", -99.0)
    cagr = metrics.get("cagr", -100.0)
    
    if max_dd_pct > 4.0:
        return False, f"Max DD {max_dd_pct:.2f}% > 4.0%"
    if trade_count < 250:
        return False, f"Trade Count {trade_count} < 250"
    if pf < 1.30:
        return False, f"Profit Factor {pf:.2f} < 1.30"
    if sharpe < 1.50:
        return False, f"Sharpe Ratio {sharpe:.2f} < 1.50"
    if expectancy <= 0:
        return False, f"Expectancy {expectancy:.2f} <= 0"
    if cagr <= 0:
        return False, f"Negative CAGR {cagr:.2f}%"
        
    return True, "Passed"

# ----------------------------------------------------
# 5. Helper functions for Hierarchical Stages
# ----------------------------------------------------

def get_category_neighbours(val: Any, choices: List[Any], n: int = 1) -> List[Any]:
    try:
        idx = choices.index(val)
        start = max(0, idx - n)
        end = min(len(choices), idx + n + 1)
        return choices[start:end]
    except ValueError:
        return [val]

def get_local_search_space(params: Dict[str, Any]) -> Dict[str, List[Any]]:
    space = {}
    
    space["main_premium"] = get_category_neighbours(params["main_premium"], STAGE_1_SPACE["main_premium"], n=2)
    space["main_sl"] = get_category_neighbours(params["main_sl"], STAGE_1_SPACE["main_sl"], n=2)
    space["main_target"] = get_category_neighbours(params["main_target"], STAGE_1_SPACE["main_target"], n=2)
    space["main_momentum"] = get_category_neighbours(params["main_momentum"], STAGE_1_SPACE["main_momentum"], n=2)
    space["main_reentry_type"] = [params["main_reentry_type"]]
    space["main_reentry_limit"] = get_category_neighbours(params["main_reentry_limit"], STAGE_1_SPACE["main_reentry_limit"], n=1)
    
    space["lazy_premium"] = get_category_neighbours(params["lazy_premium"], STAGE_2_SPACE["lazy_premium"], n=2)
    space["lazy_sl"] = get_category_neighbours(params["lazy_sl"], STAGE_2_SPACE["lazy_sl"], n=2)
    space["lazy_target"] = get_category_neighbours(params["lazy_target"], STAGE_2_SPACE["lazy_target"], n=2)
    space["lazy_momentum"] = get_category_neighbours(params["lazy_momentum"], STAGE_2_SPACE["lazy_momentum"], n=2)
    space["lazy_reentry_type"] = [params["lazy_reentry_type"]]
    space["lazy_reentry_limit"] = get_category_neighbours(params["lazy_reentry_limit"], STAGE_2_SPACE["lazy_reentry_limit"], n=1)
    
    space["portfolio_sl"] = get_category_neighbours(params["portfolio_sl"], STAGE_3_SPACE["portfolio_sl"], n=1)
    space["portfolio_target"] = get_category_neighbours(params["portfolio_target"], STAGE_3_SPACE["portfolio_target"], n=1)
    space["strike_selection"] = get_category_neighbours(params["strike_selection"], STAGE_3_SPACE["strike_selection"], n=1)
    space["execution_price"] = get_category_neighbours(params["execution_price"], STAGE_3_SPACE["execution_price"], n=1)
    space["session_close"] = get_category_neighbours(params["session_close"], STAGE_3_SPACE["session_close"], n=1)
    
    space["profit_trigger"] = get_category_neighbours(params["profit_trigger"], STAGE_4_SPACE["profit_trigger"], n=2)
    space["lock_profit"] = get_category_neighbours(params["lock_profit"], STAGE_4_SPACE["lock_profit"], n=2)
    
    return space

def reconstruct_trial_params(trial_params: Dict[str, Any], stage: int, stage_best_params: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    params = DEFAULT_PARAMS.copy()
    
    if stage == 1:
        for k, v in trial_params.items():
            params[k] = v
        if params["main_reentry_type"] == "OFF":
            params["main_reentry_limit"] = 0
            
    elif stage == 2:
        for k, v in stage_best_params.get(1, {}).items():
            if k in STAGE_1_SPACE:
                params[k] = v
        for k, v in trial_params.items():
            params[k] = v
        if params["lazy_reentry_type"] == "OFF":
            params["lazy_reentry_limit"] = 0
            
    elif stage == 3:
        for k, v in stage_best_params.get(1, {}).items():
            if k in STAGE_1_SPACE:
                params[k] = v
        for k, v in stage_best_params.get(2, {}).items():
            if k in STAGE_2_SPACE:
                params[k] = v
        for k, v in trial_params.items():
            params[k] = v
            
    elif stage == 4:
        for k, v in stage_best_params.get(1, {}).items():
            if k in STAGE_1_SPACE:
                params[k] = v
        for k, v in stage_best_params.get(2, {}).items():
            if k in STAGE_2_SPACE:
                params[k] = v
        for k, v in stage_best_params.get(3, {}).items():
            if k in STAGE_3_SPACE:
                params[k] = v
        for k, v in trial_params.items():
            params[k] = v
        if params["lock_profit"] >= params["profit_trigger"]:
            valid_locks = [x for x in STAGE_4_SPACE["lock_profit"] if x < params["profit_trigger"]]
            params["lock_profit"] = max(valid_locks) if valid_locks else 1
            
    elif stage == 5:
        for k, v in trial_params.items():
            params[k] = v
        if params["lock_profit"] >= params["profit_trigger"]:
            valid_locks = [x for x in [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100] if x < params["profit_trigger"]]
            params["lock_profit"] = max(valid_locks) if valid_locks else 1
            
    return params

def suggest_params_stage(trial: optuna.Trial, stage: int, frozen_params: Dict[str, Any], search_engine: str = None) -> Dict[str, Any]:
    params = frozen_params.copy()
    
    if stage == 1:
        params["main_premium"] = trial.suggest_categorical("main_premium", STAGE_1_SPACE["main_premium"])
        params["main_sl"] = trial.suggest_categorical("main_sl", STAGE_1_SPACE["main_sl"])
        params["main_target"] = trial.suggest_categorical("main_target", STAGE_1_SPACE["main_target"])
        params["main_momentum"] = trial.suggest_categorical("main_momentum", STAGE_1_SPACE["main_momentum"])
        params["main_reentry_type"] = trial.suggest_categorical("main_reentry_type", STAGE_1_SPACE["main_reentry_type"])
        if search_engine == "grid":
            params["main_reentry_limit"] = trial.suggest_categorical("main_reentry_limit", STAGE_1_SPACE["main_reentry_limit"])
        else:
            if params["main_reentry_type"] != "OFF":
                params["main_reentry_limit"] = trial.suggest_categorical("main_reentry_limit", [1, 2, 3, 4, 5])
            else:
                params["main_reentry_limit"] = 0
                
    elif stage == 2:
        params["lazy_premium"] = trial.suggest_categorical("lazy_premium", STAGE_2_SPACE["lazy_premium"])
        params["lazy_sl"] = trial.suggest_categorical("lazy_sl", STAGE_2_SPACE["lazy_sl"])
        params["lazy_target"] = trial.suggest_categorical("lazy_target", STAGE_2_SPACE["lazy_target"])
        params["lazy_momentum"] = trial.suggest_categorical("lazy_momentum", STAGE_2_SPACE["lazy_momentum"])
        params["lazy_reentry_type"] = trial.suggest_categorical("lazy_reentry_type", STAGE_2_SPACE["lazy_reentry_type"])
        if search_engine == "grid":
            params["lazy_reentry_limit"] = trial.suggest_categorical("lazy_reentry_limit", STAGE_2_SPACE["lazy_reentry_limit"])
        else:
            if params["lazy_reentry_type"] != "OFF":
                params["lazy_reentry_limit"] = trial.suggest_categorical("lazy_reentry_limit", [1, 2, 3, 4])
            else:
                params["lazy_reentry_limit"] = 0
                
    elif stage == 3:
        params["portfolio_sl"] = trial.suggest_categorical("portfolio_sl", STAGE_3_SPACE["portfolio_sl"])
        params["portfolio_target"] = trial.suggest_categorical("portfolio_target", STAGE_3_SPACE["portfolio_target"])
        params["strike_selection"] = trial.suggest_categorical("strike_selection", STAGE_3_SPACE["strike_selection"])
        params["execution_price"] = trial.suggest_categorical("execution_price", STAGE_3_SPACE["execution_price"])
        params["session_close"] = trial.suggest_categorical("session_close", STAGE_3_SPACE["session_close"])
        
    elif stage == 4:
        params["profit_trigger"] = trial.suggest_categorical("profit_trigger", STAGE_4_SPACE["profit_trigger"])
        params["lock_profit"] = trial.suggest_categorical("lock_profit", STAGE_4_SPACE["lock_profit"])
        
    return params

def get_best_stage_config(study: optuna.Study, stage: int, stage_best_params: Dict[int, Dict[str, Any]], train_dates: List[datetime.date], initial_cap: float, mult: float) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        raise ValueError(f"No completed trials found in Stage {stage} study.")
        
    evaluated = []
    for t in completed_trials:
        params = reconstruct_trial_params(t.params, stage, stage_best_params)
        metrics = evaluate_strategy(params, train_dates, initial_cap, mult)
        metrics["trial_id"] = f"S{stage}_{t.number}"
        metrics["params"] = params
        metrics["stage"] = stage
        
        passed, reason = passes_acceptance_criteria(metrics)
        metrics["passed_acceptance"] = passed
        metrics["rejection_reason"] = reason
        evaluated.append(metrics)
        
    sorted_eval = sorted(evaluated, key=make_sorting_key)
    best_config = sorted_eval[0]
    return best_config["params"], sorted_eval

def get_sampler(sampler_name: str, search_space: Dict[str, List[Any]] = None):
    sampler_name = sampler_name.lower().strip()
    if sampler_name in ["tpe", "optuna_tpe", "bayesian", "bayesian_optimization"]:
        return optuna.samplers.TPESampler(seed=42)
    elif sampler_name in ["random", "random_search"]:
        return optuna.samplers.RandomSampler(seed=42)
    elif sampler_name in ["genetic", "nsgaii", "nsga_ii"]:
        return optuna.samplers.NSGAIISampler(seed=42)
    elif sampler_name in ["grid", "grid_search"]:
        if search_space is None:
            raise ValueError("Grid search requires a search space specification.")
        return optuna.samplers.GridSampler(search_space)
    else:
        return optuna.samplers.TPESampler(seed=42)

# ----------------------------------------------------
# 6. Core Hierarchical Optimization Engine
# ----------------------------------------------------

def run_optimization(config_path: str, run_id_arg: str = None) -> None:
    # 1. Initialize Run ID
    if run_id_arg:
        run_id = run_id_arg
    else:
        run_id = f"opt_run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    print("="*60)
    print(f"STARTING HIERARCHICAL OPTIMIZATION ENGINE")
    print(f"Run ID: {run_id}")
    print("="*60)

    # 2. Load Configuration
    with open(config_path, "r", encoding="utf-8") as f:
        opt_cfg = yaml.safe_load(f)
        
    db_path = "output/optimization_results.db"
    initial_cap = float(opt_cfg.get("initial_capital", 2000.0))
    mult = float(opt_cfg.get("multiplier", 50.0))
    fast_mode = opt_cfg.get("fast_mode", True)
    search_engine = opt_cfg.get("search_engine", "optuna_tpe")
    n_trials = opt_cfg.get("n_trials", 100)
    n_jobs = opt_cfg.get("n_jobs", 1)

    # 3. Load Option & Expiry Dates
    print("Scanning available option weekly expiry dates...")
    symbol = "NIFTY"
    legs_cfg = [
        LegConfig(leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE, lots=1, target_premium=25.0)
    ]
    temp_config = StrategyConfig(symbol=symbol, legs=legs_cfg)
    
    import re
    rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
    all_dates = []
    for root, _, files in os.walk(temp_config.options_data_root):
        for file in files:
            m = rx.match(file)
            if m:
                try:
                    day = int(m.group(2))
                    month = int(m.group(3))
                    year = int(m.group(4))
                    if 2019 <= year <= 2026:
                        all_dates.append(datetime.date(year, month, day))
                except ValueError:
                    pass
    all_dates = sorted(list(set(all_dates)))
    from engine.expiry_engine import ExpiryEngine
    ee = ExpiryEngine()
    holidays = ee.holidays
    get_expiry = lambda d: holidays.get(d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()), d + datetime.timedelta(days=(3 if d <= datetime.date(2025, 9, 1) else 1) - d.weekday()))
    all_dates = [d for d in all_dates if d == get_expiry(d)]
    
    # Filter dates based on configuration date range
    ds = opt_cfg["date_split"]
    train_start = datetime.datetime.strptime(ds["train_start"], "%Y-%m-%d").date()
    train_end = datetime.datetime.strptime(ds["train_end"], "%Y-%m-%d").date()
    train_dates = [d for d in all_dates if train_start <= d <= train_end]
    
    print(f"Total dates loaded in range {train_start} to {train_end}: {len(train_dates)}")

    # Fast Mode: Subsample training dates
    opt_dates = list(train_dates)
    if fast_mode:
        opt_dates = train_dates[::3]
        print(f"Fast Mode active: Sub-sampled training dates to {len(opt_dates)} for optimizer search.")

    stage_best_params = {}
    all_stage_evaluations = []
    stage_studies = {}

    # Define stage names and spaces
    stage_spaces = {
        1: STAGE_1_SPACE,
        2: STAGE_2_SPACE,
        3: STAGE_3_SPACE,
        4: STAGE_4_SPACE
    }

    # Helper function to execute a stage
    def execute_stage(stage_num: int, stage_name: str, frozen_base: Dict[str, Any]):
        print(f"\n--- Starting Stage {stage_num}: {stage_name} ---")
        study_name = f"{run_id}_stage_{stage_num}"
        space = stage_spaces[stage_num]
        
        sampler = get_sampler(search_engine, space)
        study = optuna.create_study(
            study_name=study_name,
            storage=f"sqlite:///{db_path}?timeout=300",
            directions=["maximize", "minimize", "maximize"],
            sampler=sampler,
            load_if_exists=True
        )
        stage_studies[study_name] = study
        
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        trials_needed = n_trials - len(completed_trials)
        
        if trials_needed > 0:
            print(f"Study '{study_name}' has {len(completed_trials)} completed trials. Running remaining {trials_needed} trials...")
            
            def objective(trial: optuna.Trial) -> Tuple[float, float, float]:
                params = suggest_params_stage(trial, stage_num, frozen_base, search_engine)
                res = evaluate_strategy(params, opt_dates, initial_cap, mult)
                return res.get("cagr", -100.0), abs(res.get("max_drawdown_pct", 100.0)), res.get("sharpe_ratio", -99.0)
                
            study.optimize(objective, n_trials=trials_needed, n_jobs=n_jobs)
        else:
            print(f"Study '{study_name}' already completed. Loading results.")
            
        best_p, eval_list = get_best_stage_config(study, stage_num, stage_best_params, train_dates, initial_cap, mult)
        stage_best_params[stage_num] = best_p
        all_stage_evaluations.extend(eval_list)
        
        print(f"Stage {stage_num} Best Parameters found:")
        for k, v in best_p.items():
            if k in space:
                v_str = str(v).replace('₹', 'Rs. ')
                print(f"  {k}: {v_str}")
        return best_p

    # --- STAGE 1: Main Leg Optimization ---
    execute_stage(1, "Main Leg Optimization", DEFAULT_PARAMS)

    # --- STAGE 2: Lazy Leg Optimization ---
    s2_frozen = DEFAULT_PARAMS.copy()
    for k, v in stage_best_params[1].items():
        if k in STAGE_1_SPACE:
            s2_frozen[k] = v
    execute_stage(2, "Lazy Leg Optimization", s2_frozen)

    # --- STAGE 3: Portfolio Optimization ---
    s3_frozen = s2_frozen.copy()
    for k, v in stage_best_params[2].items():
        if k in STAGE_2_SPACE:
            s3_frozen[k] = v
    execute_stage(3, "Portfolio Optimization", s3_frozen)

    # --- STAGE 4: Trailing Lock Optimization ---
    s4_frozen = s3_frozen.copy()
    for k, v in stage_best_params[3].items():
        if k in STAGE_3_SPACE:
            s4_frozen[k] = v
    execute_stage(4, "Trailing Lock Optimization", s4_frozen)

    # --- STAGE 5: Local Fine Tuning ---
    print("\n--- Starting Stage 5: Local Fine Tuning ---")
    # Take top 20 strategies from Stage 4
    s4_evals = [e for e in all_stage_evaluations if e["stage"] == 4]
    sorted_s4 = sorted(s4_evals, key=make_sorting_key)
    top_20_base = sorted_s4[:20]
    
    stage_5_evals = []
    
    for idx, cand in enumerate(top_20_base):
        cand_params = cand["params"]
        local_space = get_local_search_space(cand_params)
        
        study_name = f"{run_id}_stage_5_candidate_{idx+1}"
        sampler = get_sampler(search_engine, local_space)
        study = optuna.create_study(
            study_name=study_name,
            storage=f"sqlite:///{db_path}?timeout=300",
            directions=["maximize", "minimize", "maximize"],
            sampler=sampler,
            load_if_exists=True
        )
        stage_studies[study_name] = study
        
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        trials_needed = 5 - len(completed_trials)  # Run 5 trials per candidate
        
        if trials_needed > 0:
            def objective_s5(trial: optuna.Trial) -> Tuple[float, float, float]:
                # Suggest parameters around local space neighbours
                params = {}
                for key, choices in local_space.items():
                    if len(choices) > 1:
                        params[key] = trial.suggest_categorical(key, choices)
                    else:
                        params[key] = choices[0]
                # Enforce trailing constraint
                if params["lock_profit"] >= params["profit_trigger"]:
                    valid_locks = [x for x in STAGE_4_SPACE["lock_profit"] if x < params["profit_trigger"]]
                    params["lock_profit"] = max(valid_locks) if valid_locks else 1
                
                res = evaluate_strategy(params, opt_dates, initial_cap, mult)
                return res.get("cagr", -100.0), abs(res.get("max_drawdown_pct", 100.0)), res.get("sharpe_ratio", -99.0)
                
            study.optimize(objective_s5, n_trials=trials_needed, n_jobs=n_jobs)
            
        # Re-evaluate all trials for this candidate
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE:
                params = t.params.copy()
                # Restore frozen keys
                for k, v in cand_params.items():
                    if k not in params:
                        params[k] = v
                # Enforce trailing constraint
                if params["lock_profit"] >= params["profit_trigger"]:
                    valid_locks = [x for x in STAGE_4_SPACE["lock_profit"] if x < params["profit_trigger"]]
                    params["lock_profit"] = max(valid_locks) if valid_locks else 1
                    
                metrics = evaluate_strategy(params, train_dates, initial_cap, mult)
                metrics["trial_id"] = f"S5_C{idx+1}_{t.number}"
                metrics["params"] = params
                metrics["stage"] = 5
                
                passed, reason = passes_acceptance_criteria(metrics)
                metrics["passed_acceptance"] = passed
                metrics["rejection_reason"] = reason
                stage_5_evals.append(metrics)
                
    all_stage_evaluations.extend(stage_5_evals)
    print(f"Stage 5 complete. Evaluated {len(stage_5_evals)} fine-tuning combinations.")

    # ----------------------------------------------------
    # 7. Post-Optimization Processing & Reports
    # ----------------------------------------------------
    print("\nProcessing final optimization report tables...")
    
    # Deduplicate evaluations based on parameter values
    seen_params = set()
    unique_evals = []
    for ev in all_stage_evaluations:
        # Convert parameter values to a sorted tuple for hashing
        param_tuple = tuple(sorted((k, str(v)) for k, v in ev["params"].items()))
        if param_tuple not in seen_params:
            seen_params.add(param_tuple)
            unique_evals.append(ev)
            
    # Sort all unique evaluated configurations
    unique_evals = sorted(unique_evals, key=make_sorting_key)
    
    top_100 = unique_evals[:100]
    top_20 = unique_evals[:20]
    best_strategy = top_20[0]

    # Calculate Gini Parameter Importance across Stage 1-4 Studies
    print("Calculating Parameter Sensitivity / Importance...")
    global_importance_cagr = {}
    global_importance_dd = {}
    
    for stage_num in range(1, 5):
        study_name = f"{run_id}_stage_{stage_num}"
        study = stage_studies.get(study_name)
        if study:
            try:
                imp_cagr = optuna.importance.get_param_importances(study, target=lambda t: t.values[0])
                global_importance_cagr.update(imp_cagr)
            except Exception:
                pass
            try:
                imp_dd = optuna.importance.get_param_importances(study, target=lambda t: t.values[1])
                global_importance_dd.update(imp_dd)
            except Exception:
                pass

    # Normalize importances so they sum to 1.0 globally
    total_cagr_imp = sum(global_importance_cagr.values())
    if total_cagr_imp > 0:
        global_importance_cagr = {k: v / total_cagr_imp for k, v in global_importance_cagr.items()}
    total_dd_imp = sum(global_importance_dd.values())
    if total_dd_imp > 0:
        global_importance_dd = {k: v / total_dd_imp for k, v in global_importance_dd.items()}

    # --- SQLite Database Storage ---
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        timestamp TEXT,
        search_engine TEXT,
        best_cagr REAL,
        best_max_dd REAL,
        best_sharpe REAL
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS top_strategies (
        run_id TEXT,
        rank_pos INTEGER,
        trial_id TEXT,
        stage INTEGER,
        cagr REAL,
        max_dd REAL,
        sharpe REAL,
        net_profit REAL,
        trade_count INTEGER,
        profit_factor REAL,
        win_rate REAL,
        params TEXT,
        PRIMARY KEY (run_id, rank_pos)
    )
    """)
    
    # Insert run overview metadata
    cursor.execute(
        "INSERT OR REPLACE INTO runs (run_id, timestamp, search_engine, best_cagr, best_max_dd, best_sharpe) VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, datetime.datetime.now().isoformat(), search_engine,
         best_strategy.get("cagr"), best_strategy.get("max_drawdown_pct"), best_strategy.get("sharpe_ratio"))
    )
    
    # Insert top 20
    for idx, strat in enumerate(top_20):
        cursor.execute(
            "INSERT OR REPLACE INTO top_strategies (run_id, rank_pos, trial_id, cagr, max_dd, sharpe, net_profit, trade_count, profit_factor, win_rate, params) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, idx + 1, strat["trial_id"], strat["cagr"], strat["max_drawdown_pct"],
             strat["sharpe_ratio"], strat["net_profit"], strat["trade_count"],
             strat["profit_factor"], strat["win_rate"], json.dumps(strat["params"]))
        )
        
    conn.commit()
    conn.close()

    # --- File Export (CSV, JSON, Excel, Dashboard) ---
    run_dir = f"output/{run_id}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Save CSV
    df_trials = pd.DataFrame([{
        "trial_id": r["trial_id"],
        "stage": r["stage"],
        "cagr": r["cagr"],
        "max_drawdown_pct": r["max_drawdown_pct"],
        "sharpe_ratio": r["sharpe_ratio"],
        "net_profit": r["net_profit"],
        "trade_count": r["trade_count"],
        "profit_factor": r["profit_factor"],
        "passed_acceptance": r["passed_acceptance"],
        **r["params"]
    } for r in unique_evals])
    df_trials.to_csv(f"{run_dir}/trials_metrics.csv", index=False)
    
    # Save JSON history
    with open(f"{run_dir}/history.json", "w", encoding="utf-8") as f_json:
        json.dump({
            "run_id": run_id,
            "best_params": best_strategy.get("params"),
            "importance_cagr": {k: float(v) for k, v in global_importance_cagr.items()},
            "importance_dd": {k: float(v) for k, v in global_importance_dd.items()}
        }, f_json, indent=4)

    # Generate Reports
    generate_excel_report(run_dir, top_100, top_20, global_importance_cagr, global_importance_dd, unique_evals)
    generate_html_dashboard(run_dir, top_20, global_importance_cagr, global_importance_dd, run_id, df_trials)

    print("="*60)
    print(f"HIERARCHICAL OPTIMIZATION COMPLETE FOR RUN: {run_id}")
    print(f"Best CAGR: {best_strategy['cagr']}% | Sharpe: {best_strategy['sharpe_ratio']} | Max DD: {best_strategy['max_drawdown_pct']}%")
    print(f"Results exported successfully to: {run_dir}")
    print("="*60)

# ----------------------------------------------------
# 8. Styled Excel Report Generator
# ----------------------------------------------------

def get_detailed_stats(strat: Dict[str, Any]):
    w_rate = strat.get("win_rate") or 0.0
    t_count = strat.get("trade_count") or 0
    w_trades = int(round(w_rate * t_count / 100.0))
    l_trades = int(t_count - w_trades)
    
    avg_w = strat.get("avg_winner") or 0.0
    avg_l = strat.get("avg_loser") or 0.0
    rr = round(abs(avg_w / avg_l) if avg_l != 0.0 else 0.0, 2)
    
    return w_trades, l_trades, rr

def generate_excel_report(run_dir: str, top_100: List[Dict[str, Any]], top_20: List[Dict[str, Any]],
                           importance_cagr: Dict[str, float], importance_dd: Dict[str, float],
                           all_trials: List[Dict[str, Any]] = None) -> None:
    xlsx_path = f"{run_dir}/optimization_report.xlsx"
    writer = pd.ExcelWriter(xlsx_path, engine="xlsxwriter")
    workbook = writer.book

    # Pre-define Excel cell format styles for institutionality
    title_format = workbook.add_format({
        'bold': True, 'font_size': 16, 'font_color': '#1F4E78', 'valign': 'vcenter'
    })
    subtitle_format = workbook.add_format({
        'font_size': 10, 'italic': True, 'font_color': '#595959', 'valign': 'vcenter'
    })
    header_format = workbook.add_format({
        'bold': True, 'text_wrap': True, 'valign': 'vcenter', 'align': 'center',
        'fg_color': '#1F4E78', 'font_color': 'white', 'border': 1
    })
    section_format = workbook.add_format({
        'bold': True, 'font_size': 12, 'font_color': '#1F4E78', 'fg_color': '#F2F4F7'
    })
    label_format = workbook.add_format({
        'bold': True, 'fg_color': '#EDF2F8', 'border': 1, 'align': 'left'
    })
    value_format = workbook.add_format({
        'align': 'left', 'border': 1
    })
    metric_name_format = workbook.add_format({
        'bold': True, 'align': 'left', 'border': 1, 'fg_color': '#F9FAFB'
    })
    
    pct_format = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'num_format': '0.0%'})
    float_format = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'num_format': '0.00'})
    int_format = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'num_format': '#,##0'})
    txt_format = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1})


    # 1. FRONT OVERVIEW DASHBOARD TAB
    dashboard_sheet = workbook.add_worksheet("Overview Dashboard")
    dashboard_sheet.write("A2", "INSTITUTIONAL STRATEGY OPTIMIZATION REPORT", title_format)
    dashboard_sheet.write("A3", f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Run ID: {os.path.basename(run_dir)}", subtitle_format)

    if top_20:
        best = top_20[0]
        dashboard_sheet.write("A5", "BEST CONFIGURATION PERFORMANCE (RANK 1)", section_format)
        
        w_trades, l_trades, rr = get_detailed_stats(best)
        
        kpis = [
            ("Trial ID", best["trial_id"], "txt"),
            ("Stage Optimized", f"Stage {best['stage']}", "txt"),
            ("In-Sample CAGR", best["cagr"] / 100.0, "pct"),
            ("In-Sample Max Drawdown", best["max_drawdown_pct"] / 100.0, "pct"),
            ("In-Sample Sharpe Ratio", best["sharpe_ratio"], "float"),
            ("Total Trades Executed", best["trade_count"], "int"),
            ("Winning Trades (Wins)", w_trades, "int"),
            ("Losing Trades (Losses)", l_trades, "int"),
            ("Win Rate (%)", best["win_rate"] / 100.0, "pct"),
            ("Profit Factor", best["profit_factor"], "float"),
            ("Expectancy (Points)", best.get("expectancy", 0.0), "float"),
            ("Average Winner (Points)", best.get("avg_winner", 0.0), "float"),
            ("Average Loser (Points)", best.get("avg_loser", 0.0), "float"),
            ("Risk-Reward Ratio", rr, "float"),
        ]
        
        row = 6
        for name, val, val_type in kpis:
            dashboard_sheet.write(row, 0, name, metric_name_format)
            if val_type == "pct":
                dashboard_sheet.write_number(row, 1, val, pct_format)
            elif val_type == "float":
                dashboard_sheet.write_number(row, 1, val, float_format)
            elif val_type == "int":
                dashboard_sheet.write_number(row, 1, int(val), int_format)
            else:
                dashboard_sheet.write(row, 1, str(val), txt_format)
            row += 1
            
        dashboard_sheet.write("D5", "OPTIMAL STRATEGY PARAMETERS", section_format)
        param_row = 6
        for k, v in best["params"].items():
            param_name_clean = k.replace("_", " ").title()
            dashboard_sheet.write(param_row, 3, param_name_clean, label_format)
            dashboard_sheet.write(param_row, 4, str(v), value_format)
            param_row += 1

    dashboard_sheet.set_column("A:A", 28)
    dashboard_sheet.set_column("B:B", 15)
    dashboard_sheet.set_column("C:C", 5)
    dashboard_sheet.set_column("D:D", 28)
    dashboard_sheet.set_column("E:E", 28)

    # 2. TOP 20 SUMMARY TAB
    summary_rows = []
    for idx, strat in enumerate(top_20):
        w_trades, l_trades, rr = get_detailed_stats(strat)
        summary_rows.append({
            "Rank": idx + 1,
            "Trial ID": strat["trial_id"],
            "Stage": strat["stage"],
            "IS CAGR": strat["cagr"] / 100.0,
            "IS Max DD": strat["max_drawdown_pct"] / 100.0,
            "IS Sharpe": strat["sharpe_ratio"],
            "Trade Count": strat["trade_count"],
            "Winning Trades": w_trades,
            "Losing Trades": l_trades,
            "Win Rate": strat["win_rate"] / 100.0,
            "Profit Factor": strat["profit_factor"],
            "Expectancy": strat.get("expectancy", 0.0),
            "Avg Winner": strat.get("avg_winner", 0.0),
            "Avg Loser": strat.get("avg_loser", 0.0),
            "Risk-Reward Ratio": rr,
            **strat["params"]
        })
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_excel(writer, sheet_name="Top 20 Summary", index=False)
    ws_sum = writer.sheets["Top 20 Summary"]
    ws_sum.set_row(0, 26, header_format)
    
    sum_formats = [
        int_format, txt_format, int_format, pct_format, pct_format, float_format,
        int_format, int_format, int_format, pct_format, float_format,
        float_format, float_format, float_format, float_format
    ]
    for r_idx in range(len(df_summary)):
        for c_idx in range(len(sum_formats)):
            val = df_summary.iloc[r_idx, c_idx]
            if isinstance(val, (int, float, np.integer, np.floating)):
                ws_sum.write_number(r_idx + 1, c_idx, float(val), sum_formats[c_idx])
            else:
                ws_sum.write(r_idx + 1, c_idx, str(val), txt_format)
        for c_idx in range(len(sum_formats), len(df_summary.columns)):
            ws_sum.write(r_idx + 1, c_idx, str(df_summary.iloc[r_idx, c_idx]), txt_format)

    # 3. TOP 100 CONFIGURATIONS TAB
    top_100_rows = []
    for idx, strat in enumerate(top_100):
        w_trades, l_trades, rr = get_detailed_stats(strat)
        top_100_rows.append({
            "Rank": idx + 1,
            "Trial ID": strat["trial_id"],
            "Stage": strat["stage"],
            "CAGR": strat["cagr"] / 100.0,
            "Max DD": strat["max_drawdown_pct"] / 100.0,
            "Sharpe": strat["sharpe_ratio"],
            "Trade Count": strat["trade_count"],
            "Winning Trades": w_trades,
            "Losing Trades": l_trades,
            "Win Rate": strat["win_rate"] / 100.0,
            "Profit Factor": strat["profit_factor"],
            "Expectancy": strat.get("expectancy", 0.0),
            "Avg Winner": strat.get("avg_winner", 0.0),
            "Avg Loser": strat.get("avg_loser", 0.0),
            "Risk-Reward Ratio": rr,
            **strat["params"]
        })
    df_top_100 = pd.DataFrame(top_100_rows)
    df_top_100.to_excel(writer, sheet_name="Top 100 Configurations", index=False)
    ws_top = writer.sheets["Top 100 Configurations"]
    ws_top.set_row(0, 26, header_format)
    
    top_formats = [
        int_format, txt_format, int_format, pct_format, pct_format, float_format,
        int_format, int_format, int_format, pct_format, float_format,
        float_format, float_format, float_format, float_format
    ]
    for r_idx in range(len(df_top_100)):
        for c_idx in range(len(top_formats)):
            val = df_top_100.iloc[r_idx, c_idx]
            if isinstance(val, (int, float, np.integer, np.floating)):
                ws_top.write_number(r_idx + 1, c_idx, float(val), top_formats[c_idx])
            else:
                ws_top.write(r_idx + 1, c_idx, str(val), txt_format)
        for c_idx in range(len(top_formats), len(df_top_100.columns)):
            ws_top.write(r_idx + 1, c_idx, str(df_top_100.iloc[r_idx, c_idx]), txt_format)

    # 4. ALL TRIALS DETAILED TAB
    if all_trials:
        all_trials_rows = []
        for strat in all_trials:
            w_trades, l_trades, rr = get_detailed_stats(strat)
            all_trials_rows.append({
                "Trial ID": strat["trial_id"],
                "Stage": strat["stage"],
                "CAGR": strat["cagr"] / 100.0,
                "Max DD": strat["max_drawdown_pct"] / 100.0,
                "Sharpe": strat["sharpe_ratio"],
                "Trade Count": strat["trade_count"],
                "Winning Trades": w_trades,
                "Losing Trades": l_trades,
                "Win Rate": strat["win_rate"] / 100.0,
                "Profit Factor": strat["profit_factor"],
                "Expectancy": strat.get("expectancy", 0.0),
                "Avg Winner": strat.get("avg_winner", 0.0),
                "Avg Loser": strat.get("avg_loser", 0.0),
                "Risk-Reward Ratio": rr,
                "Passed Acceptance": str(strat.get("passed_acceptance", False)),
                **strat["params"]
            })
        df_all_trials = pd.DataFrame(all_trials_rows)
        df_all_trials.to_excel(writer, sheet_name="All Trials Detailed", index=False)
        ws_all = writer.sheets["All Trials Detailed"]
        ws_all.set_row(0, 26, header_format)
        
        all_formats = [
            txt_format, int_format, pct_format, pct_format, float_format,
            int_format, int_format, int_format, pct_format, float_format,
            float_format, float_format, float_format, float_format, txt_format
        ]
        for r_idx in range(len(df_all_trials)):
            for c_idx in range(len(all_formats)):
                val = df_all_trials.iloc[r_idx, c_idx]
                if isinstance(val, (int, float, np.integer, np.floating)):
                    ws_all.write_number(r_idx + 1, c_idx, float(val), all_formats[c_idx])
                else:
                    ws_all.write(r_idx + 1, c_idx, str(val), txt_format)
            for c_idx in range(len(all_formats), len(df_all_trials.columns)):
                ws_all.write(r_idx + 1, c_idx, str(df_all_trials.iloc[r_idx, c_idx]), txt_format)

    # 5. SENSITIVITY & IMPORTANCE TAB
    df_importance = pd.DataFrame({
        "Parameter": list(importance_cagr.keys()),
        "Importance (CAGR)": list(importance_cagr.values()),
        "Importance (Drawdown)": [importance_dd.get(k, 0.0) for k in importance_cagr.keys()]
    })
    df_importance.to_excel(writer, sheet_name="Parameter Importance", index=False)
    ws_imp = writer.sheets["Parameter Importance"]
    ws_imp.set_row(0, 26, header_format)
    for r_idx in range(len(df_importance)):
        ws_imp.write(r_idx + 1, 0, str(df_importance.iloc[r_idx, 0]), txt_format)
        ws_imp.write_number(r_idx + 1, 1, float(df_importance.iloc[r_idx, 1]), float_format)
        ws_imp.write_number(r_idx + 1, 2, float(df_importance.iloc[r_idx, 2]), float_format)

    for sheet_name in writer.sheets:
        worksheet = writer.sheets[sheet_name]
        worksheet.autofit()
        
    writer.close()

# ----------------------------------------------------
# 9. Interactive HTML Dashboard Generator
# ----------------------------------------------------

def generate_html_dashboard(run_dir: str, top_20: List[Dict[str, Any]],
                             importance_cagr: Dict[str, float], importance_dd: Dict[str, float],
                             run_id: str, df_trials: pd.DataFrame) -> None:
    # 1. Pareto Frontier Plot
    fig_pareto = go.Figure()
    
    # Plot all trials, color-coded by Stage (1-5)
    for stage_num in sorted(df_trials["stage"].unique()):
        df_st = df_trials[df_trials["stage"] == stage_num]
        fig_pareto.add_trace(go.Scatter(
            x=df_st["max_drawdown_pct"],
            y=df_st["cagr"],
            mode="markers",
            marker=dict(size=7, opacity=0.7),
            name=f"Stage {stage_num} Trials"
        ))
        
    # Top 20 Candidates
    df_top20 = pd.DataFrame([{
        "max_drawdown_pct": s["max_drawdown_pct"], "cagr": s["cagr"], "trial_id": s["trial_id"]
    } for s in top_20])
    fig_pareto.add_trace(go.Scatter(
        x=df_top20["max_drawdown_pct"],
        y=df_top20["cagr"],
        mode="markers+text",
        text=[f"R{i+1}" for i in range(len(df_top20))],
        textposition="top center",
        marker=dict(color="#10B981", size=11, line=dict(color="white", width=1.5)),
        name="Top 20 Best"
    ))
    
    fig_pareto.update_layout(
        title="Pareto Frontier (CAGR vs Max Drawdown %)",
        xaxis_title="Max Drawdown (%)",
        yaxis_title="CAGR (%)",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    
    # 2. Cumulative Equity Curves
    fig_equity = go.Figure()
    for idx, strat in enumerate(top_20[:5]):
        fig_equity.add_trace(go.Scatter(
            x=strat["dates"],
            y=strat["equity_curve"],
            mode="lines",
            name=f"Rank {idx+1} ({strat['trial_id']})"
        ))
    fig_equity.update_layout(
        title="Equity Growth (Top 5 Strategies)",
        xaxis_title="Date",
        yaxis_title="Equity (Points)",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    
    # 3. Parameter Sensitivity chart
    fig_importance = go.Figure()
    params_sorted = sorted(importance_cagr.keys(), key=lambda x: importance_cagr[x], reverse=True)
    fig_importance.add_trace(go.Bar(
        x=params_sorted,
        y=[importance_cagr[p] for p in params_sorted],
        name="CAGR Importance",
        marker_color="#3B82F6"
    ))
    fig_importance.add_trace(go.Bar(
        x=params_sorted,
        y=[importance_dd.get(p, 0.0) for p in params_sorted],
        name="Drawdown Importance",
        marker_color="#EF4444"
    ))
    fig_importance.update_layout(
        title="Parameter Sensitivity & Feature Importance",
        xaxis_title="Parameter",
        yaxis_title="Normalized Importance",
        barmode="group",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    
    # Div HTML plots
    pareto_html = fig_pareto.to_html(full_html=False, include_plotlyjs='cdn')
    equity_html = fig_equity.to_html(full_html=False, include_plotlyjs=False)
    importance_html = fig_importance.to_html(full_html=False, include_plotlyjs=False)
    
    strategy_options_html = ""
    for idx, strat in enumerate(top_20):
        strategy_options_html += f'<option value="{idx}">Rank {idx+1} ({strat["trial_id"]} | CAGR: {strat["cagr"]}% | DD: {strat["max_drawdown_pct"]}% | Sharpe: {strat["sharpe_ratio"]})</option>\n'
        
    client_metadata = []
    for idx, strat in enumerate(top_20):
        w_trades, l_trades, rr = get_detailed_stats(strat)
        client_metadata.append({
            "rank": idx + 1,
            "trial_id": strat["trial_id"],
            "stage": strat["stage"],
            "cagr": strat["cagr"],
            "max_dd": strat["max_drawdown_pct"],
            "sharpe": strat["sharpe_ratio"],
            "profit": strat["net_profit"],
            "trades": strat["trade_count"],
            "win_trades": w_trades,
            "loss_trades": l_trades,
            "pf": strat["profit_factor"],
            "win_rate": strat["win_rate"],
            "expectancy": strat.get("expectancy", 0.0),
            "avg_winner": strat.get("avg_winner", 0.0),
            "avg_loser": strat.get("avg_loser", 0.0),
            "rr_ratio": rr,
            "recovery_days": strat.get("recovery_time_days", 0),
            "smoothness": strat.get("smoothness_r2", 0.0),
            "params": strat["params"]
        })
        
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Hierarchical Strategy Optimization Dashboard</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            .glass-card {{
                background: rgba(30, 41, 59, 0.6);
                backdrop-filter: blur(12px);
                border: 1px solid rgba(255, 255, 255, 0.08);
            }}
        </style>
    </head>
    <body class="bg-slate-950 text-white min-h-screen font-sans">
        <header class="border-b border-slate-800 p-6 bg-slate-900/60 sticky top-0 z-50 backdrop-blur-md">
            <div class="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                <div>
                    <h1 class="text-3xl font-extrabold tracking-tight bg-gradient-to-r from-cyan-400 via-teal-300 to-emerald-400 bg-clip-text text-transparent">
                        Hierarchical Options Strategy Optimizer
                    </h1>
                    <p class="text-slate-400 text-sm mt-1">Run ID: <span class="text-teal-400 font-mono">{run_id}</span> | Focus: Multi-Stage Strategy Refinement</p>
                </div>
                <div class="flex items-center gap-3">
                    <label for="strat-selector" class="text-sm font-semibold text-slate-300">Select Strategy:</label>
                    <select id="strat-selector" onchange="switchStrategy(this.value)" class="bg-slate-800 border border-slate-700 rounded-lg px-4 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500">
                        {strategy_options_html}
                    </select>
                </div>
            </div>
        </header>

        <main class="max-w-7xl mx-auto p-6 space-y-8">
            <!-- Summary Metric Grid -->
            <section class="grid grid-cols-2 lg:grid-cols-6 gap-4">
                <div class="glass-card p-5 rounded-2xl flex flex-col justify-between">
                    <span class="text-xs font-semibold text-slate-400 uppercase">CAGR</span>
                    <span id="metric-cagr" class="text-2xl font-bold text-emerald-400 mt-2">0.0%</span>
                </div>
                <div class="glass-card p-5 rounded-2xl flex flex-col justify-between">
                    <span class="text-xs font-semibold text-slate-400 uppercase">Max Drawdown</span>
                    <span id="metric-dd" class="text-2xl font-bold text-rose-400 mt-2">0.0%</span>
                </div>
                <div class="glass-card p-5 rounded-2xl flex flex-col justify-between">
                    <span class="text-xs font-semibold text-slate-400 uppercase">Sharpe Ratio</span>
                    <span id="metric-sharpe" class="text-2xl font-bold text-blue-400 mt-2">0.0</span>
                </div>
                <div class="glass-card p-5 rounded-2xl flex flex-col justify-between">
                    <span class="text-xs font-semibold text-slate-400 uppercase">Profit Factor</span>
                    <span id="metric-pf" class="text-2xl font-bold text-purple-400 mt-2">0.0</span>
                </div>
                <div class="glass-card p-5 rounded-2xl flex flex-col justify-between">
                    <span class="text-xs font-semibold text-slate-400 uppercase">Trades count</span>
                    <span id="metric-trades" class="text-2xl font-bold text-amber-400 mt-2">0</span>
                </div>
                <div class="glass-card p-5 rounded-2xl flex flex-col justify-between">
                    <span class="text-xs font-semibold text-slate-400 uppercase">Optimized Stage</span>
                    <span id="metric-stage" class="text-2xl font-bold text-teal-400 mt-2">Stage 0</span>
                </div>
            </section>

            <!-- Detailed Performance Metrics Block -->
            <section class="grid grid-cols-1 lg:grid-cols-4 gap-6">
                <!-- Detailed KPIs Table -->
                <div class="glass-card p-6 rounded-2xl lg:col-span-2 space-y-4">
                    <h3 class="text-lg font-bold text-slate-200 border-b border-slate-800 pb-3">Strategy Performance Breakdown</h3>
                    <div class="grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Net Profit (Points)</span>
                            <span id="detail-profit" class="font-semibold text-slate-200">0</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Win Rate</span>
                            <span id="detail-winrate" class="font-semibold text-slate-200">0.0%</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Wins / Losses</span>
                            <span id="detail-winloss" class="font-semibold text-slate-200">0 / 0</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Risk-Reward Ratio</span>
                            <span id="detail-rr" class="font-semibold text-slate-200">0.0</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Expectancy (Points)</span>
                            <span id="detail-expectancy" class="font-semibold text-slate-200">0.0</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Avg Winner / Loser</span>
                            <span id="detail-avgwl" class="font-semibold text-slate-200">0.0 / 0.0</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Recovery Time</span>
                            <span id="detail-recovery" class="font-semibold text-slate-200">0 days</span>
                        </div>
                        <div class="flex justify-between border-b border-slate-800/50 py-1">
                            <span class="text-slate-400">Curve Smoothness (R²)</span>
                            <span id="detail-smoothness" class="font-semibold text-slate-200">0.0</span>
                        </div>
                    </div>
                </div>
                
                <!-- Selected Strategy Parameters -->
                <div class="glass-card p-6 rounded-2xl lg:col-span-2 space-y-4">
                    <h3 class="text-lg font-bold text-slate-200 border-b border-slate-800 pb-3">Optimal Parameters</h3>
                    <div class="grid grid-cols-2 gap-x-6 gap-y-2 text-sm font-mono" id="params-container">
                        <!-- Populated dynamically -->
                    </div>
                </div>
            </section>

            <!-- Charting Section -->
            <section class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div class="glass-card p-6 rounded-2xl">
                    {equity_html}
                </div>
                <div class="glass-card p-6 rounded-2xl">
                    {pareto_html}
                </div>
            </section>

            <!-- Sensitivity Chart -->
            <section class="glass-card p-6 rounded-2xl">
                {importance_html}
            </section>

            <!-- Complete Trial Distribution table -->
            <section class="glass-card p-6 rounded-2xl">
                <h3 class="text-lg font-bold text-slate-200 mb-4">Top 20 Hierarchical Candidate Comparison</h3>
                <div class="overflow-x-auto">
                    <table class="w-full text-left text-sm text-slate-300">
                        <thead class="bg-slate-900 text-slate-400 uppercase text-xs">
                            <tr>
                                <th class="p-3">Rank</th>
                                <th class="p-3">Trial ID</th>
                                <th class="p-3">Stage</th>
                                <th class="p-3">IS CAGR (%)</th>
                                <th class="p-3">IS Max DD (%)</th>
                                <th class="p-3">IS Sharpe</th>
                                <th class="p-3">Profit Factor</th>
                                <th class="p-3">Win Rate (%)</th>
                                <th class="p-3">Trade Count</th>
                                <th class="p-3">Smoothness (R²)</th>
                            </tr>
                        </thead>
                        <tbody class="divide-y divide-slate-800" id="ranking-table-body">
                            <!-- Populated dynamically -->
                        </tbody>
                    </table>
                </div>
            </section>
        </main>

        <script>
            const strats = {json.dumps(client_metadata)};
            
            function switchStrategy(val) {{
                const idx = parseInt(val);
                const strat = strats[idx];
                
                // Update text metrics
                document.getElementById("metric-cagr").innerText = strat.cagr.toFixed(2) + "%";
                document.getElementById("metric-dd").innerText = strat.max_dd.toFixed(2) + "%";
                document.getElementById("metric-sharpe").innerText = strat.sharpe.toFixed(2);
                document.getElementById("metric-pf").innerText = strat.pf.toFixed(2);
                document.getElementById("metric-trades").innerText = strat.trades;
                document.getElementById("metric-stage").innerText = "Stage " + strat.stage;
                
                // Update detail table
                document.getElementById("detail-profit").innerText = strat.profit.toFixed(2);
                document.getElementById("detail-winrate").innerText = strat.win_rate.toFixed(2) + "%";
                document.getElementById("detail-winloss").innerText = strat.win_trades + " / " + strat.loss_trades;
                document.getElementById("detail-rr").innerText = strat.rr_ratio.toFixed(2);
                document.getElementById("detail-expectancy").innerText = strat.expectancy.toFixed(2);
                document.getElementById("detail-avgwl").innerText = strat.avg_winner.toFixed(2) + " / " + strat.avg_loser.toFixed(2);
                document.getElementById("detail-recovery").innerText = strat.recovery_days + " days";
                document.getElementById("detail-smoothness").innerText = strat.smoothness.toFixed(2);
                
                // Update params
                const container = document.getElementById("params-container");
                container.innerHTML = "";
                for (const [k, v] of Object.entries(strat.params)) {{
                    const label = k.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
                    container.innerHTML += `
                        <div class="flex justify-between py-1 border-b border-slate-800/50">
                            <span class="text-slate-400 font-sans text-xs">${{label}}</span>
                            <span class="text-teal-400 font-bold font-mono text-xs">${{v}}</span>
                        </div>
                    `;
                }}
            }}

            function populateTable() {{
                const tbody = document.getElementById("ranking-table-body");
                tbody.innerHTML = "";
                strats.forEach((strat, idx) => {{
                    tbody.innerHTML += `
                        <tr class="hover:bg-slate-900/60 cursor-pointer" onclick="document.getElementById('strat-selector').value = '${{idx}}'; switchStrategy('${{idx}}');">
                            <td class="p-3 font-bold text-teal-400">${{strat.rank}}</td>
                            <td class="p-3 font-mono">${{strat.trial_id}}</td>
                            <td class="p-3">Stage ${{strat.stage}}</td>
                            <td class="p-3 font-semibold text-slate-100">${{strat.cagr.toFixed(2)}}%</td>
                            <td class="p-3 text-rose-400">${{strat.max_dd.toFixed(2)}}%</td>
                            <td class="p-3">${{strat.sharpe.toFixed(2)}}</td>
                            <td class="p-3">${{strat.pf.toFixed(2)}}</td>
                            <td class="p-3">${{strat.win_rate.toFixed(2)}}%</td>
                            <td class="p-3 font-mono">${{strat.trades}}</td>
                            <td class="p-3">${{strat.smoothness.toFixed(2)}}</td>
                        </tr>
                    `;
                }});
            }}

            // Initial setup
            switchStrategy("0");
            populateTable();
        </script>
    </body>
    </html>
    """
    
    with open(f"{run_dir}/dashboard.html", "w", encoding="utf-8") as f_dash:
        f_dash.write(html_content)

# ----------------------------------------------------
# 10. Command Line Interface
# ----------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hierarchical Strategy Optimization Engine")
    parser.add_argument(
        "--config",
        type=str,
        default="optimizer_config.yaml",
        help="Path to the YAML optimizer config file"
    )
    parser.add_argument(
        "--study-name",
        type=str,
        default=None,
        help="Specific run ID to resume or run in distributed mode"
    )
    args = parser.parse_args()
    
    # Run hierarchical optimization
    run_optimization(args.config, args.study_name)
