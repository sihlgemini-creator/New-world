"""
strategy_engine.py
========================================================================================
Core Rotational Strategy Engine (Rank 37615 Exact Architecture).
- Evaluates SuperTrends on 4-Hour closed candles:
  * NIFTYBEES: SuperTrend (Period 12, Multiplier 2.2)
  * GOLDBEES : SuperTrend (Period 40, Multiplier 2.0)
- Rotational Priority:
  * Priority 1: NIFTYBEES Green -> Buy NIFTYBEES
  * Priority 2: NIFTY Red & GOLD Green -> Buy GOLDBEES
  * Both Red -> CASH (100% Protection)
- Risk Management:
  * NIFTY Take Profit: 8.0%
  * GOLD Take Profit : 12.0%
  * Trailing Stop Loss: 8.0% Act / 4.0% Trail
========================================================================================
"""

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

from config import (
    STATE_FILE_PATH,
    NIFTY_ST_PERIOD, NIFTY_ST_MULTIPLIER,
    GOLD_ST_PERIOD, GOLD_ST_MULTIPLIER,
    NIFTY_TAKE_PROFIT, GOLD_TAKE_PROFIT,
    INITIAL_STOP_LOSS, TSL_ACTIVATION, TSL_TRAIL_DROP,
    TOTAL_CAPITAL, FRICTION_PCT
)

def calc_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int, multiplier: float) -> np.ndarray:
    n = len(c)
    if n < period:
        return np.ones(n, dtype=np.int32)
        
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
        
    atr = np.zeros(n, dtype=np.float64)
    atr[period-1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
        
    hl2 = (h + l) / 2.0
    ub = hl2 + multiplier * atr
    lb = hl2 - multiplier * atr
    
    f_ub = np.zeros(n, dtype=np.float64)
    f_lb = np.zeros(n, dtype=np.float64)
    direction = np.ones(n, dtype=np.int32)
    
    for i in range(period, n):
        if ub[i] < f_ub[i-1] or c[i-1] > f_ub[i-1]:
            f_ub[i] = ub[i]
        else:
            f_ub[i] = f_ub[i-1]
            
        if lb[i] > f_lb[i-1] or c[i-1] < f_lb[i-1]:
            f_lb[i] = lb[i]
        else:
            f_lb[i] = f_lb[i-1]
            
        if i == period:
            direction[i] = 1 if c[i] > f_ub[i] else -1
        else:
            if direction[i-1] == 1:
                direction[i] = -1 if c[i] < f_lb[i] else 1
            else:
                direction[i] = 1 if c[i] > f_ub[i] else -1
                
    return direction

def load_live_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE_PATH):
        try:
            with open(STATE_FILE_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    # Default State
    return {
        "current_position": "CASH",  # "NIFTYBEES", "GOLDBEES", or "CASH"
        "entry_price": 0.0,
        "entry_time": "",
        "highest_price": 0.0,
        "tsl_activated": False,
        "tsl_stop_price": 0.0,
        "quantity": 0,
        "current_capital": TOTAL_CAPITAL,
        "total_trades": 0,
        "last_update": datetime.now().isoformat()
    }

def save_live_state(state: Dict[str, Any]):
    state["last_update"] = datetime.now().isoformat()
    with open(STATE_FILE_PATH, 'w') as f:
        json.dump(state, f, indent=4)

class StrategyEngine:
    def __init__(self):
        self.state = load_live_state()
        
    def evaluate_signals(self, df_nifty_4h: pd.DataFrame, df_gold_4h: pd.DataFrame) -> Dict[str, Any]:
        """
        Receives aligned 4H data for NIFTYBEES and GOLDBEES and decides:
        - HOLD, BUY, SELL, or ROTATE.
        """
        if len(df_nifty_4h) < NIFTY_ST_PERIOD or len(df_gold_4h) < GOLD_ST_PERIOD:
            return {"action": "WAIT_MORE_DATA", "reason": "Insufficient candles"}
            
        n_c = df_nifty_4h['close'].values.astype(np.float64)
        n_h = df_nifty_4h['high'].values.astype(np.float64)
        n_l = df_nifty_4h['low'].values.astype(np.float64)
        
        g_c = df_gold_4h['close'].values.astype(np.float64)
        g_h = df_gold_4h['high'].values.astype(np.float64)
        g_l = df_gold_4h['low'].values.astype(np.float64)
        
        n_dir = calc_supertrend(n_h, n_l, n_c, NIFTY_ST_PERIOD, NIFTY_ST_MULTIPLIER)
        g_dir = calc_supertrend(g_h, g_l, g_c, GOLD_ST_PERIOD, GOLD_ST_MULTIPLIER)
        
        latest_n_st = n_dir[-1]
        latest_g_st = g_dir[-1]
        
        # Priority Logic:
        # Priority 1: NIFTY Green (1)
        # Priority 2: NIFTY Red (-1) and GOLD Green (1)
        # Priority 0: Both Red -> CASH
        if latest_n_st == 1:
            target_regime = "NIFTYBEES"
        elif latest_n_st == -1 and latest_g_st == 1:
            target_regime = "GOLDBEES"
        else:
            target_regime = "CASH"
            
        cur_pos = self.state["current_position"]
        entry_p = self.state["entry_price"]
        high_p  = self.state["highest_price"]
        tsl_act = self.state["tsl_activated"]
        tsl_stop = self.state["tsl_stop_price"]
        
        latest_n_close = n_c[-1]
        latest_g_close = g_c[-1]
        latest_time = str(df_nifty_4h.iloc[-1]['timestamp'])
        
        result = {
            "timestamp": latest_time,
            "target_regime": target_regime,
            "current_position": cur_pos,
            "action": "HOLD",
            "reason": "Maintaining current allocation",
            "order_symbol": None,
            "order_type": None,
            "order_price": 0.0,
            "quantity": 0
        }
        
        # 1. If currently in a Position -> Check Exit Conditions (TP, SL, TSL, Reversal)
        if cur_pos != "CASH":
            cur_price = latest_n_close if cur_pos == "NIFTYBEES" else latest_g_close
            tp_pct = NIFTY_TAKE_PROFIT if cur_pos == "NIFTYBEES" else GOLD_TAKE_PROFIT
            
            if cur_price > high_p:
                high_p = cur_price
                self.state["highest_price"] = high_p
                
            gain_from_entry = (cur_price - entry_p) / entry_p
            drop_from_peak = (high_p - cur_price) / high_p
            
            # Check TSL Activation
            if gain_from_entry >= TSL_ACTIVATION:
                tsl_act = True
                calc_stop = high_p * (1.0 - TSL_TRAIL_DROP)
                if calc_stop > tsl_stop:
                    tsl_stop = calc_stop
                self.state["tsl_activated"] = True
                self.state["tsl_stop_price"] = tsl_stop
                
            exit_triggered = False
            exit_reason = ""
            
            # Check Take Profit
            if tp_pct is not None and gain_from_entry >= tp_pct:
                exit_triggered = True
                exit_reason = "TAKE_PROFIT_HIT"
            # Check Hard SL
            elif INITIAL_STOP_LOSS is not None and gain_from_entry <= -INITIAL_STOP_LOSS:
                exit_triggered = True
                exit_reason = "STOP_LOSS_HIT"
            # Check Trailing Stop
            elif tsl_act and cur_price <= tsl_stop:
                exit_triggered = True
                exit_reason = "TSL_HIT"
            # Check Regime Switch Reversal
            elif cur_pos != target_regime:
                exit_triggered = True
                exit_reason = f"REGIME_SWITCH (Target: {target_regime})"
                
            if exit_triggered:
                result["action"] = "EXIT_POSITION"
                result["reason"] = exit_reason
                result["order_symbol"] = cur_pos
                result["order_type"] = "SELL"
                result["order_price"] = cur_price
                result["quantity"] = self.state["quantity"]
                return result
                
        # 2. If Flat (CASH) or Pending Entry -> Check Entry
        if cur_pos == "CASH" and target_regime != "CASH":
            entry_asset = target_regime
            cur_price = latest_n_close if entry_asset == "NIFTYBEES" else latest_g_close
            target_capital = self.state["current_capital"]
            qty = int(target_capital / cur_price)
            
            result["action"] = "ENTER_POSITION"
            result["reason"] = f"SuperTrend Green Signal on {entry_asset}"
            result["order_symbol"] = entry_asset
            result["order_type"] = "BUY"
            result["order_price"] = cur_price
            result["quantity"] = qty
            return result
            
        return result
        
    def confirm_trade_execution(self, action: str, symbol: str, price: float, qty: int, timestamp: str):
        """
        Updates live state when an order is filled.
        """
        if action == "BUY":
            self.state["current_position"] = symbol
            self.state["entry_price"] = price
            self.state["entry_time"] = timestamp
            self.state["highest_price"] = price
            self.state["tsl_activated"] = False
            self.state["tsl_stop_price"] = 0.0
            self.state["quantity"] = qty
        elif action == "SELL":
            entry_p = self.state["entry_price"]
            raw_ret = ((price - entry_p) / entry_p) * 100.0
            net_ret = raw_ret - (FRICTION_PCT * 100.0)
            pnl_inr = (self.state["current_capital"]) * (net_ret / 100.0)
            self.state["current_capital"] += pnl_inr
            self.state["total_trades"] += 1
            
            # Reset to cash
            self.state["current_position"] = "CASH"
            self.state["entry_price"] = 0.0
            self.state["entry_time"] = ""
            self.state["highest_price"] = 0.0
            self.state["tsl_activated"] = False
            self.state["tsl_stop_price"] = 0.0
            self.state["quantity"] = 0
            
        save_live_state(self.state)
