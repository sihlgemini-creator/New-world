#!/usr/bin/env python3
"""
etf_strategy_engine.py
========================================================================================
Production-Grade Strategy Module for 4-Hour Dual-ETF Rotational Strategy (Rank 37615).
Replicating the architecture of Bull Bear Automation's 20m_strategy.py.

Invariants:
1. Pure Event-Driven Architecture: Only consumes completed 4H candles emitted by etf_resample_engine.py.
2. Lightweight Dataclasses: CandleData, IncrementalSTResult, StrategySignalEvent.
3. Rotational SuperTrend Logic:
   - NIFTY ST: Period 12, Multiplier 2.2
   - GOLD ST: Period 40, Multiplier 2.0
   - Priority 1: NIFTY Green -> NIFTYBEES
   - Priority 2: NIFTY Red & GOLD Green -> GOLDBEES
   - Priority 0: Both Red -> CASH
4. Comprehensive Risk Management:
   - NIFTY Take Profit: 8.0%
   - GOLD Take Profit : 12.0%
   - Trailing Stop Loss: 8.0% Activation / 4.0% Trail Drop
========================================================================================
"""

from __future__ import annotations

import os
import sys
import json
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional, List, Dict, Tuple, Any

import numpy as np
import pandas as pd

from config import (
    ROOT, DB_4H_PATH, DB_STATE_PATH,
    NIFTY_ST_LENGTH, NIFTY_ST_MULTIPLIER,
    GOLD_ST_LENGTH, GOLD_ST_MULTIPLIER,
    NIFTY_TAKE_PROFIT, GOLD_TAKE_PROFIT,
    INITIAL_STOP_LOSS, TSL_ACTIVATION, TSL_TRAIL_DROP,
    INITIAL_CAPITAL, SLIPPAGE_TOLERANCE
)

logger = logging.getLogger("ETFStrategyEngine")

@dataclass(slots=True)
class CandleData:
    symbol: str
    bucket_start: datetime
    bucket_end: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0

@dataclass(slots=True)
class StrategySignalEvent:
    event_id: str
    timestamp: datetime
    action: str            # "ENTER_POSITION", "EXIT_POSITION", "HOLD"
    target_regime: str     # "NIFTYBEES", "GOLDBEES", "CASH"
    current_position: str  # "NIFTYBEES", "GOLDBEES", "CASH"
    order_symbol: Optional[str]
    order_type: Optional[str]  # "BUY", "SELL"
    order_price: float
    quantity: int
    reason: str
    current_capital: float

def calc_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int, multiplier: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c)
    if n < period:
        return np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.float64)
        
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
    st_val = np.zeros(n, dtype=np.float64)
    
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
        st_val[i] = f_lb[i] if direction[i] == 1 else f_ub[i]
        
    return direction, st_val

class ETFStrategyEngine:
    def __init__(self):
        self._lock = threading.RLock()
        self.state = self._load_state()
        
    def _load_state(self) -> Dict[str, Any]:
        if os.path.exists(DB_STATE_PATH):
            try:
                with open(DB_STATE_PATH, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "current_position": "CASH",
            "entry_price": 0.0,
            "entry_time": "",
            "highest_price": 0.0,
            "tsl_activated": False,
            "tsl_stop_price": 0.0,
            "quantity": 0,
            "current_capital": INITIAL_CAPITAL,
            "total_trades": 0,
            "last_evaluated_candle": ""
        }

    def _save_state(self):
        with open(DB_STATE_PATH, 'w') as f:
            json.dump(self.state, f, indent=4)

    def on_4h_candle_closed(self, df_nifty: pd.DataFrame, df_gold: pd.DataFrame) -> Optional[StrategySignalEvent]:
        """
        Hot-path evaluation triggered on 4H candle completion.
        """
        with self._lock:
            if len(df_nifty) < NIFTY_ST_LENGTH or len(df_gold) < GOLD_ST_LENGTH:
                logger.warning("[!] Insufficient historical 4H candles to compute SuperTrend.")
                return None
                
            n_c = df_nifty['close'].values.astype(np.float64)
            n_h = df_nifty['high'].values.astype(np.float64)
            n_l = df_nifty['low'].values.astype(np.float64)
            
            g_c = df_gold['close'].values.astype(np.float64)
            g_h = df_gold['high'].values.astype(np.float64)
            g_l = df_gold['low'].values.astype(np.float64)
            
            n_dir, _ = calc_supertrend(n_h, n_l, n_c, NIFTY_ST_LENGTH, NIFTY_ST_MULTIPLIER)
            g_dir, _ = calc_supertrend(g_h, g_l, g_c, GOLD_ST_LENGTH, GOLD_ST_MULTIPLIER)
            
            latest_n_dir = n_dir[-1]
            latest_g_dir = g_dir[-1]
            
            # Rotational Priority Regime
            if latest_n_dir == 1:
                target_regime = "NIFTYBEES"
            elif latest_n_dir == -1 and latest_g_dir == 1:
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
            eval_dt = df_nifty.iloc[-1]['datetime']
            
            event_id = f"SIG_{int(datetime.now().timestamp())}"
            
            # 1. Exit Position Check
            if cur_pos != "CASH":
                cur_price = latest_n_close if cur_pos == "NIFTYBEES" else latest_g_close
                tp_pct = NIFTY_TAKE_PROFIT if cur_pos == "NIFTYBEES" else GOLD_TAKE_PROFIT
                
                if cur_price > high_p:
                    high_p = cur_price
                    self.state["highest_price"] = high_p
                    
                gain_from_entry = (cur_price - entry_p) / entry_p
                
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
                
                if tp_pct is not None and gain_from_entry >= tp_pct:
                    exit_triggered = True
                    exit_reason = f"TP Hit ({tp_pct*100:.1f}%)"
                elif INITIAL_STOP_LOSS is not None and gain_from_entry <= -INITIAL_STOP_LOSS:
                    exit_triggered = True
                    exit_reason = f"SL Hit ({INITIAL_STOP_LOSS*100:.1f}%)"
                elif tsl_act and cur_price <= tsl_stop:
                    exit_triggered = True
                    exit_reason = f"TSL Hit (Stop @ {tsl_stop:.2f})"
                elif cur_pos != target_regime:
                    exit_triggered = True
                    exit_reason = f"Regime Reversal -> Switch to {target_regime}"
                    
                if exit_triggered:
                    sig = StrategySignalEvent(
                        event_id=event_id,
                        timestamp=datetime.now(),
                        action="EXIT_POSITION",
                        target_regime=target_regime,
                        current_position=cur_pos,
                        order_symbol=cur_pos,
                        order_type="SELL",
                        order_price=cur_price,
                        quantity=self.state["quantity"],
                        reason=exit_reason,
                        current_capital=self.state["current_capital"]
                    )
                    return sig
                    
            # 2. Enter Position Check
            if cur_pos == "CASH" and target_regime != "CASH":
                entry_asset = target_regime
                cur_price = latest_n_close if entry_asset == "NIFTYBEES" else latest_g_close
                target_capital = self.state["current_capital"]
                qty = int(target_capital / cur_price)
                
                sig = StrategySignalEvent(
                    event_id=event_id,
                    timestamp=datetime.now(),
                    action="ENTER_POSITION",
                    target_regime=target_regime,
                    current_position="CASH",
                    order_symbol=entry_asset,
                    order_type="BUY",
                    order_price=cur_price,
                    quantity=qty,
                    reason=f"SuperTrend Bullish Signal on {entry_asset}",
                    current_capital=self.state["current_capital"]
                )
                return sig
                
            return None

    def record_fill(self, action: str, symbol: str, fill_price: float, qty: int, timestamp: datetime):
        with self._lock:
            if action == "BUY":
                self.state["current_position"] = symbol
                self.state["entry_price"] = fill_price
                self.state["entry_time"] = timestamp.strftime("%Y-%m-%d %H:%M:%S")
                self.state["highest_price"] = fill_price
                self.state["tsl_activated"] = False
                self.state["tsl_stop_price"] = 0.0
                self.state["quantity"] = qty
            elif action == "SELL":
                entry_p = self.state["entry_price"]
                raw_ret = ((fill_price - entry_p) / entry_p) * 100.0
                net_ret = raw_ret - (SLIPPAGE_TOLERANCE * 100.0)
                pnl_inr = self.state["current_capital"] * (net_ret / 100.0)
                self.state["current_capital"] += pnl_inr
                self.state["total_trades"] += 1
                
                # Reset to Cash
                self.state["current_position"] = "CASH"
                self.state["entry_price"] = 0.0
                self.state["entry_time"] = ""
                self.state["highest_price"] = 0.0
                self.state["tsl_activated"] = False
                self.state["tsl_stop_price"] = 0.0
                self.state["quantity"] = 0
                
            self._save_state()
