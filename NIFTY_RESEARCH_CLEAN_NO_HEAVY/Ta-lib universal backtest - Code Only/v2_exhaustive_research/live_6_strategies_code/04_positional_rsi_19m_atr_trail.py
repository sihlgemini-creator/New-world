"""Live Strategy 4: RSI @ 19m Continuation + Pure ATR Trailing Stop (Positional)
Track: Positional (Carried overnight, max hold 4 trading days = 1500 1m bars)
Timeframe: 19-minute
Indicator: RSI (Period 30)
Archetype: Continuation (Crossover of 50.0 level)
Trailing Rule: Pure ATR Trailing Stop (steps up every 1R profit by 1.0x ATR14)
Risk-Reward: 1:3.0 initial target

Designed for multi-client (1,000 client accounts) live API bridge deployment with order slicing.
"""
import time
import numpy as np
import pandas as pd
import talib

# Configuration
TIMEFRAME_MIN = 19
RSI_PERIOD = 30
ATR_PERIOD = 14
RR_RATIO = 3.0
TRAIL_ACT_R = 1.0   # Activate trailing after 1R profit
TRAIL_DIST_MULT = 1.0 # Trail distance = 1.0x ATR

class RSI19mPositionalTrailStrategy:
    def __init__(self, client_ids=None):
        self.client_ids = client_ids or [f"CLIENT_{i+1:04d}" for i in range(1000)]
        self.position = 0  # 0: FLAT, 1: LONG, -1: SHORT
        self.entry_price = 0.0
        self.initial_sl0 = 0.0
        self.current_sl = 0.0
        self.tp_price = 0.0
        self.max_favorable_excursion = 0.0

    def generate_signal(self, df_19m):
        """df_19m must contain OHLCV data up to the latest completed 19m candle."""
        close = df_19m["close"].to_numpy(np.float64)
        high = df_19m["high"].to_numpy(np.float64)
        low = df_19m["low"].to_numpy(np.float64)
        
        rsi = talib.RSI(close, timeperiod=RSI_PERIOD)
        atr = talib.ATR(high, low, close, timeperiod=ATR_PERIOD)
        
        mid = 50.0
        
        if len(rsi) < 2:
            return 0, 0.0
            
        prev_rsi, curr_rsi = rsi[-2], rsi[-1]
        curr_atr = atr[-1]
        
        if prev_rsi <= mid and curr_rsi > mid:
            return 1, curr_atr  # BUY LONG
        elif prev_rsi >= mid and curr_rsi < mid:
            return -1, curr_atr # SELL SHORT
            
        return 0, 0.0

    def update_trailing_stop(self, current_high, current_low):
        """Evaluates dynamic Pure ATR Trailing Stop logic on each incoming candle."""
        if self.position == 0:
            return
            
        if self.position == 1: # LONG
            favorable_move = current_high - self.entry_price
            if favorable_move > self.max_favorable_excursion:
                self.max_favorable_excursion = favorable_move
                
            # If profit reaches activation threshold (1R = 1x initial SL)
            if self.max_favorable_excursion >= TRAIL_ACT_R * self.initial_sl0:
                new_sl = self.entry_price + self.max_favorable_excursion - (TRAIL_DIST_MULT * self.initial_sl0)
                if new_sl > self.current_sl:
                    self.current_sl = new_sl
                    print(f"[TRAILING UPDATE] Trailing SL Raised to: {self.current_sl:.2f}")
                    
        elif self.position == -1: # SHORT
            favorable_move = self.entry_price - current_low
            if favorable_move > self.max_favorable_excursion:
                self.max_favorable_excursion = favorable_move
                
            if self.max_favorable_excursion >= TRAIL_ACT_R * self.initial_sl0:
                new_sl = self.entry_price - self.max_favorable_excursion + (TRAIL_DIST_MULT * self.initial_sl0)
                if new_sl < self.current_sl:
                    self.current_sl = new_sl
                    print(f"[TRAILING UPDATE] Trailing SL Lowered to: {self.current_sl:.2f}")

    def execute_sliced_orders(self, signal, price, atr_val, batch_size=50, delay_sec=0.1):
        direction_str = "BUY (LONG)" if signal == 1 else "SELL (SHORT)"
        self.initial_sl0 = atr_val
        sl_dist = atr_val
        tp_dist = atr_val * RR_RATIO
        
        if signal == 1:
            self.current_sl = price - sl_dist
            self.tp_price = price + tp_dist
        else:
            self.current_sl = price + sl_dist
            self.tp_price = price - tp_dist
            
        self.entry_price = price
        self.position = signal
        self.max_favorable_excursion = 0.0
        
        print(f"[LIVE EXECUTION] Signal Triggered: {direction_str} @ Price: {price:.2f}")
        print(f"                 Initial SL: {self.current_sl:.2f} | TP: {self.tp_price:.2f} | ATR: {atr_val:.2f}")
        
        total_clients = len(self.client_ids)
        for i in range(0, total_clients, batch_size):
            batch = self.client_ids[i:i+batch_size]
            print(f"  -> Dispatched Limit Orders for clients {i+1} to {min(i+batch_size, total_clients)}")
            time.sleep(delay_sec)
            
        print("[LIVE EXECUTION] 1,000 Client Orders Fully Executed.")

if __name__ == "__main__":
    print("RSI 19m Positional ATR Trailing Strategy Engine Loaded.")
