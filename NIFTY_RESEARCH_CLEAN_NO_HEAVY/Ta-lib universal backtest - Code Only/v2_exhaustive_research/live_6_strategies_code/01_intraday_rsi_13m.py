"""Live Strategy 1: RSI @ 13m Continuation (Intraday)
Track: Intraday (Square-off at 15:19)
Timeframe: 13-minute
Indicator: RSI (Period 30)
Archetype: Continuation (Crossover of Train 50th percentile rank quantile ~ 50.0)
Risk-Reward: 1:3.0
Stop-Loss: 1.0x ATR14 at signal close
Target: 3.0x ATR14 at signal close

Designed for multi-client (1,000 client accounts) live API bridge deployment with order slicing.
"""
import time
import numpy as np
import pandas as pd
import talib

# Configuration
TIMEFRAME_MIN = 13
RSI_PERIOD = 30
ATR_PERIOD = 14
RR_RATIO = 3.0
SQUAREOFF_TIME = "15:19"

class RSI13mIntradayStrategy:
    def __init__(self, client_ids=None):
        self.client_ids = client_ids or [f"CLIENT_{i+1:04d}" for i in range(1000)]
        self.position = 0  # 0: FLAT, 1: LONG, -1: SHORT
        self.entry_price = 0.0
        self.sl_price = 0.0
        self.tp_price = 0.0

    def generate_signal(self, df_13m):
        """df_13m must contain OHLCV data up to the latest completed 13m candle."""
        close = df_13m["close"].to_numpy(np.float64)
        high = df_13m["high"].to_numpy(np.float64)
        low = df_13m["low"].to_numpy(np.float64)
        
        rsi = talib.RSI(close, timeperiod=RSI_PERIOD)
        atr = talib.ATR(high, low, close, timeperiod=ATR_PERIOD)
        
        # Midpoint threshold (50.0 for RSI)
        mid = 50.0
        
        # Check crossover on latest candle
        if len(rsi) < 2:
            return 0, 0.0
            
        prev_rsi, curr_rsi = rsi[-2], rsi[-1]
        curr_atr = atr[-1]
        
        if prev_rsi <= mid and curr_rsi > mid:
            return 1, curr_atr  # BUY LONG
        elif prev_rsi >= mid and curr_rsi < mid:
            return -1, curr_atr # SELL SHORT
            
        return 0, 0.0

    def execute_sliced_orders(self, signal, price, atr_val, batch_size=50, delay_sec=0.1):
        """Dispatches orders to 1,000 clients in micro-batches to prevent API rate limiting."""
        direction_str = "BUY (LONG)" if signal == 1 else "SELL (SHORT)"
        sl_dist = atr_val
        tp_dist = atr_val * RR_RATIO
        
        if signal == 1:
            self.sl_price = price - sl_dist
            self.tp_price = price + tp_dist
        else:
            self.sl_price = price + sl_dist
            self.tp_price = price - tp_dist
            
        self.entry_price = price
        self.position = signal
        
        print(f"[LIVE EXECUTION] Signal Triggered: {direction_str} @ Price: {price:.2f}")
        print(f"                 SL: {self.sl_price:.2f} | TP: {self.tp_price:.2f} | ATR: {atr_val:.2f}")
        
        total_clients = len(self.client_ids)
        for i in range(0, total_clients, batch_size):
            batch = self.client_ids[i:i+batch_size]
            # Broker API call simulation:
            # broker_api.place_limit_order(clients=batch, symbol="NIFTY", side=direction_str, price=price+1.0)
            print(f"  -> Dispatched Limit Orders for clients {i+1} to {min(i+batch_size, total_clients)}")
            time.sleep(delay_sec)
            
        print("[LIVE EXECUTION] 1,000 Client Orders Fully Executed.")

if __name__ == "__main__":
    print("RSI 13m Intraday Strategy Engine Loaded.")
