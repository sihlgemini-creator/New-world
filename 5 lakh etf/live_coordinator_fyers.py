#!/usr/bin/env python3
"""
live_coordinator_fyers.py
========================================================================================
Central Multi-Threaded Coordinator Daemon for 5 Lakh ETF Automation System using FYERS.

FLOW PIPELINE:
  Fyers WebSocket v3 (NSE:NIFTYBEES-EQ, NSE:GOLDBEES-EQ)
      ↓ Real-Time Ticks
  ETFFyersTickEngine (Hot RAM 1M State)
      ↓ 1M Candle Closed Event (Emitted to Inter-thread Queue)
  LiveETFResampleEngine (Constituent Integrity from 1m.db)
      ↓ 4H Candle Closed Event (09:15-13:15 / 13:15-15:30)
  ETFStrategyEngine (Rank 37615 SuperTrend & TSL)
      ↓ CONFIRMED Signal Event
  FyersExecutionEngine (PAPER / LIVE Fyers CNC Order Dispatch)
      ↓ Order Filled Event
  ETFExcelSignalLogger (Master Excel & CSV Tick Store) + FyersBrokerPositionReconciler
========================================================================================
"""

from __future__ import annotations

import os
import sys
import time
import queue
import logging
import logging.handlers
import threading
from datetime import datetime
from pathlib import Path
import sqlite3
import pandas as pd

from config import ROOT, LOG_DIR, DB_4H_PATH
from etf_fyers_tick_engine import ETFFyersTickEngine
from etf_resample_engine import LiveETFResampleEngine, ResampledCandleState
from etf_strategy_engine import ETFStrategyEngine, StrategySignalEvent
from execution_engine_fyers import FyersExecutionEngine
from excel_signal_logger import ETFExcelSignalLogger
from broker_position_reconciler_fyers import FyersBrokerPositionReconciler

def setup_logging() -> logging.Logger:
    log_file = LOG_DIR / "live_coordinator_fyers.log"
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(threadName)-14s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=30*1024*1024, backupCount=5)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    
    log = logging.getLogger("LiveCoordinatorFyers")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.addHandler(fh)
    log.addHandler(sh)
    return log

logger = setup_logging()

class ETFLiveCoordinatorFyers:
    def __init__(self):
        logger.info("================================================================================")
        logger.info("   5 LAKH ETF AUTOMATION PIPELINE (FYERS API ENGINE - RANK 37615 ARCHITECTURE)   ")
        logger.info("================================================================================")
        
        # Inter-thread queues
        self.candle_1m_queue = queue.Queue(maxsize=1000)
        self.signal_queue    = queue.Queue(maxsize=100)
        
        # Initialize Sub-Engines with Fyers Components
        self.tick_engine = ETFFyersTickEngine(candle_queue=self.candle_1m_queue)
        self.resample_engine = LiveETFResampleEngine(event_callback=self._on_resampled_event)
        self.strategy_engine = ETFStrategyEngine()
        self.execution_engine = FyersExecutionEngine()
        self.excel_logger = ETFExcelSignalLogger()
        self.reconciler = FyersBrokerPositionReconciler()
        
        self._running = False
        self._threads: list[threading.Thread] = []

    def _on_resampled_event(self, event_type: str, candle: ResampledCandleState):
        """Callback from resample engine when a higher timeframe candle closes."""
        if event_type == "4H_CANDLE_CLOSED":
            logger.info(f"[*] Higher Timeframe Event: {candle.timeframe.upper()} Closed for {candle.symbol}")
            self.trigger_strategy_cycle()

    def trigger_strategy_cycle(self):
        """Evaluates strategy against the latest verified 4H database."""
        try:
            conn = sqlite3.connect(str(DB_4H_PATH), timeout=10.0)
            df_n = pd.read_sql_query("SELECT datetime, open, high, low, close, volume FROM candles WHERE symbol='NIFTYBEES' ORDER BY datetime ASC", conn)
            df_g = pd.read_sql_query("SELECT datetime, open, high, low, close, volume FROM candles WHERE symbol='GOLDBEES' ORDER BY datetime ASC", conn)
            conn.close()
            
            if df_n.empty or df_g.empty:
                logger.warning("[!] Strategy evaluation deferred: 4H database is empty.")
                return
                
            sig: Optional[StrategySignalEvent] = self.strategy_engine.on_4h_candle_closed(df_n, df_g)
            if sig:
                logger.info(f"[STRATEGY EVENT] Action: {sig.action} | Symbol: {sig.order_symbol} | Price: {sig.order_price} | Qty: {sig.quantity} | Reason: {sig.reason}")
            else:
                cur_pos = self.strategy_engine.state.get("current_position", "CASH")
                logger.info(f"[STRATEGY EVALUATION] 4H evaluation complete. No signal change. Position: {cur_pos} (Capital: ₹{self.strategy_engine.state.get('current_capital', 500000.0):,.2f})")

                
                # Execute order via Fyers execution engine
                fill = self.execution_engine.execute_order(sig.order_type, sig.order_symbol, sig.order_price, sig.quantity)
                if fill.get("status") == "SUCCESS":
                    fill_p = fill.get("fill_price", sig.order_price)
                    self.strategy_engine.record_fill(sig.order_type, sig.order_symbol, fill_p, sig.quantity, sig.timestamp)
                    
                    # Log to Excel
                    event_dict = {
                        "timestamp": sig.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        "event_id": sig.event_id,
                        "action": sig.action,
                        "target_regime": sig.target_regime,
                        "current_position": sig.current_position,
                        "order_symbol": sig.order_symbol,
                        "order_type": sig.order_type,
                        "order_price": fill_p,
                        "quantity": sig.quantity,
                        "reason": sig.reason,
                        "current_capital": sig.current_capital,
                        "broker": "FYERS"
                    }
                    self.excel_logger.log_signal(event_dict)
                    
                    # Reconcile with Fyers account
                    self.reconciler.reconcile()
                    
                    # If this was an EXIT and the target regime is an active asset (Reversal), trigger entry immediately
                    if sig.action == "EXIT_POSITION" and sig.target_regime != "CASH":
                        logger.info(f"[*] Immediate Rotation: Entering {sig.target_regime} following exit...")
                        entry_sig = self.strategy_engine.on_4h_candle_closed(df_n, df_g)
                        if entry_sig and entry_sig.action == "ENTER_POSITION":
                            entry_fill = self.execution_engine.execute_order(entry_sig.order_type, entry_sig.order_symbol, entry_sig.order_price, entry_sig.quantity)
                            if entry_fill.get("status") == "SUCCESS":
                                e_fill_p = entry_fill.get("fill_price", entry_sig.order_price)
                                self.strategy_engine.record_fill(entry_sig.order_type, entry_sig.order_symbol, e_fill_p, entry_sig.quantity, entry_sig.timestamp)
                                entry_dict = {
                                    "timestamp": entry_sig.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                    "event_id": entry_sig.event_id,
                                    "action": entry_sig.action,
                                    "target_regime": entry_sig.target_regime,
                                    "current_position": entry_sig.current_position,
                                    "order_symbol": entry_sig.order_symbol,
                                    "order_type": entry_sig.order_type,
                                    "order_price": e_fill_p,
                                    "quantity": entry_sig.quantity,
                                    "reason": entry_sig.reason,
                                    "current_capital": entry_sig.current_capital,
                                    "broker": "FYERS"
                                }
                                self.excel_logger.log_signal(entry_dict)
                                logger.info(f"[CONFIRMED ROTATION ENTRY] {entry_sig.order_symbol} filled via Fyers at {e_fill_p:.2f}")
                                self.reconciler.reconcile()
        except Exception as e:
            logger.error(f"[!] Error in Strategy Cycle: {e}", exc_info=True)

    def _resample_worker(self):
        """Worker thread that consumes 1M closed candles and feeds resample engine."""
        logger.info("[*] Resample Worker Thread started.")
        while self._running:
            try:
                candle_1m = self.candle_1m_queue.get(timeout=1.0)
                self.resample_engine.process_1m_candle(candle_1m)
                self.candle_1m_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"[!] Error in Resample Worker: {e}")

    def start(self):
        self._running = True
        logger.info("[*] Starting Fyers ETF Live Automation Pipeline...")
        
        # 1. Run Initial Fyers Position Reconciliation
        self.reconciler.reconcile()
        
        # 2. Start Resample Worker Thread
        t_resample = threading.Thread(target=self._resample_worker, name="ResampleWorker", daemon=True)
        t_resample.start()
        self._threads.append(t_resample)
        
        # 3. Start Fyers Tick Engine WebSocket
        self.tick_engine.start()
        
        # 4. Evaluate initial state from pre-seeded historical DB
        logger.info("[*] Running initial baseline strategy evaluation on historical 4H dataset...")
        self.trigger_strategy_cycle()
        
        logger.info("[+] All 5 Lakh ETF Automation sub-systems running via Fyers API in background threads!")

if __name__ == "__main__":
    coordinator = ETFLiveCoordinatorFyers()
    coordinator.start()
    
    last_heartbeat = time.time()
    try:
        while True:
            time.sleep(1.0)
            now = time.time()
            if now - last_heartbeat >= 60.0:
                last_heartbeat = now
                candles = coordinator.tick_engine.active_candles
                nifty_c = candles.get("NIFTYBEES")
                gold_c = candles.get("GOLDBEES")
                n_info = f"NIFTYBEES: LTP={nifty_c.close:.2f} (Ticks={nifty_c.tick_count})" if nifty_c else "NIFTYBEES: Waiting ticks"
                g_info = f"GOLDBEES: LTP={gold_c.close:.2f} (Ticks={gold_c.tick_count})" if gold_c else "GOLDBEES: Waiting ticks"
                logger.info(f"[HEARTBEAT] {datetime.now().strftime('%H:%M:%S')} | {n_info} | {g_info} | 1M Q={coordinator.candle_1m_queue.qsize()}")
                sys.stdout.flush()
    except KeyboardInterrupt:
        logger.info("[-] Stopping Fyers ETF Live Coordinator...")
        coordinator.tick_engine.stop()

