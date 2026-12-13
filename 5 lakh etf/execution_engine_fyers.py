"""
execution_engine_fyers.py
========================================================================================
Order Dispatcher & Fyers Broker Bridge for 5 Lakh ETF System.
- Supports TRADING_MODE="PAPER" (Virtual simulation with 0.10% friction)
- Supports TRADING_MODE="LIVE" (Fyers v3 REST API Order Placement for NSE ETF CNC)
========================================================================================
"""

from __future__ import annotations
import os
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

from config import ROOT, FYERS_INSTRUMENTS, SLIPPAGE_TOLERANCE

load_dotenv(ROOT / ".env", override=True)

FYERS_APP_ID = os.getenv("FYERS_APP_ID", "").strip()
FYERS_ACCESS_TOKEN = os.getenv("FYERS_ACCESS_TOKEN", "").strip()
TRADING_MODE = os.getenv("TRADING_MODE", "PAPER").upper()

log = logging.getLogger("FyersExecutionEngine")

class FyersExecutionEngine:
    def __init__(self):
        self.mode = TRADING_MODE
        self.fyers = None
        self._init_fyers_client()
        log.info(f"[*] Fyers Execution Engine initialized in '{self.mode}' Mode.")

    def _init_fyers_client(self):
        if self.mode == "LIVE":
            if FYERS_APP_ID and FYERS_ACCESS_TOKEN:
                try:
                    from fyers_apiv3 import fyersModel
                    auth_token = f"{FYERS_APP_ID}:{FYERS_ACCESS_TOKEN}" if ":" not in FYERS_ACCESS_TOKEN else FYERS_ACCESS_TOKEN
                    self.fyers = fyersModel.FyersModel(
                        client_id=FYERS_APP_ID,
                        token=auth_token,
                        is_async=False,
                        log_path=str(ROOT / "logs")
                    )
                    log.info("[+] Fyers REST API Client initialized successfully.")
                except Exception as e:
                    log.error(f"[!] Failed to initialize Fyers client: {e}")
            else:
                log.warning("[!] FYERS_APP_ID or FYERS_ACCESS_TOKEN missing in .env! Live orders will fallback to PAPER.")

    def execute_order(self, action: str, symbol: str, price: float, quantity: int) -> Dict[str, Any]:
        """
        Dispatches BUY / SELL orders to Fyers API or Paper Trading simulator.
        
        action: "BUY" or "SELL"
        symbol: "NIFTYBEES" or "GOLDBEES"
        """
        fyers_symbol = FYERS_INSTRUMENTS.get(symbol, {}).get("symbol", f"NSE:{symbol}-EQ")

        if self.mode == "PAPER":
            # Paper Trading Simulation
            fill_price = price * (1.0 + SLIPPAGE_TOLERANCE) if action == "BUY" else price * (1.0 - SLIPPAGE_TOLERANCE)
            trade_val = fill_price * quantity
            log.info(f"[PAPER FILL (FYERS ENGINE)] {action} {quantity} {symbol} ({fyers_symbol}) @ INR {fill_price:.2f} (Total: INR {trade_val:,.2f})")
            return {
                "status": "SUCCESS",
                "mode": "PAPER",
                "broker": "FYERS",
                "symbol": symbol,
                "fyers_symbol": fyers_symbol,
                "action": action,
                "quantity": quantity,
                "fill_price": round(fill_price, 2),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

        elif self.mode == "LIVE":
            if not self.fyers:
                self._init_fyers_client()

            if not self.fyers:
                log.error("[!] Fyers client not configured! Falling back to PAPER fill.")
                return self.execute_order("PAPER", symbol, price, quantity)

            # Fyers order side: 1 for BUY, -1 for SELL
            side = 1 if action == "BUY" else -1
            
            data = {
                "symbol": fyers_symbol,
                "qty": quantity,
                "type": 2,           # 2 => Market order
                "side": side,        # 1 => Buy, -1 => Sell
                "productType": "CNC",# Delivery product type for ETFs
                "limitPrice": 0,
                "stopPrice": 0,
                "validity": "DAY",
                "disclosedQty": 0,
                "offlineOrder": False
            }

            try:
                response = self.fyers.place_order(data=data)
                log.info(f"[LIVE FYERS ORDER RESPONSE] {response}")
                
                status = "SUCCESS" if response.get("s") == "ok" else "FAILED"
                order_id = response.get("id", "")
                
                return {
                    "status": status,
                    "mode": "LIVE",
                    "broker": "FYERS",
                    "symbol": symbol,
                    "fyers_symbol": fyers_symbol,
                    "action": action,
                    "quantity": quantity,
                    "fill_price": price,
                    "order_id": order_id,
                    "raw_response": response,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            except Exception as e:
                log.error(f"[!] Exception during Fyers live order placement: {e}", exc_info=True)
                return {"status": "FAILED", "broker": "FYERS", "error": str(e)}
