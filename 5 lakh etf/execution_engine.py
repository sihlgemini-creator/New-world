"""
execution_engine.py
========================================================================================
Order Dispatcher & Broker Bridge for 5 Lakh ETF System.
- Supports TRADING_MODE="PAPER" (Virtual simulation with 0.10% friction)
- Supports TRADING_MODE="LIVE" (Dhan REST API Order Placement for NSE_EQ)
========================================================================================
"""

from __future__ import annotations
import os
import requests
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

from config import (
    ROOT, DHAN_NIFTYBEES_SEC_ID, DHAN_GOLDBEES_SEC_ID,
    EXCHANGE_SEGMENT, SLIPPAGE_TOLERANCE
)

load_dotenv(ROOT / ".env", override=True)

DHAN_ACCESS_TOKEN = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
DHAN_CLIENT_ID    = os.getenv("DHAN_CLIENT_ID", "").strip()
TRADING_MODE      = os.getenv("TRADING_MODE", "PAPER").upper()

DHAN_ORDER_URL = "https://api.dhan.co/v2/orders"

log = logging.getLogger("ExecutionEngine")

class ExecutionEngine:
    def __init__(self):
        self.mode = TRADING_MODE
        log.info(f"[*] Execution Engine initialized in '{self.mode}' Mode.")
        
    def execute_order(self, action: str, symbol: str, price: float, quantity: int) -> Dict[str, Any]:
        """
        Dispatches BUY / SELL orders.
        """
        sec_id = DHAN_NIFTYBEES_SEC_ID if symbol == "NIFTYBEES" else DHAN_GOLDBEES_SEC_ID
        
        if self.mode == "PAPER":
            # Paper Trading Simulation
            fill_price = price * (1.0 + SLIPPAGE_TOLERANCE) if action == "BUY" else price * (1.0 - SLIPPAGE_TOLERANCE)
            trade_val = fill_price * quantity
            log.info(f"[PAPER FILL] {action} {quantity} {symbol} @ INR {fill_price:.2f} (Total: INR {trade_val:,.2f})")
            return {
                "status": "SUCCESS",
                "mode": "PAPER",
                "symbol": symbol,
                "action": action,
                "quantity": quantity,
                "fill_price": round(fill_price, 2),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
        elif self.mode == "LIVE":
            if not DHAN_ACCESS_TOKEN:
                log.error("[!] DHAN_ACCESS_TOKEN is missing in .env! Reverting order to PAPER.")
                return self.execute_order("PAPER", symbol, price, quantity)
                
            headers = {
                "access-token": DHAN_ACCESS_TOKEN,
                "client-id": DHAN_CLIENT_ID,
                "Content-Type": "application/json"
            }
            
            payload = {
                "dhanClientId": DHAN_CLIENT_ID,
                "correlationId": f"ETF_{int(datetime.now().timestamp())}",
                "transactionType": action,  # "BUY" or "SELL"
                "exchangeSegment": EXCHANGE_SEGMENT,
                "productType": "CNC",       # Cash-and-carry delivery for ETF
                "orderType": "MARKET",
                "validity": "DAY",
                "securityId": sec_id,
                "quantity": quantity
            }
            
            try:
                resp = requests.post(DHAN_ORDER_URL, json=payload, headers=headers, timeout=5)
                res_data = resp.json()
                log.info(f"[LIVE DHAN ORDER RESPONSE] {res_data}")
                return {
                    "status": "SUCCESS" if resp.status_code == 200 else "FAILED",
                    "mode": "LIVE",
                    "symbol": symbol,
                    "action": action,
                    "quantity": quantity,
                    "fill_price": price,
                    "order_id": res_data.get("orderId", ""),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            except Exception as e:
                log.error(f"[!] Error placing live Dhan order: {e}")
                return {"status": "FAILED", "error": str(e)}
