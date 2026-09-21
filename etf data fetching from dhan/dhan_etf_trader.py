#!/usr/bin/env python3
"""
===============================================================================
DHAN API LIVE & PAPER TRADING EXECUTION ENGINE FOR CHARTINK ETF STRATEGY
===============================================================================
Automated order execution engine connecting the Chartink ETF Scanner signals
with the Dhan V2 API (https://api.dhan.co/v2/orders).

Modes:
1. Paper Trading Mode (Default / Safe):
   Simulates live order placement, tracks fills, logs order payloads, and updates
   a local trade portfolio (dhan_paper_positions.json).

2. Live Dhan Trading Mode (--live-trade):
   Sends real HTTP POST order requests to Dhan API v2 endpoints to execute
   BUY/SELL Market orders for Delivery (CNC / EQUITY).

Key Features:
- Security ID mapping via dhan_etf_security_map.json.
- Position Sizing (Fixed Allocation Amount or Fixed Quantity).
- Order State Deduplication & Order Response Auditing.
- Automatic Market Open Execution scheduling for Day N+1.
===============================================================================
"""

import os
import sys
import json
import logging
import uuid
from datetime import datetime, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import requests
import pandas as pd

# Load environment variables
def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)

load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")


# =============================================================================
# DHAN API CONFIGURATION
# =============================================================================
DHAN_CLIENT_ID = os.environ.get("DHAN_CLIENT_ID", "")
DHAN_ACCESS_TOKEN = os.environ.get("DHAN_ACCESS_TOKEN", "")

DHAN_BASE_URL = "https://api.dhan.co/v2"
DHAN_ORDERS_URL = f"{DHAN_BASE_URL}/orders"
DHAN_POSITIONS_URL = f"{DHAN_BASE_URL}/positions"
DHAN_HOLDINGS_URL = f"{DHAN_BASE_URL}/holdings"

SECURITY_MAP_FILE = Path("./dhan_etf_daily_data/dhan_etf_security_map.json")
POSITIONS_STATE_FILE = Path("./dhan_etf_daily_data/dhan_active_positions.json")
ORDER_LOG_FILE = Path("./dhan_etf_daily_data/dhan_order_history.json")


# =============================================================================
# SECURITY ID RESOLVER
# =============================================================================

def load_security_map() -> Dict[str, Dict[str, str]]:
    if not SECURITY_MAP_FILE.exists():
        raise FileNotFoundError(f"Security map file not found at {SECURITY_MAP_FILE}")
    return json.loads(SECURITY_MAP_FILE.read_text(encoding="utf-8"))


SYMBOL_MAP = {
    # Sectoral ETFs
    "AUTOBEES": "AUTOBEES",          # Auto Sector (Sec ID: 7880)
    "CONSUMBEES": "CONSUMBEES",      # Consumer Sector (Sec ID: 2435)
    "ITBEES": "ITBEES",              # IT Sector (Sec ID: 19084)
    "PHARMABEES": "PHARMABEES",      # Pharma Sector (Sec ID: 4973)
    "BANKBEES": "BANKNIFTY1",        # Bank BeES (Sec ID: 5851)
    "BANKNIFTY1": "BANKNIFTY1",
    "PSUBNKBEES": "PSUBNKBEES",      # PSU Bank Sector (Sec ID: 15032)
    "DEFENCEBEES": "MODEFENCE",      # Defence Sector (Sec ID: 24944)
    "MODEFENCE": "MODEFENCE",
    "GROWWDEFNC": "GROWWDEFNC",
    "INFRABEES": "INFRABEES",        # Infra Sector (Sec ID: 20072)
    "GROWWMETAL": "GROWWMETAL",      # Metal Sector (Sec ID: 760438)
    "METAL": "GROWWMETAL",
    "MOREALTY": "MOREALTY",          # Realty Sector (Sec ID: 23184)
    # Broad Market & Commodities
    "NIFTYBEES": "NIFTYBEES",        # Nifty 50 (Sec ID: 10576)
    "JUNIORBEES": "JUNIORBEES",      # Nifty Next 50 (Sec ID: 10939)
    "MID150BEES": "MID150BEES",      # Midcap 150 (Sec ID: 8506)
    "SMALLCAPBEES": "SMALLCAP",      # Smallcap 250 (Sec ID: 22832)
    "SMALLCAP": "SMALLCAP",
    "MOSMALL250": "MOSMALL250",
    "GOLDBEES": "GOLDBEES",          # Gold (Sec ID: 14428)
    "SILVERBEES": "SILVERBEES",      # Silver (Sec ID: 8080)
}


def get_dhan_security_info(symbol: str) -> Dict[str, str]:
    sec_map = load_security_map()
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    sec_info = sec_map.get(actual_symbol)
    if not sec_info:
        raise ValueError(f"Dhan Security ID not found for symbol '{symbol}' (mapped to '{actual_symbol}')")
    return {
        "symbol": symbol.upper(),
        "actual_symbol": actual_symbol,
        "security_id": str(sec_info["id"]),
        "exchange_segment": str(sec_info.get("segment", "NSE_EQ"))
    }


# =============================================================================
# STATE MANAGEMENT
# =============================================================================

def load_active_positions() -> Dict[str, Dict[str, Any]]:
    if POSITIONS_STATE_FILE.exists():
        try:
            return json.loads(POSITIONS_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_active_positions(positions: Dict[str, Dict[str, Any]]) -> None:
    POSITIONS_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    POSITIONS_STATE_FILE.write_text(json.dumps(positions, indent=2), encoding="utf-8")


def append_order_log(order_record: Dict[str, Any]) -> None:
    ORDER_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    history = []
    if ORDER_LOG_FILE.exists():
        try:
            history = json.loads(ORDER_LOG_FILE.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(order_record)
    ORDER_LOG_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")


# =============================================================================
# DHAN ORDER EXECUTION ENGINE
# =============================================================================

def calculate_quantity(close_price: float, allocation_amount: float = 10000.0, fixed_qty: Optional[int] = None) -> int:
    """
    Calculates order quantity based on fixed allocation amount or explicit quantity.
    """
    if fixed_qty and fixed_qty > 0:
        return fixed_qty
    if close_price <= 0:
        return 1
    qty = int(allocation_amount // close_price)
    return max(1, qty)


def place_dhan_order(
    symbol: str,
    transaction_type: str,  # "BUY" or "SELL"
    quantity: int,
    price: float = 0.0,
    live_trade: bool = False,
    allocation_amount: float = 10000.0
) -> Dict[str, Any]:
    """
    Places an order on Dhan API v2 (or simulates paper trading order).
    
    Dhan API Payload Structure:
    {
      "dhanClientId": "...",
      "correlationId": "...",
      "transactionType": "BUY" | "SELL",
      "exchangeSegment": "NSE_EQ",
      "productType": "CNC",
      "orderType": "MARKET",
      "validity": "DAY",
      "tradingSymbol": "...",
      "securityId": "...",
      "quantity": 10,
      "disclosedQuantity": 0,
      "price": 0.0,
      "triggerPrice": 0.0,
      "afterMarketOrder": false
    }
    """
    sec_info = get_dhan_security_info(symbol)
    correlation_id = f"CHARTINK_{symbol.upper()}_{transaction_type}_{uuid.uuid4().hex[:8]}"

    payload = {
        "dhanClientId": DHAN_CLIENT_ID,
        "correlationId": correlation_id,
        "transactionType": transaction_type.upper(),
        "exchangeSegment": sec_info["exchange_segment"],
        "productType": "CNC",  # Delivery for ETFs
        "orderType": "MARKET",
        "validity": "DAY",
        "tradingSymbol": sec_info["actual_symbol"],
        "securityId": sec_info["security_id"],
        "quantity": int(quantity),
        "disclosedQuantity": 0,
        "price": float(price),
        "triggerPrice": 0.0,
        "afterMarketOrder": False
    }

    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not live_trade:
        # ---------------------------------------------------------------------
        # PAPER TRADING SIMULATION MODE
        # ---------------------------------------------------------------------
        order_response = {
            "mode": "PAPER_TRADING",
            "orderId": f"PAPER_{uuid.uuid4().hex[:10].upper()}",
            "orderStatus": "SUCCESS (SIMULATED)",
            "correlationId": correlation_id,
            "symbol": symbol.upper(),
            "actual_symbol": sec_info["actual_symbol"],
            "securityId": sec_info["security_id"],
            "transactionType": transaction_type.upper(),
            "quantity": quantity,
            "simulatedPrice": price,
            "timestamp": timestamp_str,
            "payload": payload
        }

        # Update active paper positions
        positions = load_active_positions()
        if transaction_type.upper() == "BUY":
            positions[symbol.upper()] = {
                "symbol": symbol.upper(),
                "actual_symbol": sec_info["actual_symbol"],
                "security_id": sec_info["security_id"],
                "entry_date": timestamp_str,
                "entry_price": price,
                "quantity": quantity,
                "status": "OPEN_PAPER_POSITION"
            }
        elif transaction_type.upper() == "SELL" and symbol.upper() in positions:
            del positions[symbol.upper()]
        save_active_positions(positions)

        append_order_log(order_response)
        logging.info(f"[PAPER TRADE] {transaction_type.upper()} {quantity} Qty of {symbol} @ ~INR {price:.2f} (Simulated Order ID: {order_response['orderId']})")
        return order_response

    # -------------------------------------------------------------------------
    # REAL LIVE DHAN API TRADING MODE
    # -------------------------------------------------------------------------
    if not DHAN_CLIENT_ID or not DHAN_ACCESS_TOKEN:
        raise ValueError("DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN must be set in environment for live trading.")

    headers = {
        "access-token": DHAN_ACCESS_TOKEN,
        "client-id": DHAN_CLIENT_ID,
        "Content-Type": "application/json"
    }

    logging.info(f"[LIVE DHAN API ORDER] Sending {transaction_type} request for {symbol} ({quantity} qty)...")

    try:
        resp = requests.post(DHAN_ORDERS_URL, json=payload, headers=headers, timeout=10)
        resp_json = resp.json()

        order_record = {
            "mode": "LIVE_DHAN_API",
            "statusCode": resp.status_code,
            "response": resp_json,
            "timestamp": timestamp_str,
            "payload": payload
        }
        append_order_log(order_record)

        if resp.status_code in [200, 201]:
            logging.info(f"[LIVE DHAN SUCCESS] Order placed for {symbol}: {resp_json}")
            
            # Update position log
            positions = load_active_positions()
            if transaction_type.upper() == "BUY":
                positions[symbol.upper()] = {
                    "symbol": symbol.upper(),
                    "actual_symbol": sec_info["actual_symbol"],
                    "security_id": sec_info["security_id"],
                    "entry_date": timestamp_str,
                    "entry_price": price,
                    "quantity": quantity,
                    "order_id": resp_json.get("orderId"),
                    "status": "OPEN_LIVE_POSITION"
                }
            elif transaction_type.upper() == "SELL" and symbol.upper() in positions:
                del positions[symbol.upper()]
            save_active_positions(positions)
            
            return resp_json
        else:
            logging.error(f"[LIVE DHAN ERROR] Order placement failed for {symbol}: {resp_json}")
            return resp_json

    except Exception as e:
        logging.error(f"[LIVE DHAN EXCEPTION] Failed to execute order for {symbol}: {e}")
        raise e


# =============================================================================
# SCANNER INTEGRATION ENGINE
# =============================================================================

def execute_scanner_signals(
    passed_signals: List[Dict[str, Any]],
    live_trade: bool = False,
    allocation_amount: float = 10000.0,
    fixed_qty: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Takes passed scanner signal objects and executes BUY orders for newly qualified ETFs.
    """
    order_results = []
    active_positions = load_active_positions()

    print("\n" + "=" * 70)
    print(f"AUTOMATED ORDER EXECUTION ENGINE ({'LIVE DHAN API' if live_trade else 'PAPER TRADING MODE'})")
    print("=" * 70)

    if not passed_signals:
        print("No passed scanner signals to execute.")
        return order_results

    for sig in passed_signals:
        symbol = sig["symbol"]
        curr_close = sig["curr_close"]

        if symbol.upper() in active_positions:
            print(f"[-] SKIPPING ORDER for {symbol}: Position already open in active portfolio.")
            continue

        qty = calculate_quantity(curr_close, allocation_amount=allocation_amount, fixed_qty=fixed_qty)
        print(f"[+] PLACING BUY ORDER: {symbol} | Qty: {qty} | Estimated Price: INR {curr_close:.2f} | Mode: {'LIVE' if live_trade else 'PAPER'}")

        try:
            res = place_dhan_order(
                symbol=symbol,
                transaction_type="BUY",
                quantity=qty,
                price=curr_close,
                live_trade=live_trade,
                allocation_amount=allocation_amount
            )
            order_results.append(res)
        except Exception as e:
            print(f"[!] ORDER EXECUTION ERROR for {symbol}: {e}")

    return order_results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Dhan ETF Order Execution Engine")
    parser.add_argument("--live-trade", action="store_true", help="Enable REAL LIVE order placement on Dhan API (Default is Paper Trading)")
    parser.add_argument("--allocation", type=float, default=10000.0, help="Capital allocation per ETF order in INR (Default: 10000)")
    parser.add_argument("--qty", type=int, default=None, help="Fixed order quantity per ETF (Overrides allocation amount)")
    args = parser.parse_args()

    print("Dhan ETF Execution Module initialized.")
    positions = load_active_positions()
    print(f"Current Active Positions ({len(positions)}): {list(positions.keys())}")
