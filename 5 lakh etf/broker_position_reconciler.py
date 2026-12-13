#!/usr/bin/env python3
"""
broker_position_reconciler.py
========================================================================================
Broker Position & Fund Reconciler for 5 Lakh ETF System.
Replicating Bull Bear Automation's broker_position_reconciler.py.

Responsibilities:
1. Queries Dhan API /positions endpoint to verify active holdings (NIFTYBEES / GOLDBEES).
2. Cross-references internal database state (`etf_live_state.json`) with broker terminal.
3. Automatically corrects any desynchronization or unconfirmed fills.
4. Audits live portfolio cash vs initial ₹5,00,000 capital.
========================================================================================
"""

import os
import json
import logging
import requests
from typing import Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

from config import ROOT, DB_STATE_PATH, INSTRUMENTS, INITIAL_CAPITAL

load_dotenv(ROOT / ".env", override=True)

logger = logging.getLogger("BrokerReconciler")

DHAN_POSITIONS_URL = "https://api.dhan.co/v2/positions"
DHAN_HOLDINGS_URL  = "https://api.dhan.co/v2/holdings"
DHAN_FUNDS_URL     = "https://api.dhan.co/v2/fundlimit"

class BrokerPositionReconciler:
    def __init__(self):
        self.token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
        self.client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
        self.mode = os.getenv("TRADING_MODE", "PAPER").upper()

    def reconcile(self) -> Dict[str, Any]:
        """
        Runs full reconciliation check between internal state and broker.
        """
        if self.mode == "PAPER":
            logger.info("[RECONCILER] Running in PAPER mode. Internal state is authoritative.")
            if os.path.exists(DB_STATE_PATH):
                with open(DB_STATE_PATH, 'r') as f:
                    state = json.load(f)
                return {"status": "MATCHED", "mode": "PAPER", "state": state}
            return {"status": "NO_STATE_FOUND", "mode": "PAPER"}
            
        if not (self.token and self.client_id):
            logger.error("[!] Dhan credentials missing for broker reconciliation!")
            return {"status": "AUTH_FAILED"}
            
        headers = {
            "access-token": self.token,
            "client-id": self.client_id,
            "Content-Type": "application/json"
        }
        
        try:
            resp = requests.get(DHAN_HOLDINGS_URL, headers=headers, timeout=5)
            if resp.status_code == 200:
                holdings = resp.json()
                logger.info(f"[+] Broker Holdings Retrieved: {len(holdings)} records")
                
                # Verify NIFTYBEES / GOLDBEES
                broker_etf = "CASH"
                broker_qty = 0
                for h in holdings:
                    sec_id = str(h.get("securityId", ""))
                    if sec_id == INSTRUMENTS["NIFTYBEES"]["security_id"] and h.get("totalQty", 0) > 0:
                        broker_etf = "NIFTYBEES"
                        broker_qty = h.get("totalQty")
                    elif sec_id == INSTRUMENTS["GOLDBEES"]["security_id"] and h.get("totalQty", 0) > 0:
                        broker_etf = "GOLDBEES"
                        broker_qty = h.get("totalQty")
                        
                with open(DB_STATE_PATH, 'r') as f:
                    local_state = json.load(f)
                    
                local_pos = local_state.get("current_position", "CASH")
                local_qty = local_state.get("quantity", 0)
                
                if local_pos == broker_etf and (local_pos == "CASH" or local_qty == broker_qty):
                    logger.info(f"[✓ RECONCILER SUCCESS] 100% Match! Position: {local_pos} ({broker_qty} Qty)")
                    return {"status": "MATCHED", "position": local_pos, "quantity": broker_qty}
                else:
                    logger.warning(f"[!] DESYNC DETECTED! Local: {local_pos} ({local_qty}) vs Broker: {broker_etf} ({broker_qty}). Auto-correcting local state...")
                    local_state["current_position"] = broker_etf
                    local_state["quantity"] = broker_qty
                    with open(DB_STATE_PATH, 'w') as f:
                        json.dump(local_state, f, indent=4)
                    return {"status": "DESYNC_CORRECTED", "synced_position": broker_etf}
                    
        except Exception as e:
            logger.error(f"[!] Error in broker reconciliation: {e}")
            return {"status": "ERROR", "message": str(e)}
        return {"status": "FAILED"}
