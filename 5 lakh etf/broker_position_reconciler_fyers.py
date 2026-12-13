"""
broker_position_reconciler_fyers.py
========================================================================================
Broker Position & Holdings Reconciler for 5 Lakh ETF System via Fyers API.
Audits live portfolio holdings and internal JSON state against Fyers account.
========================================================================================
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

from config import ROOT, DB_STATE_PATH, FYERS_INSTRUMENTS, INITIAL_CAPITAL

load_dotenv(ROOT / ".env", override=True)

logger = logging.getLogger("FyersBrokerReconciler")

class FyersBrokerPositionReconciler:
    def __init__(self):
        self.app_id = os.getenv("FYERS_APP_ID", "").strip()
        self.access_token = os.getenv("FYERS_ACCESS_TOKEN", "").strip()
        self.mode = os.getenv("TRADING_MODE", "PAPER").upper()
        self.fyers = None
        self._init_client()

    def _init_client(self):
        if self.mode == "LIVE" and self.app_id and self.access_token:
            try:
                from fyers_apiv3 import fyersModel
                auth_token = f"{self.app_id}:{self.access_token}" if ":" not in self.access_token else self.access_token
                self.fyers = fyersModel.FyersModel(
                    client_id=self.app_id,
                    token=auth_token,
                    is_async=False,
                    log_path=str(ROOT / "logs")
                )
            except Exception as e:
                logger.error(f"[!] Error creating Fyers reconciler client: {e}")

    def reconcile(self) -> Dict[str, Any]:
        """
        Runs reconciliation check between internal state file and Fyers holdings/positions.
        """
        if self.mode == "PAPER":
            logger.info("[FYERS RECONCILER] Running in PAPER mode. Local state is authoritative.")
            if os.path.exists(DB_STATE_PATH):
                with open(DB_STATE_PATH, 'r') as f:
                    state = json.load(f)
                return {"status": "MATCHED", "mode": "PAPER", "broker": "FYERS", "state": state}
            return {"status": "NO_STATE_FOUND", "mode": "PAPER", "broker": "FYERS"}

        if not self.fyers:
            self._init_client()

        if not self.fyers:
            logger.error("[!] Fyers credentials missing or client unavailable for reconciliation!")
            return {"status": "AUTH_FAILED", "broker": "FYERS"}

        try:
            holdings_resp = self.fyers.holdings()
            if holdings_resp.get("s") != "ok":
                logger.error(f"[!] Fyers holdings API response failed: {holdings_resp}")
                return {"status": "API_ERROR", "response": holdings_resp}

            holdings = holdings_resp.get("holdings", [])
            logger.info(f"[+] Fyers Holdings Retrieved: {len(holdings)} records")

            broker_etf = "CASH"
            broker_qty = 0

            nifty_sym = FYERS_INSTRUMENTS["NIFTYBEES"]["symbol"]
            gold_sym = FYERS_INSTRUMENTS["GOLDBEES"]["symbol"]

            for h in holdings:
                sym = h.get("symbol", "")
                qty = h.get("holdingType", 0) or h.get("total_qty", 0) or h.get("quantity", 0)
                if sym == nifty_sym and qty > 0:
                    broker_etf = "NIFTYBEES"
                    broker_qty = int(qty)
                elif sym == gold_sym and qty > 0:
                    broker_etf = "GOLDBEES"
                    broker_qty = int(qty)

            local_state = {}
            if os.path.exists(DB_STATE_PATH):
                with open(DB_STATE_PATH, 'r') as f:
                    local_state = json.load(f)

            local_pos = local_state.get("current_position", "CASH")
            local_qty = local_state.get("quantity", 0)

            if local_pos == broker_etf and (local_pos == "CASH" or local_qty == broker_qty):
                logger.info(f"[✓ FYERS RECONCILER SUCCESS] 100% Match! Position: {local_pos} ({broker_qty} Qty)")
                return {"status": "MATCHED", "broker": "FYERS", "position": local_pos, "quantity": broker_qty}
            else:
                logger.warning(f"[!] DESYNC DETECTED! Local: {local_pos} ({local_qty}) vs Fyers: {broker_etf} ({broker_qty}). Auto-correcting local state...")
                local_state["current_position"] = broker_etf
                local_state["quantity"] = broker_qty
                with open(DB_STATE_PATH, 'w') as f:
                    json.dump(local_state, f, indent=4)
                return {"status": "DESYNC_CORRECTED", "broker": "FYERS", "synced_position": broker_etf, "quantity": broker_qty}

        except Exception as e:
            logger.error(f"[!] Exception during Fyers broker reconciliation: {e}", exc_info=True)
            return {"status": "ERROR", "broker": "FYERS", "message": str(e)}
