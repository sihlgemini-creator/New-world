#!/usr/bin/env python3
"""
excel_signal_logger.py
========================================================================================
Asynchronous Excel & CSV Event Logger for 5 Lakh ETF Automation.
Replicating Bull Bear Automation's excel_signal_logger.py.

Appends live signals, regime changes, order fills, and equity curve updates to:
1. `ETF_Live_Signals_Master.xlsx` (With colored formatting for BUY, SELL, & Regime)
2. `ETF_Live_Ticks.csv` (High-speed asynchronous tick store)
========================================================================================
"""

import os
import queue
import threading
import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from config import ROOT, EXCEL_SIGNAL_LOG, CSV_TICK_LOG

logger = logging.getLogger("ExcelSignalLogger")

COLUMNS = [
    "Timestamp",
    "Event_ID",
    "Action",
    "Target_Regime",
    "Current_Position",
    "Symbol",
    "Order_Type",
    "Order_Price",
    "Executed_Qty",
    "Total_Value_INR",
    "Reason",
    "Portfolio_Capital_INR"
]

class ETFExcelSignalLogger:
    def __init__(self):
        self.log_queue = queue.Queue(maxsize=5000)
        self._lock = threading.Lock()
        self._init_excel_file()
        
        self.worker_thread = threading.Thread(target=self._worker_loop, name="ExcelLoggerWorker", daemon=True)
        self.worker_thread.start()

    def _init_excel_file(self):
        with self._lock:
            if not os.path.exists(EXCEL_SIGNAL_LOG):
                wb = openpyxl.Workbook()
                ws = wb.active
                ws.title = "Live_Trade_Signals"
                ws.append(COLUMNS)
                
                header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
                header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
                
                for col_idx in range(1, len(COLUMNS) + 1):
                    cell = ws.cell(row=1, column=col_idx)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center")
                    
                wb.save(EXCEL_SIGNAL_LOG)

    def log_signal(self, event_dict: dict):
        self.log_queue.put(event_dict)

    def _worker_loop(self):
        while True:
            try:
                event = self.log_queue.get()
                self._append_to_excel(event)
                self.log_queue.task_done()
            except Exception as e:
                logger.error(f"[!] Excel Logger Error: {e}")

    def _append_to_excel(self, event: dict):
        with self._lock:
            try:
                wb = openpyxl.load_workbook(EXCEL_SIGNAL_LOG)
                ws = wb["Live_Trade_Signals"]
                
                price = float(event.get("order_price", 0.0))
                qty = int(event.get("quantity", 0))
                total_val = round(price * qty, 2)
                
                row_vals = [
                    event.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    event.get("event_id", ""),
                    event.get("action", ""),
                    event.get("target_regime", ""),
                    event.get("current_position", ""),
                    event.get("order_symbol", ""),
                    event.get("order_type", ""),
                    price,
                    qty,
                    total_val,
                    event.get("reason", ""),
                    round(float(event.get("current_capital", 500000.0)), 2)
                ]
                ws.append(row_vals)
                
                # Format newly appended row
                last_row = ws.max_row
                action = event.get("action", "")
                
                green_fill = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
                red_fill   = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
                
                for col_idx in range(1, len(COLUMNS) + 1):
                    cell = ws.cell(row=last_row, column=col_idx)
                    cell.font = Font(name="Calibri", size=10)
                    if "ENTER" in action:
                        cell.fill = green_fill
                    elif "EXIT" in action:
                        cell.fill = red_fill
                        
                wb.save(EXCEL_SIGNAL_LOG)
            except Exception as e:
                logger.error(f"[!] Failed writing to Excel: {e}")
