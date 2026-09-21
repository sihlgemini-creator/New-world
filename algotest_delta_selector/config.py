"""
config.py
---------
Centralised configuration for AlgoTest Delta Selector.
Edit this file before running main.py.
"""

# ── AlgoTest Credentials ──────────────────────────────────────────────────────
# Fill your AlgoTest account credentials here
ALGOTEST_PHONE    = "8320238610"
ALGOTEST_PASSWORD = "123"

# ── File Paths ────────────────────────────────────────────────────────────────
from pathlib import Path

BASE_DIR    = Path(__file__).parent
INPUT_FILE  = str(BASE_DIR / 'ramp rider.xlsx')
OUTPUT_FILE = str(BASE_DIR / 'delta_selected_strikes_ramp_rider_fixed.xlsx')
CHECKPOINT_FILE = str(BASE_DIR / 'processed_rows_ramp_rider_fixed.json')
USER_DATA_DIR   = str(BASE_DIR / 'playwright_user_data')

# ── Browser Settings ──────────────────────────────────────────────────────────
HEADLESS  = True     # True = background mode (2x-3x faster, recommended for full runs)
SLOW_MO   = 0        # 0ms delay between actions (maximum speed)

# ── Retry Settings ────────────────────────────────────────────────────────────
RETRY_PER_ROW     = 2       # retries per row on failure
ROW_PAUSE_SECONDS = 0.1     # minimal pause between rows for speed

# ── Delta Targets ─────────────────────────────────────────────────────────────
TARGET_DELTA_070 = 0.70
TARGET_DELTA_030 = 0.30

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE = str(BASE_DIR / 'logs' / 'delta_selector.log')

# ── Backtest Settings ─────────────────────────────────────────────────────────
OPTIONS_DATA_ROOT = "E:/option data"
BACKTEST_INPUT_FILE = str(BASE_DIR / 'delta_selected_strikes_070_030_ramp_rider_FINAL.xlsx')
BACKTEST_OUTPUT_FILE = str(BASE_DIR / 'nifty_credit_spread_backtest_2021_2026.xlsx')

# TSL / TP Parameters (in ₹)
MAX_PLAN_PROFIT = 3000.0          # TP target: Book maximum profit immediately
TSL_ACTIVATION_PROFIT = 2000.0    # TSL activates only after reaching ₹2,000 P&L
TSL_STEP = 100.0                  # Locked profit increases by ₹100 for every additional ₹100 profit
TSL_OFFSET = 1900.0                # Formula: Locked Profit = Current Profit - ₹1,900

# Position Sizing & Transaction Costs
NIFTY_LOT_SIZE = 50               # Standard lot size (or 50/75/25 dynamic)
LOTS_PER_TRADE = 1                # Number of lots per credit spread trade
TRANSACTION_COST_PER_SPREAD = 120.0 # Friction/brokerage/STT per round-trip spread trade (in ₹)


