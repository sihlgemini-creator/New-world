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
INPUT_FILE  = r'E:\strategy testing\20 min st optimization\signal file of new st settings.xlsx'
OUTPUT_FILE = str(BASE_DIR / 'ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx')
CHECKPOINT_FILE = str(BASE_DIR / 'processed_rows_new_st.json')
USER_DATA_DIR   = r'E:\strategy testing\20 min st optimization\algotest_automation\browser_profile'  # fresh logged-in session
START_DATE      = None        # process all signals (2021 onwards)

# ── Browser Settings ──────────────────────────────────────────────────────────
HEADLESS  = False    # False = visible browser (recommended for first run)
SLOW_MO   = 0        # 0ms for maximum speed

# ── Retry Settings ────────────────────────────────────────────────────────────
RETRY_PER_ROW     = 2       # retries per row on failure
ROW_PAUSE_SECONDS = 0.2     # minimal pause between rows

# ── Delta Targets ─────────────────────────────────────────────────────────────
# New spec: SELL leg closest to |0.35|, BUY (protection) leg closest to |0.15|
TARGET_SELL_DELTA = 0.35
TARGET_BUY_DELTA  = 0.15

# Signal mapping (new spec): BUY signal -> PE credit spread, SELL -> CE credit spread
DIRECTION_TO_OPTION_TYPE = {'BUY': 'PE', 'SELL': 'CE'}

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE = str(BASE_DIR / 'logs' / 'delta_selector.log')

