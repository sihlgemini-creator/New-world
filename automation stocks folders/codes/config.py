import os

TARGET_TF_NAME = "4h"
TARGET_TF_MINUTES = 240

TIMEFRAMES = {
    TARGET_TF_NAME: TARGET_TF_MINUTES
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. MARKET SESSION CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
TIMEZONE = "Asia/Kolkata"
MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"

# ─────────────────────────────────────────────────────────────────────────────
# 3. ENGINE PERFORMANCE & MODES
# ─────────────────────────────────────────────────────────────────────────────
MAX_CONVERSION_WORKERS = 8
CANDLE_CLOSE_DELAY_SECONDS = 2
CONVERSION_DELAY_SECONDS = 30
LIVE_BATCH_SIZE = 50
END_OF_DAY_PARTIAL_BAR_MODE = "KEEP"  # "KEEP" or "DROP"

# ─────────────────────────────────────────────────────────────────────────────
# 4. PATHS CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKET_DATA_DIR = os.path.join(BASE_DIR, "market_data")

BASE_INTERVAL = "15m"
BASE_INTERVAL_MINUTES = 15
MASTER_15M_DIR = os.path.join(MARKET_DATA_DIR, "master_15m")
REPORTS_DIR = os.path.join(MARKET_DATA_DIR, "reports")
LOGS_DIR = os.path.join(MARKET_DATA_DIR, "logs")
STATE_DIR = os.path.join(MARKET_DATA_DIR, "state")
STATE_FILE = os.path.join(STATE_DIR, "engine_state.json")

# Input files in base directory
SYMBOLS_FILE_CSV = os.path.join(BASE_DIR, "nifty500_symbols.csv")
SYMBOLS_FILE_XLSX = os.path.join(BASE_DIR, "nifty500_symbols.xlsx")

SQL_DATABASE_PATH = os.path.join(MARKET_DATA_DIR, "market_data.duckdb")
MASTER_15M_SCHEMA = "master_15m"
TARGET_4H_SCHEMA = "tf_4h"

# Ensure critical directories exist
for directory in [MASTER_15M_DIR, REPORTS_DIR, LOGS_DIR, STATE_DIR]:
    os.makedirs(directory, exist_ok=True)
    for tf in TIMEFRAMES.keys():
        os.makedirs(os.path.join(MARKET_DATA_DIR, tf), exist_ok=True)
