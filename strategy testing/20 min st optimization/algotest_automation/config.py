# Algotest Simulator Automation - Configuration
# All selectors are in selectors.py; this file holds behavior settings.

# --- input / output ---
INPUT_EXCEL = r"E:\strategy testing\20 min st optimization\signal file of new st settings.xlsx"
INPUT_SHEET = 0                      # sheet name or index
OUTPUT_EXCEL = r"E:\strategy testing\20 min st optimization\algotest_automation\ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx"
PROCESSING_LOG = r"E:\strategy testing\20 min st optimization\algotest_automation\Processing_Log.xlsx"
SUMMARY_TXT = r"E:\strategy testing\20 min st optimization\algotest_automation\Summary_Report.txt"

# --- simulator ---
SIMULATOR_URL = "https://algotest.in/feature/simulator/nifty"
UNDERLYING = "NIFTY"

# --- delta targets (absolute values; PE deltas are negative) ---
SELL_TARGET_DELTA = 0.35
BUY_TARGET_DELTA = 0.15

# --- expiry selection: "nearest" = nearest available expiry with chain data ---
EXPIRY_RULE = "nearest"

# --- browser ---
BROWSER_PROFILE_DIR = r"E:\strategy testing\20 min st optimization\algotest_automation\browser_profile"
HEADLESS = False               # keep False: you log in manually on first run
PAGE_TIMEOUT_MS = 60000
CHAIN_LOAD_TIMEOUT_MS = 30000
PER_SIGNAL_DELAY_S = 1.0       # politeness delay between signals

# --- resume / robustness ---
MAX_RETRIES_PER_SIGNAL = 2
SAVE_EVERY_SIGNAL = True       # write Excel after every processed signal

# --- testing ---
# set to an int (e.g. 3) to process only the first N signals, or None for all
LIMIT_SIGNALS = None
