import os
import glob

# Capital and Position Sizing
INITIAL_CAPITAL = 100000
LOT_SIZE = 1  # 1 Lot exactly for all NIFTY trades
NIFTY_LOT_MULTIPLIER = 50  # 1 lot = 50 qty in NIFTY options/spot

# Trading Hours
SIGNAL_START_TIME = "09:19" # No signals accepted before this
TRADING_START_TIME = "09:20" # First entry possible
TRADING_END_TIME = "15:15"  # Square off time for Intraday
SESSION_END_TIME = "15:30"
NO_EXIT_TIME = "09:15" # No exits allowed right at open

# Brokerage/Slippage (per leg)
BROKERAGE_PER_ORDER = 20  # ₹20 flat
SLIPPAGE_POINTS = 1.0  # 1 point slippage + STT/taxes approximation

# Risk-Free Rate for Sharpe
RISK_FREE_RATE = 0.05 # 5% annual

# Parameter Optimization Grids
DEFAULT_LENGTHS = [7, 14, 20, 50, 100]
DEFAULT_MULTIPLIERS = [1.5, 2.0, 3.0]
DEFAULT_FAST_SLOW = [(5, 20), (12, 26), (20, 50)]
DEFAULT_SIGNAL = [9, 14]

# TP/SL Points (Fixed Exits)
TP_POINTS_LIST = [10, 20, 30, 40, 50, 80, 100]
SL_POINTS_LIST = [10, 15, 20, 30, 40, 50]

# Risk-Reward Ratios
RR_RATIOS = [1.0, 1.5, 2.0, 2.5, 3.0]
RR_SL_POINTS = [20, 30, 40]

# Same Candle TP/SL assumption
ASSUME_SL_FIRST_IN_SAME_CANDLE = True

# NEW Separate Output Directory
RESULTS_DIR = "results_full_history"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR, exist_ok=True)

TRADE_LOGS_DIR = os.path.join(RESULTS_DIR, "full_history_trade_logs")
if not os.path.exists(TRADE_LOGS_DIR):
    os.makedirs(TRADE_LOGS_DIR, exist_ok=True)

def get_data_files(data_dir="."):
    """Finds all CSV and Excel files in the given directory that might be NIFTY data."""
    files = {}
    for ext in ("*.csv", "*.xlsx"):
        for f in glob.glob(os.path.join(data_dir, ext)):
            base = os.path.basename(f).lower()
            if "nifty" in base:
                tf = "Unknown"
                if "1m" in base: tf = "1m"
                elif "2m" in base: tf = "2m"
                elif "3m" in base: tf = "3m"
                elif "5m" in base: tf = "5m"
                elif "10m" in base: tf = "10m"
                elif "15m" in base: tf = "15m"
                files[tf if tf != "Unknown" else base] = f
    return files
