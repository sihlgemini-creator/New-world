import os
import glob

# Capital and Position Sizing
INITIAL_CAPITAL = 100000
LOT_SIZE = 1  # 1 Lot exactly for all NIFTY trades
NIFTY_LOT_MULTIPLIER = 50  # 1 lot = 50 qty in NIFTY options, though for spot points, we might just trade 1 unit. Wait, the user asked for: "(exit_price - entry_price) × lot_quantity", where "use exactly 1 NIFTY LOT... do not optimize lot size... comparisons must use exactly one lot." 1 NIFTY lot is usually 50 shares (or 25 soon, but traditionally 50 or 75). Let's define the multiplier as 50.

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
RR_SL_POINTS = [20, 30, 40]  # Base SL to calculate RR from

# Same Candle TP/SL assumption
# If True, conservative approach: hit SL first
ASSUME_SL_FIRST_IN_SAME_CANDLE = True

# Results Directory
RESULTS_DIR = "results"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# Data discovery
def get_data_files(data_dir="."):
    """Finds all CSV and Excel files in the given directory that might be NIFTY data."""
    files = {}
    for ext in ("*.csv", "*.xlsx"):
        for f in glob.glob(os.path.join(data_dir, ext)):
            base = os.path.basename(f).lower()
            if "nifty" in base:
                # Try to extract timeframe from filename (e.g. 1m, 5m, 15m)
                tf = "Unknown"
                if "1m" in base: tf = "1m"
                elif "2m" in base: tf = "2m"
                elif "3m" in base: tf = "3m"
                elif "5m" in base: tf = "5m"
                elif "10m" in base: tf = "10m"
                elif "15m" in base: tf = "15m"
                
                # if not found, just use the whole name or something
                files[tf if tf != "Unknown" else base] = f
    return files
