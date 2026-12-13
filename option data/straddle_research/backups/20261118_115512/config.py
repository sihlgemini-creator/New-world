"""Central configuration for the NIFTY ATM straddle historical research project."""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT.parent                 # e:\option data
CACHE_DIR = PROJECT_ROOT / "cache"              # per-day parquet
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"

YEARS = [2021, 2022, 2023, 2024, 2025, 2026]

# Spot data availability: real spot only exists for these years (1m resampled files)
SPOT_CSV = DATA_ROOT / "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M" / "NIFTY_SPOT_1M_2024_2026.csv"
SPOT_YEARS = {2024, 2025, 2026}

# ---- Session ----------------------------------------------------------------
SESSION_OPEN = "09:15"
SESSION_CLOSE = "15:30"

# ---- ATM selection ----------------------------------------------------------
STRIKE_INTERVAL = 50

# ---- Decay / expansion thresholds -------------------------------------------
DECAY_THRESHOLDS = [5, 10, 15, 20, 25, 30, 40, 50]
EXPANSION_THRESHOLDS = [5, 10, 15, 20, 25, 30, 40, 50]

# ---- Time checkpoints --------------------------------------------------------
CHECKPOINTS = ["09:15", "09:30", "10:00", "10:30", "11:00", "11:30", "12:00",
               "12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:15"]

# ---- Opening premium buckets (configurable) ----------------------------------
PREMIUM_BUCKETS = [0, 60, 80, 100, 120, 140, 160, 180, 200, float("inf")]

# ---- Directional classification thresholds -----------------------------------
DIR_ABS_MOVE_PCT = 0.6      # |open-to-close| % for strong directional
DIR_EFFICIENCY = 0.55       # |close-open| / range
RV_HIGH_PCT = 1.2           # realized vol (range/open*100) thresholds
RV_LOW_PCT = 0.55

# ---- Expiry regimes -----------------------------------------------------------
# Thursday weekly regime until this date; Tuesday regime from Sep-2025 revision.
TUESDAY_REGIME_START = "2025-09-01"

for _d in (CACHE_DIR, OUTPUT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
