"""
NIFTY Volume + Technical Indicator Backtest — Configuration
============================================================
Pure rule-based combinatorial backtest. No ML, no train/test split.
ALL data is used for signal generation and backtesting.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent
DATA_DIR   = (ROOT.parent / "data" / "resampled").resolve()
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Data ─────────────────────────────────────────────────────────────────────
START_DATE = "2025-11-03"
TIMEFRAMES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # minutes

def csv_path(tf: int) -> Path:
    return DATA_DIR / f"NIFTY_SPOT_{tf}M_2021_LATEST.csv"

# ── Session Rules ─────────────────────────────────────────────────────────────
ENTRY_AFTER_MIN  = 9 * 60 + 19    # 09:19
ENTRY_CUTOFF_MIN = 15 * 60        # 15:00 — no new entries after this
SQUAREOFF_MIN    = 15 * 60 + 15   # 15:15 force close

# ── Cost Model ────────────────────────────────────────────────────────────────
SLIPPAGE_PTS  = 1.0
BROKERAGE_PTS = 1.0
ROUND_TRIP    = (SLIPPAGE_PTS + BROKERAGE_PTS) * 2   # per complete trade

# ── Indicator Parameter Grid ──────────────────────────────────────────────────
ATR_PERIOD    = 14
RSI_PERIOD    = 14
MACD_FAST, MACD_SLOW, MACD_SIG = 12, 26, 9
BB_PERIOD, BB_STD = 20, 2.0
EMA_FAST, EMA_SLOW = 9, 21
ADX_PERIOD    = 14
MFI_PERIOD    = 14
CMF_PERIOD    = 20
VWAP_STD_MULT = [1.0, 2.0]
VOL_MA_PERIOD = 20          # for relative volume baseline

# ── Backtest Sweep Grid ───────────────────────────────────────────────────────
RR_GRID   = [1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
SL_ATR_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]   # ATR multiplier for SL

# Relative-volume filter values to test
RVOL_FILTER_GRID = [0.0, 0.8, 1.0, 1.2, 1.5]   # 0.0 = no filter

# ── Minimum Trade Filter ──────────────────────────────────────────────────────
MIN_TRADES = 30    # discard combos with fewer trades

# ── Top-N results to keep per timeframe ──────────────────────────────────────
TOP_N = 20
