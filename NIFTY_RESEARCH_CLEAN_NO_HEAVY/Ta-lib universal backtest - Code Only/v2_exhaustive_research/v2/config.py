"""V2 configuration — every gate/threshold pre-registered here (docs/11 §10/§30).

METHODOLOGY LABEL (§31): coverage-optimized systematic search.
Not a literal exhaustive Cartesian enumeration (impossible), not beam-300.
Every reduction below is predefined, quantitative, logged, reproducible.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # v2_exhaustive_research/
DATA = ROOT / "data"
REG = ROOT / "registry_v2"
S1 = ROOT / "stage1_results"
STREAMS = ROOT / "streams_v2"
PAIRS = ROOT / "pair_results_v2"
COMBOS = ROOT / "combo_results"
EXITS = ROOT / "exit_results"
VALID = ROOT / "validation"
LOGS = ROOT / "logs"
FOUT = ROOT / "final_outputs_v2"
TLOGS = ROOT / "V2_TRADE_LOGS"
COV = ROOT / "V2_COVERAGE_REPORT"

# session rules (unchanged from spec)
ENTRY_AFTER = 9 * 60 + 19        # entries after 09:19
ENTRY_CUTOFF = 15 * 60           # no new intraday entries after 15:00
SQUAREOFF = 15 * 60 + 19         # exit at 15:19 bar OPEN (flat before 15:20)
MAX_HOLD_POS = 1500              # 4 trading days x 375 1m bars

START_DATE = None               # Full multi-year sample dataset (2021 to 2026)
TFS = list(range(1, 21))         # Every valid timeframe 1m..20m

# Directories
S1_RAW = S1 / "raw"
TLOGS_S1 = TLOGS / "stage1"

# Stage-1 Exhaustive finite-grid specifications
S1_MIN_TRADES = 100               # minimum trades required for qualification
S1_QUAL_WR = 0.50                 # qualification win rate threshold (>=50%)
S1_QUAL_AVG_R = 0.80              # qualification expectancy / avg R threshold (>=0.80)
THRESH_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)   # train-only quantiles

# Exhaustive Exit-engine grids for Stage 1 (Big-Points RR Expansion)
RR_GRID = [1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]
TRAIL_CONFIGS = [
    {"mode": 0, "act_r": 0.0, "dist": 0.0, "name": "fixed"},
    {"mode": 1, "act_r": 1.0, "dist": 1.0, "name": "be_trail_1R_1x"},
    {"mode": 2, "act_r": 1.0, "dist": 1.0, "name": "pure_trail_1R_1x"},
    {"mode": 2, "act_r": 0.75, "dist": 0.75, "name": "pure_trail_075R_075x"},
]
TIME_EXIT_MIN = [20, 40, 60, 120]          # time-based exits (intraday)
EXIT_POOL_MAX = 240              # stratified exit-signal pool across indicators/tfs
EXIT_STAGE_TOP = 600             # entry candidates (gate-passed, score-ordered)

                                 # that receive the full exit grid

# Final hard gates (docs/11 §22/§23)
GATE_INTRA = dict(trades=800, wr=0.60, rr_min=1.0)
GATE_POS = dict(trades=800, wr=0.65, rr_min=1.0, max_hold=MAX_HOLD_POS)
TARGET_INTRA_PTS = (40, 80)
TARGET_POS_PTS = (100, 300)

WF_TRAIN_D, WF_TEST_D, WF_STEP_D = 504, 126, 126
SEED = 20260904

# Stage 2 & Stage 3 Search Configuration Parameters
PAIR_CELLS_PER_SIDE = 5           # Stratified cells per side for dual indicator pairs
COMBO_EXT_CELLS = 3               # Stratified cells for multi-indicator combo extension
COMBO_KEEP_PER_PARENT = 6          # Top instances per structure kept during halving
COMBO_GATE = {"min_trades": 250, "min_expectancy": 0.0, "min_pf": 1.05}  # Statistical gate

