"""Strategy thresholds — single source of truth (mirrors the strategy doc)."""

# --- Trigger (armed immediately at the confirmation boundary) ---
TRIGGER_DROP_POINTS = 3.00        # TriggerTarget = InitialSpread - 3.00
TRIGGER_EXPIRY_SECONDS = 3600     # armed pair expires after 1 hour
BASE_DELTA = 0.35                 # base (short) leg target delta
HEDGE_DELTA = 0.15                # hedge (long) leg target delta

# --- Signal confirmation ---
PENDING_ST_MAX_CANDLES = 4        # opposite completed-10M closes C1..C4 discard

# --- Section 5.3 strike selection ---
SHORT_PREMIUM_TARGET = 85.0       # short leg premium target
SPREAD_BAND = (37.0, 45.0)        # acceptable spread value band
HEDGE_DISTANCE = 200              # default short->long strike distance (points)
HEDGE_DISTANCE_WIDE = 250         # distance when spread value lands below band

# --- Passive-leg exits ---
TP_FACTOR = 0.9960                # TP when spread falls to entry * 0.9960
SL_FACTOR = 1.0025                # SL when spread rises to entry * 1.0025

# --- 15M Hawkes gate at trigger time ---
HAWKES_BLOCK_LEVEL = 3.0          # intensity at/above this BLOCKS the trigger
HAWKES_EVENT_RANGE_K = 0.6        # 15M bar counts as event if range > k * mean range
HAWKES_MU = 0.3                   # baseline intensity
HAWKES_ALPHA = 1.0                # jump size per event
HAWKES_BETA = 0.5                 # decay per bar

# --- Kelly sizing ---
KELLY_CAP = 0.05                  # hard cap on the risked equity fraction
DEFAULT_WIN_RATE = 0.5            # prior when no trade history
DEFAULT_PAYOFF = 1.0              # prior avg-win/avg-loss ratio
LOT_SIZE = 75                     # NIFTY lot size

# --- Directional (bull/bear) trade mapping ---
# BULL confirmation -> PASSIVE credit spread (TP/SL managed leg).
# BEAR confirmation -> DIRECTIONAL spread; exits only on opposite confirmed
# signal or 15:15 IST. Documented mapping, configurable here if the desk
# decides otherwise.
