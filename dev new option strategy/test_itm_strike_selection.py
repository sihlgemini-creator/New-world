"""Validation tests for the corrected ITM protective strike selection
(requirements 12, 7, 8 and 11 of the ITM correction spec)."""

import logging

from nifty_exhaustive_optimizer import (
    compute_itm_strike,
    CONFIG,
    ALLOWED_ITM_DISTANCES,
    MAX_ITM_DISTANCE,
)

logging.getLogger("ExhaustiveBacktest").setLevel(logging.CRITICAL)  # silence expected warnings

passed = failed = 0

def check(name, actual, expected):
    global passed, failed
    ok = actual == expected
    passed += ok
    failed += (not ok)
    print(f"{'PASS' if ok else 'FAIL'} | {name}: got {actual!r}, expected {expected!r}")

# --- Required Example 1: LONG, ATM = 24000 ---------------------------------
check("Ex1 LONG ATM=24000 itm=500  -> 24500 PE",
      compute_itm_strike(24000, "LONG", 500), 24500)
check("Ex1 LONG ATM=24000 itm=1000 -> 25000 PE",
      compute_itm_strike(24000, "LONG", 1000), 25000)

# --- Required Example 2: SHORT, ATM = 24000 --------------------------------
check("Ex2 SHORT ATM=24000 itm=500  -> 23500 CE",
      compute_itm_strike(24000, "SHORT", 500), 23500)
check("Ex2 SHORT ATM=24000 itm=1000 -> 23000 CE",
      compute_itm_strike(24000, "SHORT", 1000), 23000)

# --- Required Example 3: LONG, ATM = 24500 ---------------------------------
check("Ex3 LONG ATM=24500 itm=500  -> 25000 PE",
      compute_itm_strike(24500, "LONG", 500), 25000)
check("Ex3 LONG ATM=24500 itm=1000 -> 25500 PE",
      compute_itm_strike(24500, "LONG", 1000), 25500)

# --- Required Example 4: SHORT, ATM = 24500 --------------------------------
check("Ex4 SHORT ATM=24500 itm=500  -> 24000 CE",
      compute_itm_strike(24500, "SHORT", 500), 24000)
check("Ex4 SHORT ATM=24500 itm=1000 -> 23500 CE",
      compute_itm_strike(24500, "SHORT", 1000), 23500)

# --- Spec section 1/5: only 500 and 1000 are allowed distances -------------
check("CONFIG itm_distances == [500, 1000]", CONFIG["itm_distances"], [500, 1000])
for d in [100, 200, 300, 400, 600, 700, 800, 900]:
    check(f"distance {d} rejected", compute_itm_strike(24000, "LONG", d), None)

# --- Spec section 8: nothing above 1000 ------------------------------------
check("distance 1500 rejected", compute_itm_strike(24000, "LONG", 1500), None)
check("MAX_ITM_DISTANCE == 1000", MAX_ITM_DISTANCE, 1000)

# --- Spec section 11: direction + distance validation ----------------------
for dist in ALLOWED_ITM_DISTANCES:
    s = compute_itm_strike(24000, "LONG", dist)
    check(f"LONG dist={dist}: above ATM", s > 24000, True)
    check(f"LONG dist={dist}: |s-ATM| in [500,1000]", abs(s - 24000) in [500, 1000], True)
    s = compute_itm_strike(24000, "SHORT", dist)
    check(f"SHORT dist={dist}: below ATM", s < 24000, True)
    check(f"SHORT dist={dist}: |s-ATM| in [500,1000]", abs(s - 24000) in [500, 1000], True)

# Invalid signal rejected
check("unknown signal rejected", compute_itm_strike(24000, "UP", 500), None)

# --- Spec section 10: configuration count ----------------------------------
n_cfg = (len(CONFIG["itm_distances"]) * len(CONFIG["tp_grid"])
         * len(CONFIG["sl_grid"]) * 3)
check("theoretical configs per signal (3 expiries) == 864", n_cfg, 864)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
