"""Quick smoke test for the two-phase Hawkes pipeline.
Uses only three timeframes and a tiny parameter grid.
"""
import sys
import xauusd_hawkes_two_phase_optimization as mod

# Reduce scope for a fast smoke test
mod.TIMEFRAMES = ['1m', '5m', '15m']
mod.PARAM_RANGES = {
    'K': [1.5, 2.0],
    'VOL_MULTIPLIER': [1.5, 2.0],
    'DECAY': [0.80, 0.95],
}
mod.TF_ROLLING_WINDOWS = {tf: [10, 20] for tf in mod.TIMEFRAMES}
mod.TF_NORM_WINDOWS = {tf: [100, 200] for tf in mod.TIMEFRAMES}
mod.TF_VOL_MEAN_WINDOWS = {tf: [100, 200] for tf in mod.TIMEFRAMES}
mod.THRESHOLDS = [2.50]
mod.HOLDING_PERIODS = [10]
mod.MIN_TRADES = 10
mod.TOP_N = 5
mod.WARMUP_CANDLES = 500

config = mod.run_phase1()
if config is None:
    print('PHASE 1 FAILED')
    sys.exit(1)

mod.run_phase2(config)
print('SMOKE TEST PASSED')
