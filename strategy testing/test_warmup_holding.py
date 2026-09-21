"""Smoke test for timeframe-aware warmup and min 8-bar holding."""
import xauusd_hawkes_two_phase_optimization as mod

mod.TIMEFRAMES = ['5m', '15m']
mod.PARAM_RANGES = {
    'K': [1.5, 2.5],
    'VOL_MULTIPLIER': [1.0, 2.0],
    'DECAY': [0.8, 0.95],
}
mod.TF_ROLLING_WINDOWS = {tf: [10, 20] for tf in mod.TIMEFRAMES}
mod.TF_NORM_WINDOWS = {tf: [100, 200] for tf in mod.TIMEFRAMES}
mod.TF_VOL_MEAN_WINDOWS = {tf: [50, 100] for tf in mod.TIMEFRAMES}
mod.THRESHOLDS = [2.50, 2.75]
mod.HOLDING_PERIODS = [8, 10]
mod.MIN_TRADES = 10
mod.TOP_N = 4

config = mod.run_phase1()
if config is None:
    print('PHASE 1 FAILED')
    exit(1)

mod.run_phase2(config)
print('SMOKE TEST PASSED')
