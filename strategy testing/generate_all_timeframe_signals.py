"""
Generate final Hawkes signals and backtest accuracy for ALL timeframes
using each timeframe's own best configuration from Phase 1.

This skips Phase 1 optimization and reuses the saved best configs.
"""
import xauusd_hawkes_two_phase_optimization as mod

mod.generate_all_timeframe_final_results()
print("All timeframe final signals generated.")
