"""
Analyze optimization results with a minimum holding-period constraint.
Uses the already-saved ALL_OPTIMIZATION_RESULTS.csv from Phase 1.
"""
import os
import json
import pandas as pd
import xauusd_hawkes_two_phase_optimization as mod

RESULTS_CSV = os.path.join(
    mod.PHASE1_DIR, 'ALL_OPTIMIZATION_RESULTS.csv'
)
OUTPUT_DIR = os.path.join(mod.OUTPUT_ROOT, 'MIN_HOLDING_ANALYSIS')
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(RESULTS_CSV)

# Only valid configs with enough trades
valid = df[(df['status'] == 'OK') & (df['trade_count'] >= mod.MIN_TRADES)].copy()


def analyze_min_holding(min_hold):
    """Find best config per timeframe and overall best with holding >= min_hold."""
    subset = valid[valid['holding_bars'] >= min_hold].copy()
    if subset.empty:
        print(f"No valid configs with holding >= {min_hold}")
        return None

    # Best per timeframe
    best_per_tf = subset.loc[subset.groupby('timeframe')['score'].idxmax()].copy()
    best_per_tf = best_per_tf.sort_values('score', ascending=False)

    # Overall best
    overall = best_per_tf.iloc[0]

    print(f"\n{'='*60}")
    print(f"MINIMUM HOLDING = {min_hold} BARS")
    print(f"{'='*60}")
    print(f"\nBest per timeframe (ranked by score):")
    for _, row in best_per_tf.iterrows():
        print(
            f"{row['timeframe']:>3}: score={row['score']:>8.4f} | "
            f"K={row['K']}, VOL={row['VOL_MULTIPLIER']}, ROLL={int(row['ROLLING_WINDOW'])}, "
            f"DECAY={row['DECAY']}, NORM={int(row['NORM_WINDOW'])}, VM={int(row['VOL_MEAN_WINDOW'])} | "
            f"thr={row['threshold']}, hold={int(row['holding_bars'])} | "
            f"trades={int(row['trade_count'])}, WR={row['win_rate']:.2%}, "
            f"PF={row['profit_factor']:.3f}, Sharpe={row['sharpe']:.3f}, DD={row['max_drawdown']:.2f}%"
        )

    print(f"\nOVERALL BEST: {overall['timeframe']}")
    print(f"  Score: {overall['score']:.4f}")
    print(f"  K={overall['K']}, VOL={overall['VOL_MULTIPLIER']}, ROLL={int(overall['ROLLING_WINDOW'])}, "
          f"DECAY={overall['DECAY']}, NORM={int(overall['NORM_WINDOW'])}, VM={int(overall['VOL_MEAN_WINDOW'])}")
    print(f"  Threshold={overall['threshold']}, Holding={int(overall['holding_bars'])} bars")
    print(f"  Trades={int(overall['trade_count'])}, Win Rate={overall['win_rate']:.2%}, "
          f"PF={overall['profit_factor']:.3f}, Sharpe={overall['sharpe']:.3f}, "
          f"Max DD={overall['max_drawdown']:.2f}%")

    # Save summary
    best_per_tf.to_csv(
        os.path.join(OUTPUT_DIR, f'BEST_PER_TIMEFRAME_MIN_HOLD_{min_hold}.csv'),
        index=False
    )

    return overall, best_per_tf


# Run for 8 and 10 bars
for min_hold in [8, 10]:
    result = analyze_min_holding(min_hold)
    if result is None:
        continue
    overall, _ = result

    # Generate final signals for the overall best config under this constraint
    tf_name = overall['timeframe']
    config = {
        'timeframe': tf_name,
        'tf_minutes': overall['tf_minutes'],
        'K': overall['K'],
        'VOL_MULTIPLIER': overall['VOL_MULTIPLIER'],
        'ROLLING_WINDOW': int(overall['ROLLING_WINDOW']),
        'DECAY': overall['DECAY'],
        'NORM_WINDOW': int(overall['NORM_WINDOW']),
        'VOL_MEAN_WINDOW': int(overall['VOL_MEAN_WINDOW']),
        'signal_threshold': overall['threshold'],
        'holding_period': int(overall['holding_bars']),
        'optimization_score': overall['score'],
    }
    out_dir = os.path.join(OUTPUT_DIR, f'BEST_MIN_HOLD_8_10_{tf_name}_{int(overall["holding_bars"])}bars')
    mod.run_phase2_for_timeframe(tf_name, config, out_dir, print_summary=True)

print(f"\nAnalysis complete. Outputs saved to: {OUTPUT_DIR}")
