# 10M Supertrend Optimizer (Fixed) + Full-History Confirmation Window Analysis

Optimizes **only** the three free parameters of the existing 20M FVG strategy:

1. 10-minute Supertrend ATR length (5–30, step 1)
2. 10-minute Supertrend multiplier (1.0–6.0, step 0.25)
3. Maximum completed 10-minute candles allowed for confirmation (0,1,2,3,4,5,6,7,8,10)

Everything else is **unchanged**: 20M 3-candle SMC FVG detection, the
alternating BUY/SELL filter, the pending-signal replacement rules, the single
10M Supertrend confirmation condition, and no HTF filter.

**Methodology: full-history in-sample optimization.** Every one of the 5,460
(26 ATR × 21 multiplier × 10 wait windows) simulations runs over the ENTIRE
dataset (2021-01-01 → dataset end). There are **no** train/validation/test/OOS
splits and no walk-forward. Results are in-sample parameter-comparison
statistics, **not** validated forecasts of future performance.

## Files

| File | Purpose |
|---|---|
| `10m_supertrend_optimizer_fixed.py` | The fixed optimizer (this system). Original `10m_supertrend_optimizer.py` is left untouched. |
| `test_10m_supertrend_optimizer.py` | 47 regression tests (waiting-window semantics, lifecycle accounting, fixed cohort, determinism, cache, empty data) |
| `10m_supertrend_optimization_results.csv` | Analysis A — one row per (ATR, mult, wait): full lifecycle accounting + per-candle first-confirmation counts |
| `10m_supertrend_fixed_cohort_analysis.csv` | Analysis B — one row per (ATR, mult): fixed-cohort first-confirmation distribution, cumulative and marginal confirmations per window |
| `10m_supertrend_best_configurations.csv` | FAST / BALANCED / MAX_CONFIRMATION recommendations + ORIGINAL_BASELINE + disclosed raw grid winner |
| `10m_supertrend_signal_details.csv` | One row per signal per selected config, including expired/superseded/pending/rejected signals |
| `10m_supertrend_analysis.html` | Self-contained dashboard: charts, tables, marginal analysis, the 14 answered questions |
| `10m_supertrend_run_status.json` | Run manifest: `RUNNING`/`OK`/`FAILED`, run id, runtime — protects against mistaking stale outputs for fresh ones |

## What was wrong with the old optimizer (audit findings)

1. **Broken signal accounting**: it used `decided = confirmed + expired` as the
   denominator, silently dropping **superseded** and **pending-at-period-end**
   signals (for the original config that is ~450 of ~2,421 eligible signals).
2. **No unique signal IDs** and no per-signal lifecycle statuses in exports.
3. **No fixed-cohort (counterfactual) analysis**, so marginal-per-candle
   comparisons mixed population changes with genuine confirmation gains.
4. No run manifest — stale CSVs could be mistaken for fresh results after a
   failed run.

All fixes live in `10m_supertrend_optimizer_fixed.py`. **No shared module was
modified** (`backtester.py`, `supertrend.py`, `nifty_resample_engine.py` are
byte-identical to before); the corrected accounting is computed from the
backtester's complete result counters.

## Strategy semantics (documented from source, preserved exactly)

- **FVG signal**: 3-candle SMC rule on completed 20M candles. Actionable at the
  signal candle's `bucket_end` ("signal open time").
- **Alternating filter**: a raw FVG whose direction equals the last kept
  signal's direction is rejected (`Ignored repeated same-side signal`) while no
  signal is pending; any kept signal resets the alternation.
- **Immediate confirmation**: the last COMPLETED 10M candle strictly before the
  signal open time (the 10M candle completing exactly at the 20M boundary is
  processed *after* the 20M event, matching the live engine's tie ordering) —
  no look-ahead.
- **Pending window**: the next `W` completed 10M candles with
  `bucket_end > signal_open_time`. The signal candle never counts. `wait=0` =
  immediate-only; otherwise expiry at the end of the window.
- **Pending replacement**: a new valid FVG supersedes the pending one (recorded
  as SUPERSEDED, never dropped). Same-side new FVG refreshes (old is recorded
  superseded, new becomes pending).
- **Period end**: a signal still pending is reported PENDING_AT_PERIOD_END.

## Signal accounting (verified invariant, per simulation)

```
raw_fvg_signals = eligible_signals + rejected_alternating
eligible        = confirmed + expired + superseded + invalidated
                  + pending_at_period_end
confirmation_pct          = confirmed / eligible × 100        (primary rate)
resolved_confirmation_pct = confirmed / (confirmed+expired) × 100 (secondary)
```

The invariant is checked on every one of the 5,460 simulations and exported as
`accounting_invariant_ok`. Mutually exclusive terminal statuses:
CONFIRMED / EXPIRED / SUPERSEDED / INVALIDATED / PENDING_AT_PERIOD_END
(REJECTED_ALTERNATING is reported separately — those raw candidates never
enter the confirmation lifecycle).

## Two analyses

- **Analysis A — actual strategy simulation**: each waiting window simulated
  independently with the real pending-slot rules. Eligible populations can
  legitimately differ between windows (pending-slot interactions); results are
  NOT forced monotone.
- **Analysis B — fixed signal-cohort counterfactual**: one fixed population of
  eligible signals (the pure alternating-filter population — identical to the
  eligible set of any wait=0 run and to every Supertrend setting; verified by
  test). Each signal is tracked independently for up to 10 completed candles as
  if it were the only pending signal: no supersession, no slot limit. This
  isolates the pure marginal value of each extra candle; cumulative
  confirmations are non-decreasing by construction. **Counterfactual — not
  executable strategy results.**

## Scoring and recommendations

Composite BALANCED score (0–100, min-max normalized over eligible rows):

```
score = 100 × (0.40·norm(confirmation_pct) + 0.30·norm(log(1+confirmed))
             + 0.20·(1−norm(avg_delay_min)) + 0.10·(1−norm(supersession_pct)))
```

- **FAST**: best within wait ∈ {0,1} (rate/count/delay composite).
- **BALANCED**: best composite over all windows.
- **MAX_CONFIRMATION**: most confirmed signals (rate tie-break), delay disclosed.
- **ORIGINAL_BASELINE**: ST(10, 3.0) wait=4, always reported alongside.
- Vacuous combos (>95% immediate agreement at wait=0 — the Supertrend check
  filters nothing) and tiny samples (<20 confirmed) are excluded from
  recommendations and disclosed; the raw grid winner is always shown but never
  auto-recommended. Near-ties (score within 0.5) are disclosed in `note`.

## Run

```bash
python 10m_supertrend_optimizer_fixed.py               # full grid + report
python 10m_supertrend_optimizer_fixed.py --smoke       # tiny grid sanity run
python 10m_supertrend_optimizer_fixed.py --report-only # rebuild report from CSVs
python -m pytest test_10m_supertrend_optimizer.py -v   # 47 regression tests
```

## Limitations (read before acting on results)

- **No profitability metrics**: the strategy defines no exit/stop-loss/target
  model, so no P&L, win-rate, profit-factor, expectancy or drawdown is computed
  or claimed. Confirmation rate is NOT win rate. Entry price in the details CSV
  is the close of the confirming candle — the point where the strategy marks
  the signal executable, not a simulated fill.
- **In-sample only**: full-history optimization can overfit; the recommendations
  are the best historical settings, not a promise about future markets.
- Wilson confidence intervals are shown for scale; consecutive signals are
  temporally dependent, so true uncertainty is larger than the intervals imply.
- Supertrend ATR: Wilder RMA seeded with the SMA of the first `length` true
  ranges; TradingView parity not independently verified.
- 2021–2023 data comes from a different vendor than 2024+; ~40 incomplete 10M
  candles (missing 1-minute bars) are excluded, never fabricated.
