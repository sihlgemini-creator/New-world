# Research Methodology — Exhaustive Staged Discovery (per docs/07, docs/08)

## Parameter ranges (justified)

- Period-like params (`timeperiod`, `length`, `period`, `window`, `lookback`,
  `roc_length`, `rsi_length`, `barcount`, `fast_k`, `k`, `d`, ...):
  **2..30 step 1, then 34,38,42,46,50,60,70,80,90,100** (39 values).
  Justification: period=1 is degenerate (MA of 1 = price itself); >100 bars on
  1m–20m intraday consumes an excessive share of the session as warm-up.
- fast/slow pairs: fast {2,3,5,8,12,17,23}, slow {9,13,18,21,26,34,43,55},
  constraint fast < slow; signal {3,5,9,14}.
- Deviation/multiplier params: {1.0,1.5,2.0,2.5,3.0,3.5}; matype {0,1,2}.
- Per-indicator config cap = 48: **full axis sweeps** (each param swept across
  its entire grid with the others at default) **+ deterministic seeded
  stratified sample** of the remaining joint space. Coverage report logs
  X possible → Y evaluated → reason for the remainder.

## Stages

- Stage 1: every active indicator × configs × TF 1..20m × archetypes × L/S,
  TRAIN split only. Sparse entry streams saved per config for reuse.
- Stage 2: ALL pair structures C(196,2) + 196 self-pairs = 19,306 structures.
  Representative cells per indicator = best config per (tf, archetype) cell,
  top-6 cells by frequency-aware score. Architectures: AND (simultaneous
  boundary), FILTER+TRIGGER (A regime = last A signal direction, causal).
  Self-pairs require distinct configs (fast<slow semantics).
- Stages 3–5: beam search, beam width B=300 (documented), extending survivors
  with every indicator in the universe (not top-N shortlists).
- Finalists: joint local optimization (neighborhood search around beam
  optimum), fixed split, walk-forward, robustness suite.

## Ranking (frequency-aware, explicit)

score = expectancy_pts × min(PF,3) × dd_penalty × freq_factor,
freq_factor = min(trades/1000, 1.5) ** 0.5  (rewards 1000+ trade strategies),
dd_penalty = 1 / (1 + maxDD/1000).
Minimum train trades for advancement: 150 (documented pruning P1).

## Execution invariants (unchanged)

Signal at candle close boundary → entry at that boundary's 1m OPEN;
1m SL/TP sequencing; same-bar SL+TP → SL first; square-off 15:19 open;
entries 09:20–15:00; one position at a time; zero costs (documented).

---

## Appendix C — Trade-800 restart (docs/09_TRADE800_RESTART.txt)

New hard benchmark: >= 800 completed trades (full period) for BOTH tracks;
intraday WR >= 60%, positional WR > 65%, positional max hold 4 trading days,
realized points target 100-300 (positional), flexible RR 1:1..1:3, trailing
stops must prove incremental value, entry/exit indicators and timeframes may
differ. Previous AROONOSC+MAVP (327 trades) demoted to reference.

Method:
1. sim.py extended: simulate_intraday_ex / simulate_positional_ex add
   indicator-reversal exits (exit at next 1m OPEN; self or cross-indicator /
   cross-TF exit streams) and break-even/trailing stops (activation in R,
   distance in multiples of the ATR-based SL). Parity-tested against the
   original simulators with modes disabled.
2. engine/stage_rr.py: Phase A intraday 1,135 cells x 21 exit configs
   (RR grid 1.0-3.0, BE+trail, pure trail, self-reversal) = 23,835 train
   evals; Phase B cross-exit 19,200 pairs x 3 caps = 57,600 evals;
   Phase C positional (max_hold 1500 bars) 15,890 single + 3,500 pair evals.
3. engine/select800.py: full/train/val/test + monthly frequency distribution
   + holding stats + execution perturbations (+1m delay, SL/TP +/-20%) +
   Monte-Carlo DD for 865 validated candidates; gates applied on FULL period;
   TOP-20 tables capped at 4 per indicator family (documented), exact-duplicate
   exit modes collapsed; frozen walk-forward (7 windows 504d/126d) for TOP-20;
   re-optimization WF for the #1 winners.
4. Trailing incremental value: trailing improved full-period expectancy in
   18/18 intraday and 7/7 positional validated cells (median +3.7 / +11.7 pts).

Result: 13 intraday and 15 positional candidates pass all gates. Positional
realized-points band (100-300) is unattainable at >= 800 trades (best
qualifying avg = 52.3 pts) — reported as FAIL_AT_800_TRADES, not softened.
Deliverables: final_outputs/TRADE800_SELECTION.xlsx (11 sheets),
final_intraday_strategy_800.json, final_positional_strategy_800.json,
trade_logs/winner800_*.parquet, selection/*.parquet.
