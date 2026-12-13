# PROJECT AUDIT REPORT — NIFTY ATM Straddle Research Pipeline

Date: 2026-11-18
Baseline: all 12 stages previously executed end-to-end; 1364/1365 days processed;
validation 242/242 passed after check fixes.

## A. Bugs found & fixed (calculation correctness)

| # | File | Severity | Issue | Fix |
|---|------|----------|-------|-----|
| 1 | 05_daily_analytics.py | Medium | "Opening CE Premium"/"Opening PE Premium" always NaN | Fill from raw day parquet in daily stats |
| 2 | 07_expiry_analysis.py | Low | "Pct Profitable" and "Pct Expanded" identical duplicates | Keep single "Pct Above Open"; document definition |
| 3 | 03_expiry_calendar.py | Medium | Missing "Sessions To Expiry" column required by spec | Add trading-session count to expiry |
| 4 | 04_atm_straddle_builder.py | Low | Straddle expiry not stored in per-day parquet; downstream checks had to join meta | Add `expiry` column to fixed/rolling straddle parquets |
| 5 | 06_decay_probability.py | Low | Dead code (unused loop/copies) | Remove |
| 6 | 02_data_cleaning.py | Medium (fixed earlier) | Date parse `DDMMYYYY` sliced wrong; BOM/CRLF headers | Fixed; re-converted |
| 7 | 11_validation.py | Medium (fixed earlier) | CE/PE & manual checks didn't filter by straddle expiry → false failures | Fixed; 242/242 pass |

## B. Structural risks found (this audit's main work)

| # | Issue | Resolution |
|---|-------|-----------|
| B1 | No cache invalidation: caches trusted by file existence only | core/cache_manager.py — manifest with file/config/script/upstream fingerprints |
| B2 | main.py: no --only/--from/--list/--status, no run IDs, overwrites logs | Rewritten main.py + core/pipeline_manager.py + core/logging_manager.py |
| B3 | No dependency graph; downstream could run on stale upstream | core/dependency_manager.py — explicit DAG, topological order, missing-deps reported |
| B4 | Outputs written non-atomically (partial file on crash) | core/utils.py atomic writes; patched into all output stages |
| B5 | Validation only at end | core/data_validator.py — post-stage hooks (02/03/04/05); critical = stop pipeline |
| B6 | No tests | tests/ — synthetic unit tests for expiry/straddle/analytics/cache/pipeline |
| B7 | No reproducibility record | Run manifest: run_id, fingerprints, python/lib versions, timings → logs/run_history.json |
| B8 | requirements.txt missing | Added |

## C. Verified correct (no change)

- Expiry calendar built from **actual contract expiry dates in data** (not weekday inference);
  Thursday regime → Sep-2025 Tuesday transition detected; 17 holiday-adjusted flagged.
- Fixed ATM strike locked at 09:15 (no look-ahead: strike constant per day — validated check #3).
- Straddle OHLC documented as component-wise CE+PE sums (Methodology sheet).
- Intraday max decay vs closing decay stored as separate metrics (daily_summary cols
  "Max Decay %" vs "Net Change %"; probability kinds separate).
- Spot: real NSE 1m spot 2024-2026; synthetic parity spot 2021-2023, flagged everywhere.
- 2023-09-29 excluded (vendor file contains BANKNIFTY futures only) — documented in DQ report.
- 2026 flagged partial year.

## D. Data gaps (flagged, not fabricated)

- No spot files for 2021-2023 → synthetic parity spot used (labelled `synthetic_parity`).
- 2023-09-29 missing NIFTY options entirely (vendor issue).
- 2026 data ends 2026-07-09 (partial year).
