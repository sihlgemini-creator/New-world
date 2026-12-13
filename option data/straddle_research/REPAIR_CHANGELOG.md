# REPAIR CHANGELOG — NIFTY ATM Straddle Research Pipeline v2.0

All changes are in the single merged program `main.py` (original modules preserved
in `backups/20261118_115512/`). Self-tests: **35/35 PASS** (`python main.py --selftest`).

## P1-2 Cache manager & orchestrator
1. Source fingerprints: every raw CSV fingerprinted (path, size, mtime, **SHA-256**) into
   `logs/source_fingerprints.json`; stage 02 invalid if any source content changes.
2. Stage 02/04 `--force` now actually rebuilds Parquet caches (force threaded through runner).
3. Explicit dependency DAG (`STAGES`); `--only` reports missing/invalid deps and refuses;
   `--from` runs topologically downstream; `--status` shows valid/invalid/failed.
4. Manifest: unique run IDs to microsecond precision, per-stage status/timings/duration,
   script+config fingerprints, upstream run IDs, output **SHA-256 hashes** + sizes,
   error details; atomic writes; previous success info preserved on failure.
5. Concurrency lock (`logs/pipeline.lock`, PID-based) prevents parallel runs.
6. Output integrity: `outputs_intact` re-hashes files; tampered outputs invalidate the stage.

## P3 Data discovery & cleaning
7. Duplicate same-date source files de-duplicated by date with deterministic first-wins order.
8. OHLC validation extended: high>=open/close, low<=open/close (was only high>=low).
9. Missing volume/OI now **counted** (`missing_volume_oi_filled_zero`) instead of silently zeroed.
10. Post-clean validation: full OHLC consistency + **source→cache row reconciliation**
    (replaced the tautological ">= 0" check).

## P4 Spot & expiry
11. Proxy spot relabeled `SYNTHETIC_PARITY_PROXY`; genuine = `NSE_SPOT`; daily summary
    reports counts of each; proxy days never claimed as genuine spot.
12. ATM tie rule documented & fixed: round half **away from zero** (`floor(x+0.5)`), not
    Python banker's rounding. Proven by tests (21725→21750).
13. Opening reference: first spot obs at/after 09:15 within 5-minute tolerance; otherwise
    fallback recorded (`Opening Ref Time`, `Opening Fallback Reason`) — never silently
    relabeled as 09:15.
14. Monthly expiry no longer assumed = last observed expiry of month: verified against the
    documented regime (Thu→Sep-2025 Tue); mismatches flagged `Monthly Verified=False`.
    Regime dates are config-documented; offline NSE-circular verification unavailable → flagged.

## P5 Straddle construction
15. Missing-leg rows **preserved** with flags (was: dropped before flags recorded);
    only minutes where BOTH legs are absent are removed; `close` stays NaN for one-leg
    minutes — never converted into a valid combined observation.
16. Component `ce_close`/`pe_close` preserved in every straddle parquet for audit.
17. Synthetic component OHLC labeled as proxy in code/docs; close-based series is primary.
18. Build metadata extended: expected/actual minutes, missing CE/PE/combined counts,
    spot coverage, opening ref time + fallback reason.

## P6 Daily analytics
19. All metrics computed on valid combined observations; separate, clearly named metrics:
    `Max Decay %` (intraday synthetic) vs `Closing Decay %` (open-to-close) vs
    `Max Expansion %` vs `Closing Expansion %`.
20. Drawdown/recovery explicitly labeled close-based.
21. New features: `Realized Vol % (1m returns)`, `Path Efficiency`, reversal count,
    missing-minute counts, sessions-to-expiry.

## P7 Probabilities
22. **Denominator fix**: all probabilities use the FULL eligible sample (N_Total);
    report N_Total, N_Hit, N_Before_Opposite, N_Same_Bar_Ambiguous,
    P_All_Days, P_Before_Opposite_All_Days, P_Before_Opposite_Among_Hits.
23. **Same-minute ambiguity**: when both thresholds touched within one 1-min candle,
    marked `Same Bar Ambiguous` and excluded from before-opposite ordering.

## P8 Time-based / expiry / buckets
24. Checkpoints: actual candle timestamp + delta recorded; candles beyond
    `CHECKPOINT_TOLERANCE_MIN` (2 min) counted as MISSING_CHECKPOINT, never silently used.
25. P10/P25/P75/P90 + % above/below open per checkpoint with N; expiry/non-expiry and
    cycle-position groups kept separate.

## P9 Directional
26. Classification rule documented (range% + efficiency + |OC| move); sideways is NOT
    "close near open"; realized vol kept as a separate reported feature, not mislabeled.

## P10 Validation
27. 50-date deterministic (seed=42 recorded) independent CE+PE recomputation,
    ATM-selection, fixed-strike, dedup, calendar checks; small-sample safe.
28. Critical failures raise → pipeline stops before exports. 242/242 → now includes
    new checks (proxy separation, N_* columns, monthly-verified column, reconciliation).

## P11 Excel
29. Temp workbook now uses `.xlsx` suffix before atomic rename; empty-DataFrame sheets safe.

## P12 Dashboard
30. Plotly JS moved to `<head>` — `Plotly.react` no longer called before library loads.
31. Filters actually implemented: Year, Weekday, Regime, Expiry/Non-expiry, Directional
    class — all populate the day selector from a per-date index.

## P13 Report
32. Hardcoded "monthly decays more" claim removed; generated conditionally from the
    regime table with sample sizes; if data doesn't support it, the report says so.

## Documented blockers (not pretended resolved)
- Genuine NIFTY spot for 2021-2023 unavailable → SYNTHETIC_PARITY_PROXY used, flagged, counted.
- NSE circular verification offline → regime dates config-documented; unverifiable
  monthly expiries flagged `Monthly Verified=False`.
- 2023-09-29 vendor file contains BANKNIFTY futures only → excluded, DQ-reported.
- 2026 partial year (through 2026-07-09).
