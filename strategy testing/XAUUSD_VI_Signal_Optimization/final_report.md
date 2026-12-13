# XAUUSD 15m Volume Imbalance — Signal Optimization Report

**SIGNAL QUALITY BACKTEST — NOT PORTFOLIO SIMULATION.** Overlapping trades allowed; net R is not a portfolio return.

## 1. Overview
3-stage quant pipeline: Pine v6-parity Volume Imbalance engine (Advanced, Engulf mitigation) -> VI Price Quality Score (OHLC-based, no volume) -> retest/confirmation signal engine -> split-aware trade simulation and train/validation/OOS optimization (50/25/25 chronological).

## 2. Data
- 21485 x 15m bars, 2025-11-03 04:30:00+05:30 .. 2026-09-30 16:15:00+05:30 (OANDA XAUUSD)
- Split by bar index: TRAIN 10742 / VAL 5371 / OOS 5372 bars.
- Columns: OHLC only. **Volume availability: NO — there is no volume data anywhere in this dataset.**

## 3. Volume neutralization & RVOL
- WARNING: **Volume-based filtering is disabled because the input dataset contains no volume.**
- `rvol` and `volume_expansion` are emitted as 1.0 (neutral); `volume_score` is NaN and excluded from the VI Price Quality Score (weights renormalized: candle 25 / efficiency 20 / clv 15 / zone 40).
- **Was RVOL used? NO.** The RVOL dimension was removed from the optimization grid entirely (it cannot affect selection).

## 4. Zone detection results
- Total zones: 21144 (bullish 10728.0, bearish 10416.0)
- Type1 5242.0 / Type2 5045.0 / Type3 10857.0

## 5. VI Price Quality Score distribution (OHLC-based)
- Grades: A+ 6327.0 / A 2248.0 / B 4052.0 / NO TRADE 8517.0
- Mean 67.1, median 67.0

## 6. Signal lifecycle
- Retest events recorded: 14588; confirmed signals (first per zone, early-stop): 4994
- Zones never retested: 11114 / retested but failed: 3457 / candidate never confirmed: 1579 / confirmed: 4994

## 7. Optimization design
- Grid: 107520 combos (vi_type x quality x body_eff x trend x retest_mode x sl_mode x rr); RVOL absent.
- TRAIN gate: >= 30 trades, win_rate >= 60%, realized avg RR >= 1.0, PF >= 1.5, expectancy > 0; combos passing: 215
- Ranked on VALIDATION (expectancy -> PF -> maxDD -> trades); OOS evaluated once, never for selection.
- Split-aware simulation: a trade may only use bars inside its own split; unresolved at the boundary -> SPLIT_END and excluded from metrics (1 such trades). Sharpe is per-trade, not annualized.

## 8. Best configuration (all params)
```
{'vi_type': 'T3', 'quality': np.int64(65), 'body_eff': np.float64(0.5), 'trend': '20_50', 'retest': 'touch', 'sl_mode': 'swing', 'rr': np.float64(1.25)}
```

## 9. TRAIN performance (chosen config)
```
split                  TRAIN
signals                   63
trades                    60
win_rate                 0.6
avg_winner_r        1.101982
avg_loser_r        -0.981478
avg_rr_realized     1.122778
expectancy_r        0.268598
profit_factor       1.684167
net_r               16.11588
net_pct             9.230152
max_drawdown_r          -4.0
sharpe_per_trade     0.25223
```

## 10. VALIDATION performance (chosen config)
```
split                    VAL
signals                   35
trades                    33
win_rate             0.69697
avg_winner_r        1.218848
avg_loser_r        -0.960149
avg_rr_realized     1.269436
expectancy_r        0.558546
profit_factor       2.919703
net_r               18.43201
net_pct             5.528565
max_drawdown_r          -3.0
sharpe_per_trade    0.544063
```

## 11. OOS performance (chosen config — the only trustworthy numbers)
```
split                    OOS
signals                   44
trades                    43
win_rate            0.511628
avg_winner_r        1.141436
avg_loser_r        -0.914145
avg_rr_realized     1.248638
expectancy_r        0.137547
profit_factor       1.308096
net_r               5.914541
net_pct             7.516281
max_drawdown_r          -6.5
sharpe_per_trade    0.127932
```

## 12. Selection-rule verdict
- OOS passed full selection rule: **False**
- Unique zones traded (chosen config): 142
- Unresolved split-boundary trades excluded: 1 (SPLIT_END); INVALID_SL / RISK_TOO_LARGE also excluded, see final_strategy_report.csv.

## 13. Parameter sensitivity & robust-vs-overfit verdict
Per-dimension neighbors' VAL expectancy in `sensitivity_results.csv`. Verdicts:

- body_eff: **POSSIBLE_OVERFIT**
- quality: **NEUTRAL**
- retest: **ROBUST**
- rr: **NEUTRAL**
- sl_mode: **POSSIBLE_OVERFIT**
- trend: **POSSIBLE_OVERFIT**
- vi_type: **POSSIBLE_OVERFIT**

## Final trading rule (plain English)
1. Detect T3 volume-imbalance zones (Advanced mode, Engulf mitigation).
2. Keep zones with VI Price Quality Score >= 65 and rejection-candle body efficiency >= 0.5.
3. Wait for a retest of the zone (mode: touch).
4. Apply trend filter 20_50.
5. Enter on the NEXT bar only if it reaches the rejection candle's high (long) / low (short); gap-throughs fill at the open.
6. Stop: swing variant; target: 1.25x risk; time-exit after 96 bars. One trade per zone.

## Pseudocode
```
zones = detect_vi_zones(Advanced, Engulf)          # Pine parity
score each zone's creation candle (VI Price Quality Score)
for each zone z (scan stops at first confirmed signal):
    for t = created+1 .. min(created+96, mitigation):
        if retest event: record 4 mode flags + candle metrics
        if t+1 reaches rejection high/low (or gaps through):
            signal(entry=level or gap open); STOP scanning z
filter signals: vi_type, quality>=q, body_eff>=b (+rej CLV),
                 trend, retest mode
simulate per split: SL per sl_mode, TP = entry +/- rr*risk,
    tie -> loss, time exit at 96 bars, never cross split;
    SPLIT_END / INVALID_SL / RISK_TOO_LARGE excluded
select on TRAIN gate, rank on VAL, evaluate once on OOS
```

## Honest caveats
- SIGNAL QUALITY BACKTEST — NOT PORTFOLIO SIMULATION: trades may overlap; net R != real portfolio return.
- Volume information is unavailable; the quality score uses candle geometry only.
- Train/validation numbers come from grid selection on those periods; only OOS is an honest forward estimate.

## FULL HISTORY evaluation (single split, whole dataset)

**WARNING: these numbers are IN-SAMPLE for this configuration** (the config was selected on TRAIN/VAL of this same dataset). They describe how the rule behaved across the full period but are **less trustworthy than the OOS numbers** in section 11.

- Config (frozen from split pipeline): `{'vi_type': 'T3', 'quality': 65, 'body_eff': 0.5, 'trend': '20_50', 'retest': 'touch', 'sl_mode': 'swing', 'rr': 1.25}`
- Signals: 142 (unique zones: 142); trades resolved: 136
- Date range covered: 2025-11-04 18:00:00+05:30 .. 2026-09-24 06:15:00+05:30
- trades=136 win_rate=0.596 avg_winner=1.146R avg_loser=-0.952R realized_RR=1.204 expectancy=+0.298R PF=1.77 netR=+40.46 maxDD=-6.50R max_consec_losses=6
- long_win_rate=0.635 short_win_rate=0.548
- Type1 win_rate=0.000 (trades=0)
- Type2 win_rate=0.000 (trades=0)
- Type3 win_rate=0.596 (trades=136)

- Excluded: OPEN_AT_END (still open at dataset end)=1, INVALID_SL=0, RISK_TOO_LARGE=5, gap_fills=2 (filled at signal-bar open)

- Trade file: `trades_full.csv`. SIGNAL QUALITY BACKTEST — NOT PORTFOLIO SIMULATION.
