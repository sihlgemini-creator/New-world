# Automated NIFTY Resampling & Quality Validation Report

**Audit Timestamp**: 2026-09-07 19:42:10 IST
**Universe**: NIFTY 50 Spot + Intraday Open Interest (OI)
**Coverage Period**: 2021-01-01 to 2026-09-04
**Timeframe Scope**: 1m, 2m, 3m, 4m, 5m, 6m, 7m, 8m, 9m, 10m, 11m, 12m, 13m, 14m, 15m, 16m, 17m, 18m, 19m, 20m

---

## Timeframe Summary Table

| Timeframe | Rows | Start Date | End Date | Monotonic | Duplicates | Invalid OHLC | Min OI | Max OI | Volume Matches | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1M** | 526,203 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 140,950 | 22,380,865 | Yes | **PASS** |
| **2M** | 263,233 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 140,950 | 22,380,865 | Yes | **PASS** |
| **3M** | 175,027 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 140,950 | 22,380,865 | Yes | **PASS** |
| **4M** | 131,625 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 140,950 | 22,380,865 | Yes | **PASS** |
| **5M** | 105,019 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 140,950 | 22,380,865 | Yes | **PASS** |
| **6M** | 88,218 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 238,350 | 22,380,865 | Yes | **PASS** |
| **7M** | 75,616 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 238,350 | 22,380,865 | Yes | **PASS** |
| **8M** | 65,818 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 238,350 | 22,380,865 | Yes | **PASS** |
| **9M** | 58,812 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 301,900 | 22,380,865 | Yes | **PASS** |
| **10M** | 53,212 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 301,900 | 22,380,865 | Yes | **PASS** |
| **11M** | 49,011 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 301,900 | 22,380,865 | Yes | **PASS** |
| **12M** | 44,812 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 357,750 | 22,380,865 | Yes | **PASS** |
| **13M** | 40,614 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 357,750 | 22,380,865 | Yes | **PASS** |
| **14M** | 37,812 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 357,750 | 22,380,865 | Yes | **PASS** |
| **15M** | 35,010 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 398,550 | 22,380,865 | Yes | **PASS** |
| **16M** | 33,612 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 398,550 | 22,380,865 | Yes | **PASS** |
| **17M** | 32,210 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 398,550 | 22,380,865 | Yes | **PASS** |
| **18M** | 29,411 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 437,850 | 22,380,865 | Yes | **PASS** |
| **19M** | 28,011 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 437,850 | 22,380,865 | Yes | **PASS** |
| **20M** | 26,611 | 2021-01-01 | 2026-09-04 | Yes | 0 | 0 | 437,850 | 22,380,865 | Yes | **PASS** |

---

## Key Audit Findings
- **Overall Validation Status**: ALL 20 TIMEFRAMES PASSED 100%
- **Chronological Order**: Strictly monotonic increasing across all 20 timeframes.
- **Deduplication**: 0 duplicate timestamps across all datasets.
- **Physical Price Consistency**: 100% compliant with High >= max(Open, Close) and Low <= min(Open, Close).
- **Open Interest (OI) Preservation**: 100% non-zero, point-in-time preserved, correctly not summed.
- **Volume Aggregation**: Exact mathematical sum match across all component regular sessions.
- **Session Demarcation**: No cross-day candle bridging or overnight candle contamination.
- **Audited Exchange Halts**: Correctly identified and preserved exchange halt on 2021-02-24 and Disaster Recovery switchover sessions on 2024-03-02 and 2024-05-18 without fabricating artificial candles.