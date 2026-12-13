# NIFTY Intraday Options Breakout Backtest (2024–2026)

Backtests a fixed-premium-range breakout strategy on historical GFDL 1-minute
NIFTY option data. **No transaction costs of any kind** — net P&L equals gross
P&L exactly (no brokerage, STT, GST, exchange/SEBI charges, stamp duty, or
slippage).

## Setup & run

```bash
pip install pandas numpy matplotlib openpyxl pyyaml pytest
cd breakout_backtest
python -m pytest tests/ -q     # run unit tests first
python backtest.py             # full backtest; writes outputs/
```

## Data

- Source: `GFDLNFO_OPTIONS_DDMMYYYY.csv`, one file per trading day, under
  `{2024,2025,2026}/<MONTH>/`. Columns:
  `Ticker,Date,Time,Open,High,Low,Close,Volume,Open Interest`.
- Only `NIFTY` tickers are used (BANKNIFTY/FINNIFTY excluded).
- Ticker format (verified against the actual files):
  `NIFTY{DD}{MMM}{YY}{STRIKE}{CE|PE}.NFO`, e.g. `NIFTY25JAN2422000CE.NFO`.

## Timestamp convention (important)

The GFDL `Time` field is the candle **close** time. `09:15:59` is the "9:15
candle" covering 09:15:00–09:15:59. All rules are mapped accordingly:

| Concept | Close-times used |
|---|---|
| 9:15 selection price | `09:15:59` candle **Open** |
| First 5-min candle | `09:15:59` … `09:19:59` (all five bars required) |
| Breakout monitoring | from the `09:20:59` candle onward |
| Signal | a completed 1-min candle whose **Close** > 5-min high |
| Entry | **Open** of the next 1-min candle (close-time = signal + 1 min) |
| EOD exit | `15:15:59` candle Close |

## Strategy rules (unchanged parameters)

1. **Selection (9:15):** every NIFTY CE and, independently, every PE whose
   9:15 candle open is in **[₹90, ₹100] inclusive** — but **only in the
   current (nearest) expiry**; next/far-expiry contracts are never traded
   (`restrict_to_current_expiry: true`). One strike per side per day (max 2
   trades/day total), chosen by closeness to ₹95 with a deterministic
   tie-break.
2. **First 5-min candle:** O = 9:15 open, H = max high, L = min low,
   C = 9:19 close. Requires exactly the five bars 09:15:59–09:19:59; if any
   is missing the contract is skipped (no forward-fill).
3. **Entry:** first completed 1-min candle after 9:20 that closes **strictly
   above** the contract's own 5-min high → buy at the **next candle's actual
   open**. One trade per contract per day.
4. **SL = entry − ₹6, target = entry + ₹3.**
5. **Exit logic** — checked on every 1-min candle starting **with the entry
   candle** (entry happens at that candle's Open), in this exact priority:
   1. `Open ≤ SL` → exit at the actual Open (`SL_GAP`)
   2. `Open ≥ target` → exit at the actual Open (`TARGET_GAP`)
   3. High ≥ target **and** Low ≤ SL in the same candle (sequence unknowable
      from 1-min data) → **stop-loss first** (`SL_BOTH_IN_CANDLE`)
   4. `Low ≤ SL` → exit at the SL price (`SL`)
   5. `High ≥ target` → exit at the target price (`TARGET`)
   6. none hit by the EOD cutoff → EOD exit at the `15:15:59` candle close.

### EOD fallback policy

If the `15:15:59` candle is missing for a contract with an open position, the
engine logs `eod_candle_missing` and fills at the **Close of the last
available real candle at or before 15:15** (candles sorted by timestamp),
marked `EOD_LAST_AVAILABLE`. If no candle exists at or before the cutoff at
all, the trade is marked **unresolved**, logged as
`unresolved_no_exit_candle`, and excluded from the trade list — an exit price
is never invented. Note: because the entry candle itself always exists at or
before the cutoff, the unresolved path is defensive only and should not
trigger in practice.

## P&L

```
gross = (exit - entry) * qty
net   = gross          # always; all cost fields are 0.0
```

Default `qty = 1` option unit per trade. NIFTY lot size changed (75 → 25)
over the period; do not apply a single historical lot size. Win/loss is
classified on net P&L.

## Equity curve & drawdown definition

Equity = cumulative net P&L of closed trades, ordered by
`(date, entry_time, ticker)` — the documented trade-sequence ordering used
for the equity curve, consecutive win/loss counts, and drawdown.
Absolute drawdown = equity − running peak. Percentage drawdown =
drawdown / running peak, computed **only where the peak is positive**
(the equity starts at 0; dividing by a non-positive peak is meaningless).

## Outputs (`outputs/`)

- `trades.csv` — one row per trade with full audit fields.
- `daily_summary.csv` — every trading day including zero-trade days.
- `report.xlsx` — dashboard, trades, daily, monthly, yearly (2024/2025/2026),
  by-entry-time, exit-reason, CE/PE sheets.
- `charts/` — cumulative P&L, equity + drawdown, monthly P&L, CE vs PE,
  win-rate by entry hour, return distribution, exit-reason counts.
- `validation_log.txt` — data-quality issues, per-day exclusions, and
  sampled trades re-verified against the raw CSVs (entry price = next candle
  open, SL = entry−6, target = entry+3, 5m OHLC vs raw, exit consistency,
  trades/daily/monthly P&L reconciliation).

## Data validation & diagnostics

Every input file is validated before use: OHLC must be numeric, finite,
positive, and structurally consistent (High ≥ Open/Close, Low ≤ Open/Close,
High ≥ Low); Ticker/Time must be present; duplicate `(Ticker, Time)` rows are
deduplicated keeping the **last** occurrence, deterministically. Invalid rows
are **counted and logged with a reason** — never repaired or
forward-filled. `validation_log.txt` contains per-file issues plus an audit
summary: total unique NIFTY tickers, parse successes/failures with examples,
total rejected and deduplicated rows, days with no eligible CE/PE, and
per-day eligible CE/PE counts (also in `daily_summary.csv`).

If no trades are generated, rate-like metrics (win rate, profit factor,
averages, drawdown %) are reported as **N/A** (NaN), not as zero performance;
all reports and charts are still produced.

## Limitations

- The close-time timestamp mapping assumes GFDL's convention; if a vendor
  file used open-times, all session boundaries would shift by one minute.
- No costs/slippage are modeled (per requirements) — real-world results will
  be worse.
- Stop-first on ambiguous candles is conservative and can understate results
  relative to tick data, which we do not have.
- Quantity is 1 unit by default; multiply by the date-appropriate lot size
  for lot-based reporting.
