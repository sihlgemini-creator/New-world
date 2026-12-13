# NIFTY EMA 9 + VWAP Crossover — ATM CE/PE Options Backtest

Event-driven historical backtest of the EMA 9 + VWAP crossover strategy on
NIFTY ATM options. Single-file engine: `nifty_ema9_vwap_backtest.py`.

## Strategy (unchangeable)

- **Bullish → Buy ATM CE**: previous completed candle Close <= EMA9 and <= VWAP;
  current completed candle Close > EMA9 and > VWAP.
- **Bearish → Buy ATM PE**: exact reverse.
- Entry at the **open of the next candle**. CE SL = signal candle **low**,
  PE SL = signal candle **high** (spot-based, fixed, no trailing).
- Square-off **15:15 IST**. One position at a time. Long-only options.
  No targets, no indicator exits, no overnight positions.

## Setup

1. Python 3.10+ with `pandas`, `numpy`, `pyarrow`, `matplotlib`.
2. Spot data: `NIFTY_SPOT_5M_2017_LATEST.xlsx` must be converted once to
   `spot_5m.parquet` (the xlsx is 1 GB; the parquet makes reruns fast):

   ```
   python -c "import pandas as pd; d=pd.read_excel('NIFTY_SPOT_5M_2017_LATEST.xlsx'); d['Datetime']=pd.to_datetime(d['Datetime']); d.sort_values('Datetime').to_parquet('spot_5m.parquet', index=False)"
   ```

3. Option data: `E:/option data` (GFDL daily CSVs, both `OPTIONS_` and
   `BACKADJUSTED_` prefixes are indexed automatically into
   `option_index_v2.pkl`; use `--rebuild-index` if files change).

## Run

```
python test_backtest.py                                   # unit tests (54 checks)
python nifty_ema9_vwap_backtest.py --limit-days 25        # smoke test
python reconcile_trades.py                                # manual trade reconciliation
python nifty_ema9_vwap_backtest.py                        # full backtest
```

Options: `--start YYYY-MM-DD`, `--end YYYY-MM-DD`, `--limit-days N`,
`--rebuild-index`.

## Outputs (`output/`)

`trade_ledger.csv` (entry/exit/costs/net P&L, status CLOSED/UNRESOLVED/INVALID),
`signal_ledger.csv` (every qualifying signal and its disposition),
`all_signals.csv`, `performance_report.json`, `audit_report.csv` (22 checks),
`data_quality_report.txt`, `equity_curve.csv`, `equity_drawdown.png`.

## Documented assumptions

- Spot candles are labelled by open time; option ~1-min candles by close time
  (`:59`). "First option candle with label >= T" is the candle whose interval
  starts at T, so its OPEN is the executable price at T.
- Intrabar SL with 5-min spot: exact order unknown. Exit uses the first option
  candle at/after the stop-candle open (flagged `CONSERVATIVE_INTRABAR_SL`);
  genuine opens beyond the SL are flagged `GAP_THROUGH_SL`.
- SL and square-off on the same candle → SL first (`CONFLICT_SL_SQ_SAME_CANDLE`).
- If no valid option price exists at the required exit time the trade is
  **UNRESOLVED** (NaN P&L, excluded from realized statistics) — never fabricated.
- ATM = nearest listed strike of nearest expiry >= trade date; equidistant
  strikes resolve UP. Zero-priced option candles are never used as fills.
- Costs: slippage 1 pt/side, brokerage Rs 20/order, STT 0.1% on sell,
  exchange 0.05% both sides, GST 18% on brokerage+txn, stamp 0.03% on buy.
  Quantity = 1 lot (75 until 2024-11-20, then 25).
- **Data limitation**: spot VWAP is missing for 2018–2020 (mostly 2021–2022),
  so no signals exist there. Coverage is effectively 2021+ (full from 2023).
