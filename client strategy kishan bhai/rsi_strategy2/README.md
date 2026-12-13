# RSI Strategy 2 — 15-Minute Trend Filter + 3-Minute Entry/Exit

Multi-timeframe RSI strategy on NIFTY spot, closed candles only.

## Rules

| Parameter | LONG | SHORT |
|---|---|---|
| Trend timeframe | 15 min | 15 min |
| Trend RSI length | 9 | 9 |
| Trend filter | RSI(9) > 50 | RSI(9) < 50 |
| Entry timeframe | 3 min | 3 min |
| Entry RSI length | 14 | 14 |
| Entry condition | RSI(14) > 55 | RSI(14) < 45 |
| Exit condition | RSI(14) < 50 | RSI(14) > 50 |
| Signal confirmation | Candle close | Candle close |

All inequalities are strict — RSI exactly at 50 / 55 / 45 never triggers.
Entry is level-based (enter whenever the conditions hold while FLAT), but no
duplicate entries while a position is open, and no auto-reversal by default
(`allow_reversal: false` in config). The stop-loss is RSI-based only.

## How the timeframes interact

- The 15m RSI(9) is the **trend filter**: it decides which side is allowed
  (long bias above 50, short bias below 50). It never triggers trades itself.
- The 3m RSI(14) is the **trigger**: crossing the 55/45 bands while the 15m
  filter agrees opens a trade; RSI returning through 50 closes it.
- Look-ahead safety: a 3m signal at the close of 3m candle `T` (close time
  `T + 3min`) may only use a 15m candle whose close time (`label + 15min`) is
  `<= T + 3min`. The last 3m candle of a 15m bar closes at the same instant
  as that 15m bar, so it may use it; nothing later ever leaks back. Unfinished
  candles are never evaluated — the strategy API (`on_3m_close`) only accepts
  completed candles.
- Default execution model `next_open`: a signal at a candle close fills at the
  next 3m candle's open (its timestamp equals the signal candle's close time).

## Files

- `rsi_strategy2/rsi.py` — Wilder RSI (Close source, configurable length)
- `rsi_strategy2/strategy.py` — FLAT/LONG/SHORT state machine, pure signal logic
- `rsi_strategy2/backtest.py` — data loading, timeframe alignment, engine, metrics
- `rsi_strategy2/config.yaml` — all thresholds, RSI lengths, costs, execution
- `tests/test_rsi_strategy2.py` — 16 unit tests (incl. all 15 required cases)
- `rsi_strategy2/output/` — `trade_ledger.csv`/`.xlsx`, `debug_log.csv`,
  `performance_summary.txt`

## Run

```bash
pip install pandas pyyaml pytest openpyxl
python -m pytest tests/test_rsi_strategy2.py -q   # unit tests
python -m rsi_strategy2.backtest                  # full backtest (writes output/)
```

Config knobs in `rsi_strategy2/config.yaml`: RSI lengths, all thresholds,
`slippage_points` (applied to each fill), `brokerage_per_trade` (per round
trip), `execution`, `allow_reversal`, data paths, output dir.

## Backtest result (2024-01-01 → 2026 data, spot NIFTY, actuals — not optimized)

- 3,776 trades (1,945 long / 1,831 short), win rate 12.8%
- Net P&L −150,037 points, profit factor 0.22, max drawdown 150,210
- Avg holding ~4.5 h; long side −78,651, short side −71,386

The strategy as specified loses money on this data — thresholds are symmetric
around 50, so exits (RSI 50) systematically give back the edge of entries
(RSI 55/45). Results are reported as-is; tune at your own discretion.
