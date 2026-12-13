# AlgoTest Delta Selector — New ST Settings Run (0.35 / 0.15 spec)

Automates the AlgoTest Simulator for every signal in
`signal file of new st settings.xlsx` (1,651 signals: 832 BUY, 819 SELL,
2021-01-01 → 2026-10-21).

## Rules in effect (confirmed with user)

| Rule | Value |
|---|---|
| BUY signal | **PE** credit spread: SELL put @ Δ≈−0.35, BUY put @ Δ≈−0.15 |
| SELL signal | **CE** credit spread: SELL call @ Δ≈+0.35, BUY call @ Δ≈+0.15 |
| Strike selection | Nearest to target delta: min(abs(Δ)−target), either side |
| Leg order | SELL leg first, BUY (protection) leg second |
| Expiry | Strategy rule from `expiry_utils.py` (weekly regime + holiday shifts) — unchanged from your existing backtest engine |
| Entry timestamp | `confirmation_time` (the file has no execution_time column) |
| History coverage | AlgoTest picker verified to reach 2017–2026; 2021 data confirmed loading |

## Files changed vs the original project

- `config.py` — new input/output/checkpoint paths, `START_DATE=None`,
  `TARGET_SELL_DELTA=0.35`, `TARGET_BUY_DELTA=0.15`, `DIRECTION_TO_OPTION_TYPE`,
  `USER_DATA_DIR` → fresh logged-in profile (`algotest_automation/browser_profile`)
- `main.py` — new output schema (spec section 8), direction mapping from config,
  `--limit N` flag, Processing_Log.xlsx + Summary_Report.txt
- `delta_scraper.py` — nearest-to-target locking (boundary-pair logic),
  parametric targets
- `strike_selector.py` — SELL/BUY leg fields, tolerance validation (±0.15)
- `excel_handler.py` — new column order, colors rows by `Processing_Status`
- `navigation.py`, `login.py`, `expiry_utils.py` — **unchanged** (proven code)

## Run

```bash
cd "E:\strategy testing\20 min st optimization\algotest_delta_selector"

python main.py --limit 3 --output test_3signals.xlsx   # 3-signal test
python main.py                                          # full run (auto-resume)
python main.py --reset                                  # full run from zero
```

Login: the saved browser profile is reused; if it ever expires, log in manually
in the window that opens (or `login.py` will try the configured credentials).

## Outputs

- `ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx` — one row per signal: SELL/BUY strikes,
  deltas, deviations, premiums, spread credit, lot size, status
- `Processing_Log.xlsx` — per-signal status/error log
- `Summary_Report.txt` — totals, averages, PE/CE spread counts
- `logs/delta_selector.log` — full run log

## Notes / limitations

- The input file only contains `signal_direction`, `decision`,
  `confirmation_time`, `st10_color`; price columns in the output stay blank.
- `Lot_Size` is read from the simulator label per signal (the label may show the
  current lot size; AlgoTest applies historical lot sizes internally).
- Nothing is ever bought/sold — this only reads the historical chain and
  records strikes. No orders are placed.
- Signals whose time is ≥ 15:30 are marked SKIPPED; chains that fail to load
  are marked DATA_UNAVAILABLE; nothing is fabricated.
