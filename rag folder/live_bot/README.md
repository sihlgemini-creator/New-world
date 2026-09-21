# STGY Live Intaday Monitor Bot — MONITOR-ONLY (no orders)

Runs the full Section C2/C4/5.3 intraday flow live during market hours
(09:15–15:30 IST) and reports every step in real time. **No orders are ever
sent**: when the 3-point trigger fires, the bot computes what *would* have
been traded (Kelly size + Section 5.3 strikes), reports it, and keeps
watching.

## The monitored flow

```
2M candle close
  -> completed-10M supertrend check
       match  -> CONFIRMED (at this 2M close time)
       opposite -> PENDING_ST (watch completed 10M closes C1..C4; first match
                   CONFIRMS, four opposite closes DISCARD)
  -> ARM 3-point trigger IMMEDIATELY at the confirmation boundary
       base = 0.35 delta, hedge = 0.15 delta (locked pair)
       InitialSpread = base_prem - hedge_prem
       TriggerTarget = InitialSpread - 3.00
       3600s expiry
  -> poll locked-pair spread each 2M close
       spread <= target -> check latest completed 15M Hawkes (<= trigger time)
           Hawkes BLOCKS  -> REJECT & RESET
           Hawkes passes  -> TRIGGER FIRED (monitor-only report):
                             Kelly qty + Section 5.3 strikes (85 premium,
                             200/250 distance, 37-45 band) -> "would execute"
                             -> reset, keep watching
       3600s elapsed      -> TRIGGER_EXPIRED, re-arm on the same signal
```

Exit rules (TP = entry x 0.9960, SL = entry x 1.0025 for passive legs;
opposite confirmed signal or 15:15 IST for directional trades) are implemented
in the engine and unit-tested, and apply when execution is enabled later.

## Quick start

```bash
cd live_bot
python run_bot.py                 # live paper feed, real-time (market hours)
python run_bot.py --fast          # replay a full synthetic session instantly
python run_bot.py --fast --scenario ranging   # scenarios: trending/ranging/choppy
python -m pytest tests/ -q        # 22 offline tests
```

Every cycle writes a JSON state line to `logs/bot_audit.jsonl` and prints a
status line:

```
[10:05] spot 24790 | st UP | signal BULL/CONFIRMED | trigger ARMED | hawkes 2.79
```

## Telegram alerts

Copy `.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID` (get them from @BotFather; the same helper as the STGY-01
project works: `python ../stgy01_pipeline/scripts/setup_telegram.py --token <TOKEN>`).
Every event (signal pending/confirmed, trigger armed/fired/expired/rejected,
would-execute plans) is pushed instantly. Without credentials, alerts print
to the console only.

## Configuration (.env or environment)

| Variable | Default | Purpose |
|---|---|---|
| `MOCK_SCENARIO` | `trending` | paper scenario: trending / ranging / choppy |
| `FAST` | `0` | no real-time sleeping (replays instantly) |
| `BOT_CAPITAL` | `400000` | equity used for Kelly sizing reports |
| `POLL_SECONDS` | `5` | loop cadence between candle checks |
| `TELEGRAM_BOT_TOKEN` | *(empty)* | Telegram bot token (empty = console only) |
| `TELEGRAM_CHAT_ID` | *(empty)* | Telegram chat id |
| `FYERS_CLIENT_ID` / `FYERS_ACCESS_TOKEN` | *(empty)* | real-broker adapter (not yet implemented) |

All strategy thresholds live in `livebot/constants.py`.

## Project layout

```
run_bot.py                  entry point: live 2M-close loop (monitor-only)
livebot/
  ist.py                    IST clock + candle-boundary math
  constants.py              all strategy thresholds (single source of truth)
  indicators.py             supertrend (10M) + Hawkes intensity (15M)
  strategy.py               StrategyEngine: signal/trigger/position state machine
  strikes.py                Section 5.3 selection + rolling Kelly sizing
  config.py / notify.py     settings + Telegram/console alerts
  providers/
    paper.py                deterministic simulated NIFTY feed (default)
    fyers.py                real-broker adapter skeleton (fill in before live)
tests/                      offline unit + flow tests (22)
```

## Going truly live later

1. Implement `FyersProvider` methods in `livebot/providers/fyers.py`
   (history, option chain, quotes) and point `run_bot.py` at `--mode fyers`.
2. Only then wire execution — the engine already supports position tracking
   and all exit rules; the monitor-only report block in `run_bot.py` is the
   single place where an order would be sent.

## Documented simplifications (paper provider)

- Candles are a seeded random walk per scenario (reproducible); premiums and
  deltas are closed-form proxies tuned so the 0.35d/0.15d arming and the
  85-premium/37-45 band selection behave like the doc describes. They are not
  a market model.
- 15M bars are approximated as 7x2M resamples (the 15M Hawkes gate only needs
  a stable event proxy).
- BULL -> passive put-credit spread, BEAR -> directional spread mapping lives
  in `constants.py`.
