# STGY-01 Live Monitor — NIFTY 50 Multi-Timeframe Credit Spread System

A production-grade, stateful **LangGraph RAG pipeline** that monitors the
STGY-01 / BULL-BEAR-DERV v1.1 algo-trading strategy in live trading.
It retrieves strategy rules from a Chroma vector store, evaluates live market
data against them, makes PASS / FAIL / HALT monitoring decisions, gates the
irreversible `order_fire` node behind a human-in-the-loop approval interrupt,
and persists every cycle through a Postgres checkpointer for durability and audit.

## Architecture

```
                 +------------------+      staleness / fetch error
                 |   data_ingest    |----------------------------+
                 +--------+---------+                            |
                          | continue (data fresh)                |
                          v                                      v
                 +------------------+                     +-------------+
                 |  rag_retrieve    |                     |    halt     |
                 +--------+---------+                     +------+------+
                          |                                       |
                          v                                       v
                 +------------------+                     +------------------+
   NO_SIGNAL /   | signal_validator |  CONFIRMED          |  alert_emitter   |
   PENDING /     +--------+---------+----------+          +--------+---------+
   DISCARDED              | fail                 | pass             |
                          v                    v                  v
                 +------------------+   +------------------+  +------------------+
                 |  risk_guardian   |   | option_validator |  |   audit_logger   |
                 +--------+---------+   +--------+---------+  +--------+---------+
                          |                 | pass/fail                |
                          |                 v                          | loop
                          |        +------------------+              |
                          |        |  hawkeye_filter  |              |
                          |        +--------+---------+              |
                          |                 | pass/fail              |
                          |                 v                        v
                          |        +------------------+      (back to data_ingest)
                          |        | position_sizing  |   end: halted / market closed /
                          |        +--------+---------+        cycle >= max_cycles
                          |                 |
                          |                 v
                          |        +------------------+
                          |        |  risk_guardian   |  HARD BREACH -> halt
                          |        +--------+---------+  constraints -> drop candidate
                          |                 | trade_candidate
                          |                 v
                          |        +------------------+   interrupt()
                          |        |    order_fire    |<-- "Approve order fire? [y/n]"
                          |        +--------+---------+
                          |                 |
                          v                 v
                 +------------------+   +------------------+
                 |   pnl_monitor    |-->|  alert_emitter   |  (only on PnL events)
                 +------------------+   +------------------+
```

- Solid edges: fixed pipeline order. Dashed decisions: conditional edges driven by
  pure router functions (`stgy01/routers.py`) reading runtime state.
- The **loop-back edge** (`audit_logger -> data_ingest`) honors
  `max_cycles_per_invoke` (default 1): one graph invocation = one monitoring
  cycle, and the external 30-second loop in `run_monitor.py` drives cadence.
- `halt -> alert_emitter`: owner notification flows through the alert emitter on
  every halt path.

## Key design decisions

1. **Deterministic decisions, LLM rationale.** The PASS/FAIL/HALT decisions are
   made by an auditable deterministic rule engine (`stgy01/constants.py` is the
   single source of truth). The LLM only *augments* each decision with a
   human-readable rationale built from the retrieved rule chunks plus live facts
   (`stgy01/llm.py`). Without `OPENAI_API_KEY` a deterministic template fallback
   with the same `invoke(str) -> str` interface is used, so the pipeline always
   runs offline and decisions are 100% reproducible.
2. **Authoritative values over the docx.** The source document
   (`NIFTY_Algo_Strategy_Draft_v1 (2).docx`) has internal inconsistencies; the
   curated sections in `stgy01/rag/sections.py` resolve them:
   - Position sizing window = **15 trades** (a stray "25" in the doc is superseded).
   - Spread compression trigger = **initial − 10 points**, max wait **1 hour**.
   - Spread value band **37–45**; above 45 → **one strike lower**; below 37 →
     **250-point** long-leg distance.
   - Win-rate gap **35–37%** is unspecified → treated as **125** (conservative).
   - No trade history → default quantity **265**.
3. **Postgres checkpointer with loud MemorySaver fallback.** State (signal
   windows, option plans, trade history, risk counters) persists across cycles
   and restarts via `langgraph-checkpoint-postgres`. If Postgres is unreachable,
   the pipeline prints a loud warning and falls back to `MemorySaver` so the demo
   always runs — but nothing survives a restart.
4. **Human-in-the-loop order gate.** `order_fire` is irreversible, so the node
   itself pauses via LangGraph's dynamic `interrupt()`, surfacing the order
   plan (spread type, strikes, quantity) to the caller. The runner prints the
   plan and either prompts `[y/n]`, or auto-approves with `AUTO_APPROVE=1`
   / `--auto-approve`, then resumes the graph with
   `Command(resume=True|False)`. The decision is injected at the interrupt
   call site and checkpointed; `order_fire` always resets `approval` back to
   `"pending"` after consuming it.
5. **Margin proxy.** Capital utilization is estimated as
   `qty x (short_strike - long_strike)` and capped at 50% of base capital. This
   is a documented proxy, not a broker margin model.
6. **Market-hours loop.** One cycle every `POLL_SECONDS` (default 30s) during
   09:15–15:30 IST; `--ignore-market-hours` forces `market_open=True` for demos.
   No new entries after `NO_NEW_ENTRIES_AFTER` (default 15:00); MIS square-off at
   15:15 is handled by `pnl_monitor`.

## Setup

```bash
cd "e:/rag folder/stgy01_pipeline"
python -m pip install -r requirements.txt

# Postgres for durable checkpoints (optional — falls back to MemorySaver)
docker compose up -d

# Build the vector store (curated rules + best-effort docx paragraphs)
python scripts/ingest_strategy.py
```

The first Chroma use downloads a local ONNX embedding model (~80MB,
`DefaultEmbeddingFunction`) — no API key required.

Copy `.env.example` to `.env` (or export the variables) to customize behavior.

## Running

```bash
# Full demo: pass scenario, auto-approved order, 4 cycles, no sleep
AUTO_APPROVE=1 python run_monitor.py --cycles 4 --no-sleep --ignore-market-hours --scenario pass

# Stale-data halt path
python run_monitor.py --cycles 2 --no-sleep --ignore-market-hours --scenario stale

# Hawkeye rejection (no order will ever fire)
python run_monitor.py --cycles 3 --no-sleep --ignore-market-hours --scenario fail_hawkeye

# Interactive HITL approval
python run_monitor.py --cycles 3 --no-sleep --ignore-market-hours --scenario pass

# Fresh state (reset checkpoint) with a custom thread
python run_monitor.py --cycles 2 --no-sleep --ignore-market-hours --fresh --thread-id demo-1
```

Logs are written to `logs/audit.jsonl` (one JSON line per cycle) and
`logs/alerts.log`.

### Telegram alerts

Every alert is also pushed to your Telegram when configured (pure stdlib Bot
API client in `stgy01/notify/telegram.py`; delivery is best-effort — a failed
send logs a warning and never breaks the monitoring loop):

1. In Telegram, open **@BotFather**, send `/newbot`, follow the prompts, and
   copy the token (looks like `123456:ABC-DEF...`).
2. Run the helper twice — once with the token, then send your new bot any
   message ("hi") and run it again to resolve your chat ID:

```bash
python scripts/setup_telegram.py --token <TOKEN>
# ... open your bot in Telegram, send it a message, then re-run:
python scripts/setup_telegram.py --token <TOKEN>
```

3. Put both values in `.env` (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) or
   export them. Unset/empty values simply skip Telegram (logs/stdout still work).

A webhook sink for Slack/Teams can be added the same way through
`runtime.get_notifier()`.

### Human-in-the-loop flow

When `order_fire` interrupts, `graph.invoke()` returns a `__interrupt__` entry
whose value is the order plan (spread type, strikes, quantity, spread value).
`run_monitor.py` prints it, prompts `Approve order fire? [y/n]` (or
auto-approves), and resumes with `graph.invoke(Command(resume=<bool>), config)`
so the decision is injected at the `interrupt()` call site inside the node —
checkpointed as part of the graph state and replayable via the thread history.
Rejection marks the order `REJECTED`, fires an alert, and clears the candidate.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/stgy01` | Postgres checkpointer DSN |
| `OPENAI_API_KEY` | *(empty)* | Enables ChatOpenAI rationale generation |
| `OPENAI_BASE_URL` | *(empty)* | Custom OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Model for rationales |
| `MARKET_PROVIDER` | `mock` | Provider key (mock implemented) |
| `MOCK_SCENARIO` | `pass` | `pass` / `fail_hawkeye` / `random` / `stale` |
| `POLL_SECONDS` | `30` | Delay between monitoring cycles |
| `AUTO_APPROVE` | `0` | Auto-approve the order_fire interrupt |
| `CHROMA_DIR` | `./chroma_db` | Chroma persistence directory |
| `NO_NEW_ENTRIES_AFTER` | `15:00` | Cutoff for new candidates (IST) |
| `MAX_CONSECUTIVE_LOSSES` | `3` | Consecutive losses before HALT |
| `TELEGRAM_BOT_TOKEN` | *(empty)* | Bot token from @BotFather; empty disables Telegram |
| `TELEGRAM_CHAT_ID` | *(empty)* | Target chat id (see `scripts/setup_telegram.py`) |

All strategy thresholds live in `stgy01/constants.py`.

## Tests

```bash
python -m pytest tests/ -q
```

Tests run fully offline: they inject mock market providers via
`runtime.configure()`, use a temporary `CHROMA_DIR` for the vector store, and
compile the graph with `MemorySaver`.

## Project layout

```
run_monitor.py            entry point: 30s monitoring loop + HITL gate
scripts/ingest_strategy.py  build the Chroma store from curated rules (+ docx)
stgy01/
  config.py / constants.py / state.py / runtime.py / routers.py / graph.py
  checkpoint.py           PostgresSaver with MemorySaver fallback
  llm.py                  rationale generator (ChatOpenAI or deterministic)
  rag/                    curated rule sections + Chroma store + retriever
  market/                 MarketSnapshot model, provider protocol, mock scenarios
  nodes/                  the 11 pipeline nodes
tests/                    offline pytest suite (routers, nodes, end-to-end graph)
```
