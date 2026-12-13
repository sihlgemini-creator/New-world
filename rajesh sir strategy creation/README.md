# SARAL MONEYMAKER — Price-Ladder Trading System

A deterministic, event-driven price-ladder (grid) trading system. It sells
lots of a held stock as the price rises through ladder levels and buys them
back after a fixed drop from the actual sell fill price, realizing the spread
on each completed cycle.

> ## ⚠️ WARNING — LIVE TRADING DISABLED BY DEFAULT
>
> **The broker adapter (`adapters/saral_client.py`, `TradetronAdapter`) is
> UNVERIFIED.** No endpoints are confirmed to exist; OAuth has not been
> granted; every method raises `NotImplementedError`. The paper simulator
> (`simulator/paper_market.py`) is the **only** execution path currently
> active. Do not connect this system to a live broker without completing
> every item in `LIVE_TRADING_READINESS.md`.

## Architecture

```
                +-------------------+
                |   Config (JSON)   |
                | core/config_store |
                +--------+----------+
                         |
   market ticks          v
+-----------+    +----------------+    order actions    +-------------------+
| quote feed| -->| core/ladder.py | ------------------> | simulator/        |
| (paper)   |    | PriceLadder    |                     | paper_market.py   |
+-----------+    +----------------+                     | (fills, partials, |
      ^                   ^  fill feedback               |  rejections)      |
      |                   | (on_sell_fill /              +-------------------+
      |                   |  on_buyback_fill)                     |
      |                   v                                     v
      |            +----------------+    Fill records    +----------------+
      +----------- | core/ledger.py | <----------------- | core/models.py |
                   | FillLedger     |                    | orders, fills  |
                   +----------------+                    +----------------+
```

- `core/models.py` — dataclasses/enums (`StockConfig`, `OrderRequest`, `Fill`, level states).
- `core/ladder.py` — pure, I/O-free state machine; buyback trigger is derived **only** from actual average sell fill price.
- `core/ledger.py` — FIFO-like average-cost fill ledger with realized/unrealized P&L.
- `core/config_store.py` — JSON persistence, validation, export/import.
- `simulator/paper_market.py` — deterministic simulator with fill delay, fill ratio, and rejection ratio. No broker calls.
- `adapters/saral_client.py` — **UNVERIFIED** broker adapter interface (raises `NotImplementedError`).

## Install & setup

```bash
pip install -r requirements.txt
```

## Web Dashboard (Stage 3 — Next.js)

> ## ⚠️ LIVE TRADING DISABLED
>
> The web UI is paper-trading only. `POST /api/orders` always returns
> **403 LIVE ORDERING DISABLED — SARAL API NOT VERIFIED**. There is no live
> price feed: every quote field is null and rendered as "—" (NO FEED).
> Nothing real trades.

Quickstart — two terminals:

```bash
# Terminal 1: API + trading engine (must run on your PC)
uvicorn api.server:app --port 8000

# Terminal 2: web UI
cd frontend
npm install
npm run dev        # → http://localhost:3000
```

The UI calls the API at `NEXT_PUBLIC_API_URL` (default
`http://localhost:8000`). It polls `GET /api/state` every 2s, edits config via
`POST /api/config` and `PUT /api/stocks/{symbol}`, controls paper trading via
`POST /api/trading/start | /emergency-stop`, and runs paper fills via
`POST /api/simulate`. Place-order buttons are disabled in the UI and blocked
server-side.

Production build: `cd frontend && npm run build` emits a static export in
`frontend/out/`, which the FastAPI server also serves at `http://localhost:8000/`.

**Vercel note:** only the frontend can be deployed to Vercel (static export).
The backend (trading engine, state, audit log) must stay running on your PC.
For a remotely reachable UI you would need to expose the local API through a
tunnel (e.g. `ngrok http 8000`) and set `NEXT_PUBLIC_API_URL` to the tunnel
URL at build time. The trading engine itself must always run locally.

## Dashboard (Stage 2)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Dark-themed Streamlit dashboard (`app.py`) with:

- **Top status bar** — market-data state (`DISCONNECTED — SARAL API NOT VERIFIED`,
  PAPER/NO FEED badge), trading-mode badge (PAPER), and Start/Pause/Resume/
  Emergency-Stop buttons that only flip session state and append timestamped
  JSON lines to `data/audit.log` — they never place orders.
- **Sidebar** — every `GlobalSettings` field with validation via
  `core/config_store.validate_config` before saving; save/load/export/import
  JSON (persistence under `data/`).
- **Editable stock table** — `st.data_editor` over all `StockConfig` fields,
  add/remove stocks, per-symbol ladders regenerated on save.
- **Selected-stock panel** — PAPER/NO FEED placeholders for live price and
  bid/ask (no fabricated prices), inventory/avg-price/P&L metrics from the
  ledger when paper-session fills exist.
- **Price-ladder table** — trigger/fill/status per level plus per-level
  realized gross P&L from fill data.
- **Paper simulation** — run `simulator/paper_market.py` against a
  user-supplied comma-separated price series (clearly labeled simulated).

## Running tests

```bash
python -m pytest tests -q
```

## Live trading readiness

Before enabling live trading, every item in
[`LIVE_TRADING_READINESS.md`](LIVE_TRADING_READINESS.md) must be completed
and signed off. Until then, treat this repository as paper-trading only.
