# Platform Backend (Milestone B)

Structured backend: exact price-ladder engine, SQLAlchemy persistence,
FastAPI app on **port 8100** (separate from the old prototype's
`api/server.py` — do not run both on the same port).

## Layout

- `backend/app/strategies/price_ladder/` — pure-stdlib engine
  (start / on_fill / on_reject / snapshot / restore, inventory, buyback,
  risk limits, order state machine)
- `backend/app/database/` — `base.py` (engine/session factory) +
  `models.py` (all tables)
- `backend/app/services/ladder_service.py` — stateless engine↔DB bridge;
  the engine is rebuilt from `strategy_runtime_state` on every operation,
  so restart recovery never re-fires `start()`
- `backend/app/main.py` — FastAPI app (auth, clients, token status,
  stock search, strategy configs, session lifecycle, state, orders,
  inventory, P&L, events, paper-fill injection, WebSocket)
- `backend/alembic/` + `backend/alembic.ini` — migrations

## Database

`DATABASE_URL` env var, default:

```
sqlite:///./backend/data/platform.db
```

Tables are auto-created on app startup (`init_db()`). Alembic manages real
migrations:

```bash
alembic -c backend/alembic.ini upgrade head
alembic -c backend/alembic.ini revision --autogenerate -m "change"
```

### Switching to PostgreSQL

Install the driver (`pip install psycopg2-binary`), then:

```
DATABASE_URL=postgresql+psycopg2://user:password@host:5432/platform
alembic -c backend/alembic.ini upgrade head
```

No code changes needed — everything reads `DATABASE_URL`.

**Secrets:** broker credentials are never stored in the DB.
`broker_accounts.credentials_env_ref` holds only the NAME of an environment
variable that carries the secret.

## Run

```bash
python -m backend.app.main          # serves on 127.0.0.1:8100
# or: uvicorn backend.app.main:app --port 8100
```

## Tests

```bash
python -m pytest backend/app/tests -q
```

## Auth (Milestone B placeholder)

`POST /api/auth/login` takes `{client_code, pin}` and returns an in-memory
bearer token; PINs are stored in plaintext in `users`. **This is a demo
placeholder — real auth hardening (hashing, token expiry/refresh, rate
limiting) is pending.** Client data isolation IS enforced: a token only
accesses its own client's data (403 otherwise).

`POST /api/sessions/{id}/fills` is a **TEST/PAPER-only** endpoint that
injects fills (`is_paper=true` in `order_fills`).
