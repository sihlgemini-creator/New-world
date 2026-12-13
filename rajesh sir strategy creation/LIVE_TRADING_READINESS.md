# Live Trading Readiness Checklist

**Live trading is currently DISABLED.** The broker adapter
(`adapters/saral_client.py`, `TradetronAdapter`) is UNVERIFIED and all its
methods raise `NotImplementedError`. The paper simulator is the only active
execution path. Do not enable live trading until every item below is checked
and the operator sign-off is recorded.

## Verification checklist

- [ ] **OAuth / authentication verified** — OAuth 2.0 flow completed with the broker; token issuance, refresh, and expiry behavior confirmed in sandbox.
- [ ] **Market-data endpoints verified against docs** — quote/LTP subscription endpoints tested against the official API documentation; field names, units, and tick sizes confirmed.
- [ ] **Order placement verified** — live (sandbox) order placement tested for both BUY and SELL, limit and market order types; returned order IDs parsed and tracked correctly.
- [ ] **Order status / trades / positions verified** — order-status polling, trade-book, and positions endpoints reconciled with known sandbox activity.
- [ ] **Reconciliation tested** — internal ledger (`core/ledger.py`) reconciles exactly against broker trades/positions over extended paper and sandbox runs, including partial fills, rejections, and restarts.
- [ ] **Risk limits tested** — max order value, daily loss limit, max open orders, and max position size enforced and verified under breach conditions.
- [ ] **Emergency stop tested** — kill-switch halts all new orders and cancels open orders within the required time; verified end-to-end in sandbox.
- [ ] **Operator approval sign-off** — a responsible operator has reviewed all of the above evidence and explicitly approved enabling live trading (record date, name, and evidence links here).

## Sign-off record

| Item | Result | Date | Operator |
|------|--------|------|----------|
| (pending) | | | |
