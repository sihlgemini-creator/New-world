#!/usr/bin/env python3
"""
2024 CALENDAR-YEAR STAGGERED CLIENT SIMULATION (loss-guard strategy)
====================================================================
A new client joins every 15 days starting 2024-01-01. Each client gets
their own INR 100,000 and runs the FULL loss-guard engine from their
join date until 2024-12-31:

  • Max INR 50,000 per ETF, 5 slots, full-entry-or-skip
  • New entries funded by free cash first, then ONLY >+2% profitable
    positions reduced — losers never cut for allocation
  • Exits only above +15% profit with the SMA30 exit signal; below the
    gate positions are carried; 10-day aged-trade logic intact
  • INR 25,000 drawdown circuit breaker per client (independent)

Clients joining between the same two weekly signal events hold identical
trades (the strategy is weekly) — that is expected behaviour.

Outputs (weekly_sma_30_testing/clients_2024/):
  client_01_trades.csv ... client_25_trades.csv   per-client trade logs
  all_clients_trades.csv                          every trade tagged with client
  clients_summary.csv                             one row per client

Run:  .venv/Scripts/python.exe simulate_clients_2024.py
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent

STAGGER_DAYS = 15
BASE_START = pd.Timestamp("2024-01-01")
JOIN_END = "2024-12-31"   # clients keep joining every 15 days through 2024 (25 clients)
# Trading end date as argv[1] (default: 2024-12-31). Pass a far date such as
# 2026-12-31 to let every client keep trading until the data runs out.
END_DATE = sys.argv[1] if len(sys.argv) > 1 else "2024-12-31"
OUT_DIR = ROOT / "weekly_sma_30_testing" / f"clients_2024_through_{END_DATE[:7].replace('-', '')}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "lossguard_engine", ROOT / "sma etf index 50pct lossguard engine.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)


def first_trading_day_on_or_after(ts: pd.Timestamp) -> pd.Timestamp:
    cal = eng.fetch_daily_ohlcv_data("NIFTYBEES")
    dates = cal.set_index("Date").index
    later = dates[dates >= ts]
    return later[0] if len(later) else dates[-1]


def main() -> None:
    print("=" * 78)
    print("2024 CALENDAR-YEAR STAGGERED CLIENT SIMULATION — LOSS-GUARD STRATEGY")
    print("=" * 78)

    print("\nGenerating signals (Layer 1, shared) …")
    etf_map, _, _ = eng.generate_signals()

    # client start dates: every 15 days from 2024-01-01, up to 2024-12-31
    starts = []
    k = 0
    while True:
        requested = BASE_START + pd.Timedelta(days=STAGGER_DAYS * k)
        if requested > pd.Timestamp(JOIN_END):
            break
        starts.append(first_trading_day_on_or_after(requested))
        k += 1
    print(f"Clients joining in 2024 (every {STAGGER_DAYS} days): {len(starts)}")

    all_trades: list = []
    summary_rows: list = []

    for idx, start in enumerate(starts):
        client_id = f"client_{idx + 1:02d}"
        start_str = start.strftime("%Y-%m-%d")

        print(f"\n[{idx + 1:02d}/{len(starts)}] {client_id}  start {start_str} "
              f"-> {END_DATE}")
        engine = eng.run_backtest(etf_map, start_date=start_str, end_date=END_DATE)

        trades = pd.DataFrame(engine.trade_ledger)
        if not trades.empty:
            trades.insert(0, "client_id", client_id)
            trades.insert(1, "client_start_date", start_str)
            all_trades.append(trades)
            trades.to_csv(OUT_DIR / f"{client_id}_trades.csv", index=False)

        wins = int(trades["is_win"].sum()) if not trades.empty else 0
        n = len(trades)
        summary_rows.append({
            "client_id": client_id,
            "start_date": start_str,
            "end_date": END_DATE,
            "initial_capital": eng.INITIAL_CAPITAL,
            "final_equity": round(engine.portfolio_equity(), 2),
            "total_return_pct": round(
                (engine.portfolio_equity() / eng.INITIAL_CAPITAL - 1) * 100, 2),
            "completed_trades": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate_pct": round(wins / n * 100, 1) if n else 0.0,
            "total_realized_pnl": round(trades["realized_pnl_inr"].sum(), 2) if n else 0.0,
            "new_entries": engine.total_entries,
            "partial_rebalance_sells": engine.total_partial_rebalances,
            "positions_protected": engine.total_positions_protected,
            "entries_skipped": engine.total_entries_skipped,
            "exits_held_profit_gate": engine.total_exits_held,
            "drawdown_halts": engine.total_drawdown_halts,
        })

    combined = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    combined.to_csv(OUT_DIR / "all_clients_trades.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "clients_summary.csv", index=False)

    print("\n" + "=" * 78)
    print("2024 CLIENT SUMMARY")
    print("=" * 78)
    print(summary[["client_id", "start_date", "final_equity", "total_return_pct",
                   "completed_trades", "win_rate_pct", "drawdown_halts"]].to_string(index=False))
    print("-" * 78)
    print(f"Clients: {len(summary)} | Total invested: INR {summary['initial_capital'].sum():,.0f}")
    print(f"Aggregate final equity: INR {summary['final_equity'].sum():,.2f}")
    print(f"Aggregate P&L:          INR {summary['final_equity'].sum() - summary['initial_capital'].sum():,.2f}")
    print(f"Average client return:  {summary['total_return_pct'].mean():+.2f}%")
    print(f"Best client:  {summary['total_return_pct'].max():+.2f}% | "
          f"Worst client: {summary['total_return_pct'].min():+.2f}%")
    print(f"Saved -> {OUT_DIR / 'all_clients_trades.csv'}")
    print(f"Saved -> {OUT_DIR / 'clients_summary.csv'}")


if __name__ == "__main__":
    main()
