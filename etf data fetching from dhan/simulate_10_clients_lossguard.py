#!/usr/bin/env python3
"""
10-CLIENT STAGGERED PORTFOLIO SIMULATION (loss-guard strategy)
==============================================================
Client A starts trading on 2024-01-01. Every 15 calendar days the next
client joins (Client B, C, ... J), each with their own independent
INR 100,000 portfolio running the FULL loss-guard engine:

  • Max INR 50,000 per ETF, 5 slots, full-entry-or-skip
  • New entries funded by free cash first, then ONLY >+2% profitable
    positions are reduced — losers are never cut for allocation
  • Exits only above +15% profit with the SMA30 exit signal; everything
    below the gate is carried; 10-day aged-trade logic intact
  • INR 25,000 drawdown circuit breaker per client (independent)

Because each client starts on a different date, they see different signals,
enter at different prices, and hold different trades — exactly like 10 real
clients onboarding 15 days apart.

Outputs (weekly_sma_30_testing/clients_10/):
  client_01_a_trades.csv ... client_10_j_trades.csv   per-client trade logs
  all_clients_trades.csv                              every trade tagged with client
  clients_summary.csv                                 one row per client

Run:  .venv/Scripts/python.exe simulate_10_clients_lossguard.py
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent

NUM_CLIENTS = 10
STAGGER_DAYS = 15
BASE_START = pd.Timestamp("2024-01-01")
CLIENT_LETTERS = "ABCDEFGHIJ"
# Fixed window per client: pass a number of years as argv[1], e.g.
#   .venv/Scripts/python.exe simulate_10_clients_lossguard.py 1
# runs EACH CLIENT for exactly 1 year from their start date.
# Run with no argument = each client trades to the end of the data.
YEARS_PER_CLIENT = float(sys.argv[1]) if len(sys.argv) > 1 else None
OUT_DIR = (ROOT / "weekly_sma_30_testing" / "clients_10"
           / (f"{YEARS_PER_CLIENT:g}yr_window" if YEARS_PER_CLIENT else "full_run"))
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
    print("10-CLIENT STAGGERED SIMULATION — LOSS-GUARD SMA30 ETF STRATEGY")
    print("=" * 78)

    # LAYER 1 once — signals are market-wide; each client consumes them
    # only from their own start date
    print("\nGenerating signals (Layer 1, shared) …")
    etf_map, _, _ = eng.generate_signals()

    # Trading calendar for start-date resolution
    cal = eng.fetch_daily_ohlcv_data("NIFTYBEES")
    cal_dates = cal.set_index("Date").index

    all_trades: list = []
    summary_rows: list = []

    for idx in range(NUM_CLIENTS):
        letter = CLIENT_LETTERS[idx]
        client_id = f"client_{idx + 1:02d}_{letter.lower()}"
        requested = BASE_START + pd.Timedelta(days=STAGGER_DAYS * idx)
        start = first_trading_day_on_or_after(requested)
        start_str = start.strftime("%Y-%m-%d")

        print(f"\n[{idx + 1:02d}/{NUM_CLIENTS}] {client_id}  "
              f"(requested {requested.date()}, first trading day {start_str})")
        engine = eng.run_backtest(etf_map, start_date=start_str)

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
            "full_exits": engine.total_full_exits,
            "partial_rebalance_sells": engine.total_partial_rebalances,
            "positions_protected": engine.total_positions_protected,
            "entries_skipped": engine.total_entries_skipped,
            "exits_held_profit_gate": engine.total_exits_held,
            "exits_held_age_rule": engine.total_exits_age_held,
            "drawdown_halts": engine.total_drawdown_halts,
            "max_concurrent_positions": engine.max_concurrent_seen,
        })

    combined = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    combined_path = OUT_DIR / "all_clients_trades.csv"
    combined.to_csv(combined_path, index=False)

    summary = pd.DataFrame(summary_rows)
    summary_path = OUT_DIR / "clients_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 78)
    print("PER-CLIENT SUMMARY")
    print("=" * 78)
    print(summary[["client_id", "start_date", "final_equity", "total_return_pct",
                   "completed_trades", "win_rate_pct", "drawdown_halts"]].to_string(index=False))
    agg_final = summary["final_equity"].sum()
    agg_pnl = summary["total_realized_pnl"].sum()
    print("-" * 78)
    print(f"Aggregate across 10 clients: final equity INR {agg_final:,.2f} "
          f"| total P&L INR {agg_pnl:,.2f} "
          f"| avg return {summary['total_return_pct'].mean():+.2f}%")
    print(f"Saved -> {combined_path}")
    print(f"Saved -> {summary_path}")


if __name__ == "__main__":
    main()
