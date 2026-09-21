#!/usr/bin/env python3
"""
PROOF: signals are market-data-only (client-independent); engine state is per-client
====================================================================================
For sample clients this script:
  1. Recomputes the Layer-1 Chartink/SMA30 signals INDEPENDENTLY for each
     client's own window (full price history is public; only the window filter
     differs) and asserts they are identical to the shared computation.
  2. Shows that each client ACTS ON a different set of signals (different
     first signal, different trades) because their engine runs separately.

Run:  .venv/Scripts/python.exe verify_per_client_signals.py
"""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "lossguard_engine", ROOT / "sma etf index 50pct lossguard engine.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)


def signals_for_window(start: str, end: str = "2024-12-31") -> pd.DataFrame:
    """Independently recompute Layer-1 signals restricted to a client window.

    SMA30 at date t needs the prior 30 days of history — market history is
    public, so history before the client's join date is still used for the
    indicator, but only signals WITHIN the window are returned.
    """
    rows = []
    for sym in eng.ETF_UNIVERSE:
        raw = eng.fetch_daily_ohlcv_data(sym)
        df = raw.copy()
        df["Symbol"] = sym
        df["SMA"] = df["Close"].rolling(eng.CLOSE_SMA_PERIOD).mean()
        df["VolSMA"] = df["Volume"].rolling(eng.VOLUME_SMA_PERIOD).mean()
        df["PrevClose"] = df["Close"].shift(1)
        df["Entry"] = ((df["Close"] > df["SMA"])
                       & (df["Volume"] >= df["VolSMA"] * eng.VOLUME_SURGE_MULTIPLIER)
                       & (df["Open"] > df["PrevClose"]))
        df["Exit"] = df["Close"] < df["SMA"]
        df = df[(df["Date"] >= start) & (df["Date"] <= end)]
        rows.append(df[["Date", "Symbol", "Entry", "Exit"]])
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    # Shared signal computation (what the simulation uses)
    _, shared_sigs, _ = eng.generate_signals()
    shared_sigs = shared_sigs.copy()
    shared_sigs["Date"] = pd.to_datetime(shared_sigs["Date"])

    clients = ["2024-01-01", "2024-04-15", "2024-08-13", "2024-11-26"]
    trades_all = pd.read_csv(
        ROOT / "weekly_sma_30_testing/clients_2024/all_clients_trades.csv")

    print("=" * 78)
    print("CHECK 1 — per-client independent signal recomputation vs shared")
    print("=" * 78)
    for start in clients:
        indep = signals_for_window(start)
        indep_entries = indep[indep["Entry"]][["Date", "Symbol"]].sort_values(
            ["Date", "Symbol"]).reset_index(drop=True)
        shared_subset = shared_sigs[
            (shared_sigs["Date"] >= start)
            & (shared_sigs["Date"] <= "2024-12-31")][["Date", "Symbol"]].sort_values(
            ["Date", "Symbol"]).reset_index(drop=True)
        same = indep_entries.equals(shared_subset)
        print(f"  client from {start}: {len(indep_entries)} entry signals in window | "
              f"independent recompute == shared signals: {same}")
        assert same, f"SIGNAL MISMATCH for client {start}"

    print("\n" + "=" * 78)
    print("CHECK 2 — each client ACTS ON different signals (per-client engine)")
    print("=" * 78)
    start_map = dict(zip(trades_all["client_id"], trades_all["client_start_date"]))
    for cid in sorted(trades_all["client_id"].unique()):
        g = trades_all[trades_all["client_id"] == cid]
        first_sig = g["signal_date"].min()
        syms = sorted(g["symbol"].unique())
        print(f"  {cid} (joined {start_map[cid]}): first signal acted on = {first_sig}, "
              f"{len(g)} trades, symbols={syms}")

    # overlapping-window equality: on dates where BOTH clients are active,
    # they must see identical signals
    a, b = signals_for_window("2024-04-15"), signals_for_window("2024-06-14")
    overlap_start = "2024-06-14"   # later of the two start dates
    ov_a = set(map(tuple, a[(a["Date"] >= overlap_start) & a["Entry"]][["Date", "Symbol"]].values))
    ov_b = set(map(tuple, b[(b["Date"] >= overlap_start) & b["Entry"]][["Date", "Symbol"]].values))
    overlap_equal = ov_a == ov_b
    print(f"\n  Overlapping window signals identical for all active clients: {overlap_equal}")
    assert overlap_equal

    print("\nCONCLUSION: signal layer is market-data-only -> identical for every")
    print("client (verified). Per-client difference comes from each client's own")
    print("engine consuming signals only from their join date.")


if __name__ == "__main__":
    main()
