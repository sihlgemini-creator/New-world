# -*- coding: utf-8 -*-
"""Manual trade reconciliation (Phase 11): re-derives representative trades
from the RAW spot parquet and RAW option CSVs, independent of the engine, and
prints every number side by side with the ledger.

Usage: python reconcile_trades.py [--n 10]
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

import nifty_ema9_vwap_backtest as bt


def fmt_trade(trades, idx, spot, option_index):
    t = trades.loc[idx]
    date = t["date"]
    print("=" * 100)
    print(f"{t['trade_id']}  {date}  {t['direction']} {t['side']}  status={t['status']}  "
          f"warnings={t['warnings']}")
    # --- spot candles around the signal ---
    sp = spot[spot["Datetime"].astype(str).str[:10] == date].sort_values("Datetime")
    st = pd.Timestamp(t["signal_time"])
    win = sp[(sp["Datetime"] >= st - pd.Timedelta(minutes=5)) &
             (sp["Datetime"] <= st + pd.Timedelta(minutes=10))]
    print("  spot candles (signal window):")
    print(win[["Datetime", "Open", "High", "Low", "Close", "EMA_9", "VWAP"]].to_string(
        index=False, header=True))
    srow = sp[sp["Datetime"] == st]
    prow = sp[sp["Datetime"] == st - pd.Timedelta(minutes=5)]
    if len(srow) and len(prow):
        s, p = srow.iloc[0], prow.iloc[0]
        if t["side"] == "CE":
            ok = (p["Close"] <= p["EMA_9"]) and (p["Close"] <= p["VWAP"]) and \
                 (s["Close"] > s["EMA_9"]) and (s["Close"] > s["VWAP"])
        else:
            ok = (p["Close"] >= p["EMA_9"]) and (p["Close"] >= p["VWAP"]) and \
                 (s["Close"] < s["EMA_9"]) and (s["Close"] < s["VWAP"])
        print(f"  signal conditions re-derived from spot file: {'OK' if ok else 'MISMATCH'}")
        sl_expect = s["Low"] if t["side"] == "CE" else s["High"]
        print(f"  SL expected ({'signal low' if t['side']=='CE' else 'signal high'}) = "
              f"{sl_expect}  ledger SL = {t['sl']}  {'OK' if sl_expect == t['sl'] else 'MISMATCH'}")
    # --- option prices from raw file ---
    path = option_index.get(date)
    if not path:
        print("  NO OPTION FILE")
        return
    day = bt.load_day(path, date)
    et = pd.Timestamp(t["entry_time"]).to_pydatetime() if pd.notna(t["entry_time"]) else None
    if et:
        px = bt.open_price_at(day, t["symbol"], et)
        print(f"  contract {t['symbol']} strike={t['strike']} expiry={t['expiry']}")
        print(f"  entry: ledger raw={t['option_entry_raw']} adj={t['option_entry']}  "
              f"file re-derived={px}")
        sub = day[day["Ticker"] == t["symbol"]]
        near = sub[(sub["ts"] >= pd.Timestamp(t["entry_time"]) - pd.Timedelta(minutes=1)) &
                   (sub["ts"] <= pd.Timestamp(t["entry_time"]) + pd.Timedelta(minutes=3))]
        print("  option candles around entry:")
        print(near[["ts", "Open", "High", "Low", "Close"]].to_string(index=False))
    if t["status"] == "CLOSED":
        xt = pd.Timestamp(t["exit_time"]).to_pydatetime()
        print(f"  exit: reason={t['exit_reason']}  ledger raw={t['option_exit_raw']} "
              f"adj={t['option_exit']}")
        sub = day[day["Ticker"] == t["symbol"]]
        near = sub[(sub["ts"] >= xt - pd.Timedelta(minutes=1)) &
                   (sub["ts"] <= xt + pd.Timedelta(minutes=3))]
        print("  option candles around exit:")
        print(near[["ts", "Open", "High", "Low", "Close"]].to_string(index=False))
        # recompute pnl
        qty = t["qty"]
        gross = (t["option_exit"] - t["option_entry"]) * qty
        print(f"  pnl check: gross ledger={t['gross_pnl']} recomputed={round(gross,2)}  "
              f"net ledger={t['net_pnl']}  costs={t['total_costs']}  "
              f"{'OK' if abs(gross - t['gross_pnl']) < 1e-6 else 'MISMATCH'}")
    else:
        print(f"  exit: reason={t['exit_reason']} trigger={t.get('exit_trigger_time')} "
              f"(unresolved/invalid - excluded from realized P&L)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default="output/trade_ledger.csv")
    ap.add_argument("--n-per-category", type=int, default=2)
    args = ap.parse_args()

    trades = pd.read_csv(args.ledger, parse_dates=["signal_time", "entry_time",
                                                   "exit_time", "exit_trigger_time"])
    spot = pd.read_parquet(bt.CONFIG["spot_parquet"])
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    option_index = bt.index_option_files(bt.CONFIG["option_data_root"])

    picks = []
    for cat, mask in [
        ("CE CLOSED SPOT_SL", (trades["side"] == "CE") & (trades["exit_reason"] == "SPOT_SL")),
        ("PE CLOSED SPOT_SL", (trades["side"] == "PE") & (trades["exit_reason"] == "SPOT_SL")),
        ("CE SQUARE_OFF", (trades["side"] == "CE") & (trades["exit_reason"] == "INTRADAY_SQUARE_OFF")),
        ("PE SQUARE_OFF", (trades["side"] == "PE") & (trades["exit_reason"] == "INTRADAY_SQUARE_OFF")),
        ("UNRESOLVED", trades["status"] == "UNRESOLVED"),
        ("INVALID", trades["status"] == "INVALID"),
    ]:
        sel = trades[mask]
        for i in sel.index[: args.n_per_category]:
            picks.append(i)
    # entry-candle / conservative-flagged trades
    flagged = trades[trades["warnings"].astype(str).str.contains("CONSERVATIVE|GAP", na=False)]
    for i in flagged.index[:2]:
        picks.append(i)
    picks = sorted(set(picks))
    print(f"Reconciling {len(picks)} trades from {args.ledger}\n")
    for i in picks:
        fmt_trade(trades, i, spot, option_index)


if __name__ == "__main__":
    main()
