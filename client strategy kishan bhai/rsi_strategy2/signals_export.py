"""Export the trade ledger as an alternating signal stream.

Long trades  -> BUY (entry) then SELL (exit)
Short trades -> SHORT (entry) then COVER (exit)

Trades never overlap, so signals strictly alternate entry/exit in time order.
"""
from __future__ import annotations

import os

import pandas as pd


def build_signals(ledger: pd.DataFrame, debug: pd.DataFrame) -> pd.DataFrame:
    """Full signal stream: BUY/SELL for longs, SHORT/COVER for shorts.

    Each row carries the 15m candle that confirmed the trend filter and the
    trade time = open of the next 3m candle after the signal candle closed.
    Trades never overlap, so entries and exits alternate in time order.
    """
    # debug: one row per closed 3m candle; close_time == ledger signal_ts
    d = debug[["close_time", "confirmed_15m_candle"]].drop_duplicates("close_time")
    rows = []
    for _, t in ledger.iterrows():
        if t["direction"] == "LONG":
            sigs = (("BUY", t["signal_ts"], t["entry_ts"], t["entry_price"],
                     t["rsi_3m_at_entry"], t["rsi_15m_at_entry"]),
                    ("SELL", t["exit_signal_ts"], t["exit_ts"], t["exit_price"],
                     t["rsi_3m_at_exit"], None))
        else:
            sigs = (("SHORT", t["signal_ts"], t["entry_ts"], t["entry_price"],
                     t["rsi_3m_at_entry"], t["rsi_15m_at_entry"]),
                    ("COVER", t["exit_signal_ts"], t["exit_ts"], t["exit_price"],
                     t["rsi_3m_at_exit"], None))
        for sig, sig_ts, ts, price, rsi3, rsi15 in sigs:
            m = d[d["close_time"] == sig_ts]
            conf15 = m["confirmed_15m_candle"].iloc[0] if len(m) else pd.NaT
            rows.append({
                "signal": sig,
                "signal_candle_close": sig_ts,      # 3m candle close -> signal
                "trade_time": ts,                    # next 3m candle open (fill)
                "price": price,
                "confirmed_15m_candle": conf15,      # 15m candle confirming trend
                "rsi_15m": rsi15,
                "rsi_3m": rsi3,
                "trade_id": t["trade_id"],
            })
    out = pd.DataFrame(rows).sort_values("trade_time").reset_index(drop=True)
    return out


def main(ledger_path="rsi_strategy2/output/trade_ledger.csv",
         debug_path="rsi_strategy2/output/debug_log.csv",
         out_dir="rsi_strategy2/output"):
    ledger = pd.read_csv(ledger_path, parse_dates=["entry_ts", "exit_ts",
                                                   "signal_ts", "exit_signal_ts"])
    debug = pd.read_csv(debug_path, parse_dates=["close_time", "confirmed_15m_candle"])
    sig = build_signals(ledger, debug)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "signals.csv")
    sig.to_csv(path, index=False)
    # sanity: entries (BUY/SHORT) and exits (SELL/COVER) must alternate
    is_entry = sig["signal"].isin(["BUY", "SHORT"]).tolist()
    assert all(e == (i % 2 == 0) for i, e in enumerate(is_entry)), "not alternating!"
    print(f"{len(sig)} signals ({sig['signal'].value_counts().to_dict()}) -> {path}")


if __name__ == "__main__":
    main()
