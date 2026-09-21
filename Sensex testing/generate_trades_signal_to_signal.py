"""
Generate proper alternating Buy/Sell trades from Sensex 3m Virat Bharat signals.

Rules:
- Entry at OPEN of the next candle after the signal candle
- Exit at CLOSE of the candle where the opposite signal fires
- Long trade on Buy signal -> exit on next Sell signal
- Short trade on Sell signal -> exit on next Buy signal
- Points = exit - entry for long, entry - exit for short
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from optimizer.vb_strategy import compute_vb_signals, load_csv


def generate_trades(df: pd.DataFrame, vb_per: int, vb_mult: float) -> pd.DataFrame:
    src = df["close"].values.astype(np.float64)
    long_sig, short_sig = compute_vb_signals(src, vb_per, vb_mult)

    # Build signal events: timestamp, signal type, index
    events = []
    for i in range(len(df)):
        if long_sig[i]:
            events.append({"idx": i, "signal": "BUY", "signal_time": df["Datetime"].iloc[i]})
        elif short_sig[i]:
            events.append({"idx": i, "signal": "SELL", "signal_time": df["Datetime"].iloc[i]})

    # Alternate trades: ignore repeated same-direction signals until opposite appears
    trades = []
    position = None  # None or ('LONG', entry_idx) or ('SHORT', entry_idx)
    entry_price = None

    for ev in events:
        sig = ev["signal"]
        idx = ev["idx"]

        if position is None:
            # First signal: open position on next candle
            if idx + 1 >= len(df):
                continue
            entry_price = float(df["open"].iloc[idx + 1])
            position = (sig, idx + 1)  # store entry bar index
            continue

        current_side, entry_idx = position
        if sig == current_side:
            # Same direction signal while already in trade -> ignore
            continue

        # Opposite signal: exit at close of this signal candle
        exit_price = float(df["close"].iloc[idx])
        if current_side == "BUY":
            points = exit_price - entry_price
            trade_type = "LONG"
        else:
            points = entry_price - exit_price
            trade_type = "SHORT"

        trades.append({
            "Trade #": len(trades) + 1,
            "Trade Type": trade_type,
            "Entry DateTime": df["Datetime"].iloc[entry_idx],
            "Entry Price": entry_price,
            "Exit DateTime": df["Datetime"].iloc[idx],
            "Exit Price": exit_price,
            "Points Captured": points,
            "Signal Entry Bar": df["Datetime"].iloc[idx - 1],
            "Signal Exit Bar": df["Datetime"].iloc[idx],
        })

        # Open new position in opposite direction on next candle open
        if idx + 1 < len(df):
            entry_price = float(df["open"].iloc[idx + 1])
            position = (sig, idx + 1)
        else:
            position = None

    return pd.DataFrame(trades)


def main() -> int:
    df = load_csv("sensex spot/SENSEX_3m.csv")

    vb_per = 58
    vb_mult = 6.4
    trades = generate_trades(df, vb_per, vb_mult)

    trades["Cumulative Points"] = trades["Points Captured"].cumsum()

    csv_path = Path("sensex_3m_trades_signal_to_signal.csv")
    xlsx_path = Path("sensex_3m_trades_signal_to_signal.xlsx")
    trades.to_csv(csv_path, index=False)
    trades.to_excel(xlsx_path, index=False)

    print(f"Total alternating trades: {len(trades)}")
    print(f"Long trades : {len(trades[trades['Trade Type'] == 'LONG'])}")
    print(f"Short trades: {len(trades[trades['Trade Type'] == 'SHORT'])}")
    print(f"Winning trades: {len(trades[trades['Points Captured'] > 0])}")
    print(f"Losing trades : {len(trades[trades['Points Captured'] <= 0])}")
    print(f"Net points    : {trades['Points Captured'].sum():.2f}")
    print(f"Avg points/trade: {trades['Points Captured'].mean():.2f}")
    print(f"CSV saved : {csv_path.resolve()}")
    print(f"Excel saved: {xlsx_path.resolve()}")

    print("\nFirst 25 trades:")
    print(trades.head(25).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
