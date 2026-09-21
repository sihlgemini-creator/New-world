import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
from optimizer.vb_strategy import load_csv, run_backtest, run_backtest_with_signals

df = load_csv("sensex spot/SENSEX_9m.csv")

print("=== Virat Bharat signal entries (P=48 M=2.2 SL=5% TP=1%) ===")
trades, equity, _ = run_backtest(df, vb_per=48, vb_mult=2.2, use_sltp=True, sl_pct=5.0, tp_pct=1.0, qty_pct=25)
print(f"Trades: {len(trades)}  Win rate: {(trades['pnl']>0).mean()*100:.2f}%")

print("\n=== Random long entries at every bar (same SL=5% TP=1%) ===")
long_sig = np.ones(len(df), dtype=bool)
short_sig = np.zeros(len(df), dtype=bool)
trades_rand, _, _ = run_backtest_with_signals(df, long_sig, short_sig, use_sltp=True, sl_pct=5.0, tp_pct=1.0, qty_pct=25)
print(f"Trades: {len(trades_rand)}  Win rate: {(trades_rand['pnl']>0).mean()*100:.2f}%")

print("\n=== Long entries only when close > open (same SL/TP) ===")
close = df["close"].values
openp = df["open"].values
long_sig_up = np.zeros(len(df), dtype=bool)
long_sig_up[1:] = close[1:] > openp[1:]
trades_up, _, _ = run_backtest_with_signals(df, long_sig_up, short_sig, use_sltp=True, sl_pct=5.0, tp_pct=1.0, qty_pct=25)
print(f"Trades: {len(trades_up)}  Win rate: {(trades_up['pnl']>0).mean()*100:.2f}%")

print("\n=== VB loss trades ===")
losses = trades[trades["pnl"] <= 0]
print(losses[["entry_time", "exit_time", "entry_price", "exit_price", "pnl", "holding_bars"]].to_string(index=False))

print("\n=== Yearly summary VB ===")
trades["year"] = trades["entry_time"].dt.year
print(trades.groupby("year").agg({"pnl": ["count", "sum", "mean"], "is_win": "mean"}))
