import warnings
warnings.filterwarnings("ignore")
from optimizer.vb_strategy import load_csv, run_backtest
from optimizer.metrics import compute_metrics

df = load_csv("sensex spot/SENSEX_9m.csv")
trades, equity, final_equity = run_backtest(
    df, vb_per=48, vb_mult=2.2, use_sltp=True,
    sl_pct=5.0, tp_pct=1.0, qty_pct=25
)
metrics = compute_metrics(trades, equity, df["Datetime"], 100_000)
print(f"Full data trades: {metrics['total_trades']}  WR: {metrics['win_rate']:.2%}  PF: {metrics['profit_factor']:.3f}")
print(f"CAGR: {metrics['cagr']:.2f}%  DD: {metrics['max_drawdown']:.2%}  Net: {metrics['net_profit']:.2f}")
print("\nLast 20 trades:")
print(trades[["entry_time", "exit_time", "entry_price", "exit_price", "pnl", "is_win"]].tail(20).to_string(index=False))
print("\nTrade distribution by year:")
trades["year"] = trades["entry_time"].dt.year
print(trades.groupby("year").agg({"pnl": ["count", "sum", "mean"], "is_win": "mean"}))
