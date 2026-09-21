import warnings
warnings.filterwarnings("ignore")
import itertools
import pandas as pd
from optimizer.vb_strategy import load_csv, run_backtest
from optimizer.metrics import compute_metrics

df = load_csv("sensex spot/SENSEX_5m.csv")
print(f"5m data: {len(df)} bars, {df['Datetime'].min()} to {df['Datetime'].max()}")

configs = [
    {"vb_per": 20, "vb_mult": 2.0, "use_sltp": True, "sl_pct": 0.5, "tp_pct": 1.0, "qty_pct": 10},
    {"vb_per": 30, "vb_mult": 3.0, "use_sltp": True, "sl_pct": 0.75, "tp_pct": 2.0, "qty_pct": 10},
    {"vb_per": 40, "vb_mult": 4.0, "use_sltp": True, "sl_pct": 1.0, "tp_pct": 3.0, "qty_pct": 10},
    {"vb_per": 58, "vb_mult": 6.4, "use_sltp": True, "sl_pct": 1.5, "tp_pct": 3.0, "qty_pct": 10},
    {"vb_per": 20, "vb_mult": 2.0, "use_sltp": False, "sl_pct": 0, "tp_pct": 0, "qty_pct": 10},
    {"vb_per": 40, "vb_mult": 4.0, "use_sltp": False, "sl_pct": 0, "tp_pct": 0, "qty_pct": 10},
]

for cfg in configs:
    trades, equity, final_equity = run_backtest(df, initial_capital=100_000, **cfg)
    metrics = compute_metrics(trades, equity, df["Datetime"], 100_000)
    print(f"\n{cfg}")
    print(f"  Trades={metrics['total_trades']}  WR={metrics['win_rate']:.2%}  PF={metrics['profit_factor']:.2f}  CAGR={metrics['cagr']:.1f}%  DD={metrics['max_drawdown']:.2%}  Score={metrics['score']:.4f}  Passed={metrics['passed_filters']}")

print("\n--- Quick grid: period vs multiplier (with SLTP) ---")
for per, mult in [(20,2.0),(30,2.0),(40,2.0),(50,2.0),(20,4.0),(40,4.0),(60,4.0)]:
    trades, equity, _ = run_backtest(df, vb_per=per, vb_mult=mult, use_sltp=True, sl_pct=1.0, tp_pct=2.0, qty_pct=10)
    m = compute_metrics(trades, equity, df["Datetime"], 100_000)
    print(f"P={per:3d} M={mult:.1f}  trades={m['total_trades']:4d}  WR={m['win_rate']:.1%}  PF={m['profit_factor']:.2f}  score={m['score']:.4f}")
