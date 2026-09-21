import warnings
warnings.filterwarnings("ignore")
import sys
import itertools
import pandas as pd
from optimizer.vb_strategy import load_csv, run_backtest
from optimizer.metrics import compute_metrics

print("Loading 5m data...", flush=True)
df = load_csv("sensex spot/SENSEX_5m.csv")
print(f"Loaded {len(df)} bars", flush=True)

# Very small targeted grid
pers = [14, 18, 22, 26]
mults = [1.5, 2.0, 2.5]
sls = [0.5, 1.0, 1.5]
tps = [1.5, 2.0, 2.5]
qtys = [10]

results = []
count = 0
n_total = len(pers)*len(mults)*len(sls)*len(tps)*len(qtys)
print(f"Testing {n_total} combinations...", flush=True)
for per, mult, sl, tp, qty in itertools.product(pers, mults, sls, tps, qtys):
    trades, equity, _ = run_backtest(df, vb_per=per, vb_mult=mult, use_sltp=True, sl_pct=sl, tp_pct=tp, qty_pct=qty)
    m = compute_metrics(trades, equity, df["Datetime"], 100_000)
    count += 1
    if count % 20 == 0:
        print(f"  progress {count}/{n_total}", flush=True)
    results.append({"per": per, "mult": mult, "sl": sl, "tp": tp, "qty": qty,
                    "trades": m["total_trades"], "wr": m["win_rate"], "pf": m["profit_factor"],
                    "cagr": m["cagr"], "dd": m["max_drawdown"], "score": m["score"], "passed": m["passed_filters"]})

print(f"\nTotal tested: {count}", flush=True)
print(f"Passing filters: {sum(r['passed'] for r in results)}", flush=True)
df_res = pd.DataFrame(results).sort_values("score", ascending=False)
print("\nTop 10 by score:", flush=True)
print(df_res.head(10).to_string(index=False), flush=True)
print("\nTop 5 by PF:", flush=True)
print(df_res.sort_values("pf", ascending=False).head(5).to_string(index=False), flush=True)
print("\nTop 5 by WR:", flush=True)
print(df_res.sort_values("wr", ascending=False).head(5).to_string(index=False), flush=True)
